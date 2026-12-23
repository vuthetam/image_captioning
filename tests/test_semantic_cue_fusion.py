"""Offline cue selection, lazy cache, fusion and one-batch script integration."""
import copy
import importlib
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from accelerate import Accelerator
import h5py
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import CLIPTextConfig, CLIPTextModelWithProjection

from src.shared.cues.dataset import (
    RAGFeatureDataset, RAGFeatureCaptionDataset, collate_cue_batch,
    load_rag_cue_lookup, load_rag_context_lookup,
)
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.shared.cues.fusion import SemanticCueFusionEncoder
from src.semantic_cue_fusion.models import SemanticCueFusionCaptioner
from src.shared.vocabulary import Vocabulary
from src.shared.inference import beam_search
from src.shared.utils import setup_reproducibility


def context_rows():
    return [
        dict(imgid=7, captions=["first", "best", "tied"], itm_scores=[.1, .9, .9],
             object_texts=[["outside"], ["  dog ", "red dog", "Dog"], ["dog", "tree"]],
             attribute_texts=[[], ["red   dog"], []],
             triplet_texts=[[], ["dog on grass"], ["dog on grass"]]),
        dict(imgid=8, captions=[], itm_scores=[], object_texts=[], attribute_texts=[], triplet_texts=[]),
    ]


def write_context(path, rows):
    strings = pa.list_(pa.string())
    schema = pa.schema([
        ("imgid", pa.int64()), ("captions", strings), ("itm_scores", pa.list_(pa.float32())),
        *[(column, pa.list_(strings)) for column in ("object_texts", "attribute_texts", "triplet_texts")],
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


class TinyTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append(list(texts))
        ids = [[0, *[3 + sum(map(ord, word)) % 25 for word in text.split()], 2] for text in texts]
        width = max(map(len, ids))
        return {
            "input_ids": torch.tensor([row + [1] * (width - len(row)) for row in ids]),
            "attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids]),
        }


def tiny_clip():
    return CLIPTextModelWithProjection(CLIPTextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, projection_dim=8,
        num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=16,
        bos_token_id=0, eos_token_id=2, pad_token_id=1,
    ))


def captioner(vocab_size=12, pad_idx=0, fusion_layers=1):
    return SemanticCueFusionCaptioner(
        vocab_size=vocab_size, d_model=16, nheads=2, nlayers=1, dropout=0,
        max_length=6, pad_idx=pad_idx, visual_feature_dim=6, cue_feature_dim=8,
        fusion_layers=fusion_layers,
    )


def close_loader_stores(accelerator):
    # Accelerate retains prepared loaders; close their HDF5 handles before Windows cleanup.
    for loader in accelerator._dataloaders:
        store = getattr(loader.dataset, "feature_store", None)
        if store is not None and store._h5_file is not None:
            store._h5_file.close()
            store._h5_file = None
    accelerator.free_memory()


class FactSelectionTests(unittest.TestCase):
    def test_cue_subset_is_applied_before_dedup_and_indices_follow_selected_cues(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.parquet"
            rows = context_rows()
            rows[0]["attribute_texts"][1].append("fluffy dog")
            write_context(path, rows)
            self.assertEqual(load_rag_cue_lookup(path, 2, cue_columns=("object_texts",))[7],
                             ["dog", "red dog", "Dog", "tree"])
            self.assertEqual(load_rag_cue_lookup(path, 2, cue_columns=("object_texts", "triplet_texts"))[7],
                             ["dog", "red dog", "Dog", "dog on grass", "tree"])
            cues, indices = load_rag_cue_lookup(path, 2, return_indices=True,
                                               cue_columns=("attribute_texts", "triplet_texts"))
            self.assertEqual(cues[7], ["red dog", "fluffy dog", "dog on grass"])
            self.assertEqual(indices[7], {"attribute_texts": [0, 1], "triplet_texts": [2]})
            with patch.dict("os.environ", {"FUSION_CUE_TYPES": "attributes"}):
                # Shared callers only change when they explicitly pass cue_columns.
                all_cues, all_indices = load_rag_cue_lookup(path, 2, return_indices=True)
            self.assertEqual(all_cues[7], ["dog", "red dog", "Dog", "fluffy dog", "dog on grass", "tree"])
            self.assertEqual(set(all_indices[7]), {"object_texts", "attribute_texts", "triplet_texts"})
            pq.write_table(pq.read_table(path).drop(["object_texts", "attribute_texts"]), path)
            self.assertEqual(load_rag_cue_lookup(path, 2, cue_columns=("triplet_texts",))[7], ["dog on grass"])
            for columns in [(), ("unknown",), ("object_texts", "object_texts")]:
                with self.subTest(columns=columns), self.assertRaisesRegex(ValueError, "cue_columns"):
                    load_rag_cue_lookup(path, 2, cue_columns=columns)

    def test_sort_select_then_deduplicate_all_three_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.parquet"
            write_context(path, context_rows())
            before = path.read_bytes()
            self.assertEqual(load_rag_cue_lookup(path, 2, "itm")[7],
                             ["dog", "red dog", "Dog", "dog on grass", "tree"])
            self.assertEqual(load_rag_cue_lookup(path, 1, "clip")[7], ["outside"])
            self.assertEqual(load_rag_cue_lookup(path, 2, "itm")[8], [])
            self.assertEqual(path.read_bytes(), before)

    def test_missing_context_schema_alignment_and_scores_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.parquet"
            for field, value in (("itm_scores", [.5]), ("itm_scores", [.1, float("nan"), .2]),
                                 ("object_texts", [[]]), ("triplet_texts", [None, [], []])):
                with self.subTest(field=field, value=value):
                    rows = context_rows()
                    rows[0][field] = value
                    write_context(path, rows)
                    with self.assertRaises(ValueError):
                        load_rag_cue_lookup(path, 2, "itm")
            write_context(path, context_rows() * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_rag_cue_lookup(path, 2)
            write_context(path, context_rows())
            table = pq.read_table(path).drop(["attribute_texts"])
            pq.write_table(table, path)
            with self.assertRaisesRegex(ValueError, "Missing cue context columns"):
                load_rag_cue_lookup(path, 2)
            write_context(path, context_rows())
            features = Path(directory) / "features.h5"
            with h5py.File(features, "w") as handle:
                handle["imgids"] = [99, 8]
                handle["features"] = torch.randn(2, 4, 6).numpy()
            with self.assertRaisesRegex(ValueError, "Missing cue contexts"):
                RAGFeatureDataset(pd.DataFrame({"imgid": [99]}), features, path, 2)
            empty_dataset = RAGFeatureDataset(pd.DataFrame({"imgid": [8]}), features, path, 2)
            self.assertEqual(empty_dataset.context_lookup[8], [])


class FusionContextSelectionTests(unittest.TestCase):
    def test_combined_context_uses_same_selected_captions_and_keeps_caption_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.parquet"
            rows = context_rows()
            write_context(path, rows)
            for sort in ("clip", "itm"):
                cues = load_rag_cue_lookup(path, 2, sort, cue_columns=("attribute_texts", "triplet_texts"))[7]
                captions = load_rag_context_lookup(path, 2, sort, fusion_context_type="captions")[7]
                for context_type in ("cues,captions", "captions,cues"):
                    with self.subTest(sort=sort, context_type=context_type):
                        combined = load_rag_context_lookup(path, 2, sort, context_type,
                                                           cue_columns=("attribute_texts", "triplet_texts"))
                        self.assertEqual(combined[7], cues + captions)
                        self.assertEqual(combined[8], [])
            rows[0]["captions"][1:] = ["red dog", "red dog"]
            write_context(path, rows)
            self.assertEqual(load_rag_context_lookup(path, 2, "itm", "cues,captions",
                                                     cue_columns=("attribute_texts",))[7],
                             ["red dog", "red dog", "red dog"])
            rows[0]["attribute_texts"] = [[], [], []]
            write_context(path, rows)
            self.assertEqual(load_rag_context_lookup(path, 2, "itm", "cues,captions",
                                                     cue_columns=("attribute_texts",))[7], ["red dog", "red dog"])
            rows[0]["attribute_texts"] = [[]]
            write_context(path, rows)
            with self.assertRaisesRegex(ValueError, "aligned"):
                load_rag_context_lookup(path, 2, "itm", "cues,captions", cue_columns=("attribute_texts",))

    def test_whole_captions_follow_same_sort_and_top_k_without_cue_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.parquet"
            captions = ["Stored first.", "A brown-haired dog's eyes.", "A brown-haired dog's eyes."]
            pq.write_table(pa.Table.from_pylist([
                dict(imgid=7, captions=captions, itm_scores=[.1, .9, .9]),
            ]), path)
            before = path.read_bytes()
            self.assertEqual(load_rag_context_lookup(path, 2, "itm", "captions")[7], captions[1:])
            self.assertEqual(load_rag_context_lookup(path, 2, "clip", "captions")[7], captions[:2])
            self.assertEqual(load_rag_context_lookup(path, 10, "itm", "captions")[7], [*captions[1:], captions[0]])
            self.assertEqual(path.read_bytes(), before)
            pq.write_table(pq.read_table(path).drop(["itm_scores"]), path)
            self.assertEqual(load_rag_context_lookup(path, 1, "clip", "captions")[7], captions[:1])
            with self.assertRaisesRegex(ValueError, "Missing caption context columns"):
                load_rag_context_lookup(path, 1, "itm", "captions")

    def test_invalid_caption_contexts_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.parquet"
            invalid_rows = [
                [dict(imgid=7, captions=["dog"], itm_scores=[float("nan")])],
                [dict(imgid=7, captions=["dog", "tree"], itm_scores=[.5])],
                [dict(imgid=7, captions=[" "], itm_scores=[.5])],
                [dict(imgid=7, captions=[None], itm_scores=[.5])],
                [dict(imgid=7, captions=["dog"], itm_scores=[.5])] * 2,
            ]
            for rows in invalid_rows:
                with self.subTest(rows=rows):
                    pq.write_table(pa.Table.from_pylist(rows), path)
                    with self.assertRaises(ValueError):
                        load_rag_context_lookup(path, 1, "itm", "captions")
            for top_k, sort in [(0, "itm"), (1, "unknown")]:
                with self.subTest(top_k=top_k, sort=sort), self.assertRaises(ValueError):
                    load_rag_context_lookup(path, top_k, sort)

    def test_shared_dataset_supports_all_sources_and_preserves_caption_targets(self):
        def close_store(store):
            if store._h5_file is not None:
                store._h5_file.close()
                store._h5_file = None

        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            path, features = [Path(directory) / name for name in ["contexts.parquet", "features.h5"]]
            write_context(path, context_rows())
            with h5py.File(features, "w") as handle:
                handle["imgids"] = [7, 8, 99]
                handle["features"] = torch.randn(3, 4, 6).numpy()
            frame = pd.DataFrame({"imgid": [7], "tokens": [["dog"]]})
            vocab = Vocabulary(freq_threshold=1)
            vocab.build_vocabulary(frame["tokens"])
            default = RAGFeatureDataset(frame, features, path, 2)
            explicit = RAGFeatureDataset(frame, features, path, 2, fusion_context_type="cues")
            default_train = RAGFeatureCaptionDataset(frame, vocab, features, path, 6, 2)
            caption_dataset = RAGFeatureDataset(frame, features, path, 2, fusion_context_type="captions")
            train_dataset = RAGFeatureCaptionDataset(frame, vocab, features, path, 6, 2, fusion_context_type="captions")
            combined_dataset = RAGFeatureCaptionDataset(frame, vocab, features, path, 6, 2,
                                                     fusion_context_type="captions,cues")
            subset_dataset = RAGFeatureDataset(frame, features, path, 2,
                                                  cue_columns=("attribute_texts", "triplet_texts"))
            caption_subset = RAGFeatureDataset(frame, features, path, 2, fusion_context_type="captions",
                                                  cue_columns=("attribute_texts",))
            for dataset in [default, explicit, default_train, caption_dataset, train_dataset,
                            combined_dataset, subset_dataset, caption_subset]:
                cleanup.callback(close_store, dataset.feature_store)
            expected_cues = ["dog", "red dog", "Dog", "dog on grass", "tree"]
            for dataset in [default, explicit]:
                self.assertEqual(dataset[0][1:], (expected_cues, 7))
            visual_inputs, contexts, imgid = caption_dataset[0]
            self.assertEqual(contexts, ["best", "tied"])
            self.assertEqual(subset_dataset[0][1], ["red dog", "dog on grass"])
            self.assertEqual(caption_subset[0][1], contexts)
            self.assertEqual(imgid, 7)
            batch = collate_cue_batch([train_dataset[0]])
            self.assertEqual(batch[3], [["best", "tied"]])
            expected_ids, expected_mask = vocab.encode_from_tokens(["dog"], 6)
            self.assertEqual(batch[1].tolist(), [expected_ids])
            self.assertEqual(batch[2].tolist(), [expected_mask])
            torch.testing.assert_close(batch[0][0], visual_inputs, rtol=0, atol=0)
            for dataset in (default_train, train_dataset, combined_dataset):
                sample = dataset[0]
                self.assertEqual(sample[1].tolist(), expected_ids)
                self.assertEqual(sample[2].tolist(), expected_mask)
                torch.testing.assert_close(sample[0], visual_inputs, rtol=0, atol=0)
            self.assertEqual(default_train[0][3], expected_cues)
            self.assertEqual(combined_dataset[0][3], expected_cues + contexts)
            with self.assertRaisesRegex(ValueError, "Missing caption contexts"):
                RAGFeatureDataset(pd.DataFrame({"imgid": [99]}), features, path, 2, fusion_context_type="captions")
            with self.assertRaisesRegex(ValueError, "No captions selected"):
                RAGFeatureDataset(pd.DataFrame({"imgid": [8]}), features, path, 2, fusion_context_type="captions")
            with self.assertRaisesRegex(ValueError, "fusion_context_type"):
                RAGFeatureDataset(frame, features, path, 2, fusion_context_type="invalid")
            empty_subset = RAGFeatureDataset(frame, features, path, 1, "clip", cue_columns=("attribute_texts",))
            cleanup.callback(close_store, empty_subset.feature_store)
            self.assertEqual(empty_subset[0][1], [])


class FactCacheTests(unittest.TestCase):
    def test_cache_accepts_tensor_and_tuple_clip_outputs(self):
        for output_format in ("tensor", "tuple"):
            with self.subTest(output_format=output_format):
                model, tokenizer = tiny_clip(), TinyTokenizer()
                with patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                     patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=model):
                    encoder = CachedCLIPCueEncoder("test/clip", "cpu")
                output = model(**TinyTokenizer()(["dog", "tree"]))
                expected = output.text_embeds.detach()
                compatible_output = expected if output_format == "tensor" else (
                    output.last_hidden_state, expected,
                )
                with patch.object(model, "forward", return_value=compatible_output) as forward:
                    features, mask = encoder.encode([["dog", "tree"]])
                    cached_features, _ = encoder.encode([["dog", "tree"]])
                self.assertEqual(forward.call_count, 1)
                torch.testing.assert_close(features[0], expected)
                torch.testing.assert_close(cached_features, features)
                self.assertEqual(mask.tolist(), [[True, True]])
                self.assertTrue(all(value.device.type == "cpu" for value in encoder.cache.values()))

    def test_real_clip_projected_output_is_cached_on_cpu_without_normalization(self):
        torch.manual_seed(7)
        model, tokenizer = tiny_clip(), TinyTokenizer()
        with patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer), \
             patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=model):
            encoder = CachedCLIPCueEncoder("test/clip", "cpu", batch_size=2)
        expected = model(**TinyTokenizer()(["dog", "red dog"])).text_embeds.detach()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            features, mask = encoder.encode([[" dog ", "red dog"], ["dog"], ["dog"]])
        torch.testing.assert_close(features[0], expected)
        self.assertEqual(mask.tolist(), [[True, True], [True, False], [True, False]])
        self.assertEqual(tokenizer.calls, [["dog", "red dog"]])
        encoder.encode([["dog"], ["Dog"]])
        self.assertEqual(tokenizer.calls, [["dog", "red dog"], ["Dog"]])
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            encoder.encode([])
        empty_features, empty_mask = encoder.encode([[]])
        self.assertEqual(tuple(empty_features.shape), (1, 0, 8))
        self.assertEqual(tuple(empty_mask.shape), (1, 0))
        mixed_features, mixed_mask = encoder.encode([["dog"], []])
        self.assertEqual(mixed_mask.tolist(), [[True], [False]])
        self.assertEqual(mixed_features[1].count_nonzero().item(), 0)
        self.assertEqual(len(tokenizer.calls), 2)
        self.assertEqual(len(encoder.cache), 3)
        self.assertTrue(all(value.device.type == "cpu" and not value.requires_grad
                            and value.dtype == torch.float32 for value in encoder.cache.values()))
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assertFalse(torch.allclose(features[0].norm(dim=-1), torch.ones(2)))
        with self.assertRaisesRegex(ValueError, "context length"):
            encoder.encode([["word " * 20]])


class FusionTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_one_batch_with_frozen_clip_and_mixed_precision(self):
        setup_reproducibility(42)
        model, tokenizer = tiny_clip(), TinyTokenizer()
        with patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer), \
             patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=model):
            encoder = CachedCLIPCueEncoder("test/clip", "cuda", batch_size=2)
        cues, valid = encoder.encode([["dog", "tree"], ["tree"], ["dog"]])
        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary([["dog", "tree"]])
        network = captioner(len(vocab), vocab.pad_idx()).cuda()
        visual = torch.randn(3, 4, 6, device="cuda")
        ids, mask = vocab.encode_from_tokens(["dog"], 6)
        ids = torch.tensor([ids] * 3, device="cuda")
        mask = torch.tensor([mask] * 3, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = network(visual, ids, mask, cues, valid)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(),
                                                     ignore_index=vocab.pad_idx())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in network.parameters()))
        network.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            memory = network.encode_memory(visual, cues, valid)
            output = beam_search(network.decoder, memory, vocab, beam_size=2, max_length=6)
        self.assertEqual(tuple(output.shape), (3, 6))
        self.assertTrue(all(value.device.type == "cpu" for value in encoder.cache.values()))

    def test_patch_memory_ignores_cls_and_padding(self):
        torch.manual_seed(1)
        model = captioner(fusion_layers=2).eval()
        visual, cues = torch.randn(3, 4, 6), torch.randn(3, 2, 8)
        valid = torch.tensor([[True, False], [True, False], [True, True]])
        with torch.no_grad():
            memory = model.encode_memory(visual, cues, valid)
            self.assertEqual(tuple(memory.shape), (3, 3, 16))
            memory_with_cls = model.encode_memory(visual, cues, valid, include_cls_token=True)
            self.assertEqual(tuple(memory_with_cls.shape), (3, 4, 16))
            other_visual, other_cues = visual.clone(), cues.clone()
            other_visual[:, 0] += 100
            other_cues[~valid] += 100
            torch.testing.assert_close(model.encode_memory(other_visual, other_cues, valid), memory)
            other_cues[0, 0] *= -1
            self.assertFalse(torch.allclose(model.encode_memory(visual, other_cues, valid)[0], memory[0]))

    def test_empty_cues_use_visual_memory_without_entering_attention(self):
        model = captioner().eval()
        visual = torch.randn(2, 4, 6)
        for valid in (torch.zeros(2, 0, dtype=torch.bool),
                      torch.zeros(2, 1, dtype=torch.bool),
                      torch.tensor([[True, False], [False, False]])):
            with self.subTest(mask_shape=valid.shape, mask=valid.tolist()):
                cues = torch.zeros(*valid.shape, 8)
                memory, cue_memory, padding = SemanticCueFusionEncoder.encode_fusion(model, visual, cues, valid)
                empty_samples = ~valid.any(dim=1)
                projected_visual = model.visual_projector(visual[:, 1:])
                torch.testing.assert_close(memory[empty_samples], projected_visual[empty_samples], rtol=0, atol=0)
                self.assertTrue(torch.isfinite(memory).all())
                self.assertEqual(cue_memory[empty_samples].count_nonzero().item(), 0)
                torch.testing.assert_close(padding, ~valid)


class FactScriptTests(unittest.TestCase):
    def test_train_val_and_generate_each_use_one_batch_with_zero_workers(self):
        train = importlib.import_module("script.semantic_cue_fusion.train")
        generate = importlib.import_module("script.semantic_cue_fusion.generate_captions")
        accelerator = Accelerator(cpu=True)
        text_model, tokenizer = tiny_clip(), TinyTokenizer()
        initial_text = copy.deepcopy(text_model.state_dict())
        encoders = []
        batch_widths = []

        def collate_tuples(samples):
            self.assertTrue(all(isinstance(sample, tuple) for sample in samples))
            batch = collate_cue_batch(samples)
            self.assertIsInstance(batch, tuple)
            cue_index = 1 if len(batch) == 3 else 3
            self.assertEqual(batch[cue_index], [sample[cue_index] for sample in samples])
            batch_widths.append(len(batch))
            return batch

        def make_encoder(*args):
            encoder = CachedCLIPCueEncoder(*args)
            encoders.append(encoder)
            return encoder

        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            cleanup.callback(close_loader_stores, accelerator)
            root = Path(directory)
            context, features = root / "contexts.parquet", root / "features.h5"
            rows = context_rows()
            rows[1] = dict(imgid=8, captions=["dog"], itm_scores=[.5],
                           object_texts=[["dog"]], attribute_texts=[[]], triplet_texts=[[]])
            write_context(context, rows)
            with h5py.File(features, "w") as handle:
                handle["imgids"] = [7, 8]
                handle["features"] = torch.randn(2, 4, 6).numpy()
            frame = pd.DataFrame({"imgid": [7, 7, 8], "tokens": [["dog"], ["tree"], ["dog"]]})
            split = root / "split.parquet"
            frame.to_parquet(split, index=False)
            test_split = root / "test.parquet"
            pd.DataFrame({"imgid": [7, 8], "cocoid": [101, 202]}).to_parquet(test_split, index=False)
            vocab = Vocabulary(freq_threshold=1)
            vocab.build_vocabulary(frame["tokens"])
            vocab_path = vocab.save(root / "vocab.json")
            common = dict(
                BATCH_SIZE=3, NUM_WORKERS=0, DMODEL=16, NHEADS=2, NLAYERS=1,
                DROPOUT=0., MAX_LENGTH=6, CUE_FUSION_NLAYERS=1, CUE_TEXT_BATCH_SIZE=2,
                VISUAL_ENCODER_MODEL="test/clip", TEXT_RAG_CAPTION_SORT_BY="itm", TOP_K_CAPTIONS=2,
                FUSION_CONTEXT_TYPE="cues",
                FUSION_CUE_TYPES=("objects", "attributes", "triplets"),
                FUSION_CUE_COLUMNS=("object_texts", "attribute_texts", "triplet_texts"),
                VOCAB_PATH=vocab_path, BEST_CHECKPOINT_PATH=root / "best.pth", RUN_MODE="fact_test",
            )
            with patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                 patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=text_model), \
                 patch.object(train, "Accelerator", return_value=accelerator), \
                 patch.object(generate, "Accelerator", return_value=accelerator), \
                 patch.object(train, "CachedCLIPCueEncoder", side_effect=make_encoder), \
                 patch.object(generate, "CachedCLIPCueEncoder", side_effect=make_encoder), \
                 patch.object(train, "collate_cue_batch", side_effect=collate_tuples), \
                 patch.object(generate, "collate_cue_batch", side_effect=collate_tuples), \
                 patch("os._exit"):
                with patch.multiple(train, **common, NUM_EPOCHS=1,
                                    TRAIN_DF_PATH=split, VAL_CAPTION_DF_PATH=split,
                                    TRAIN_I2T_PATH=context, VAL_I2T_PATH=context,
                                    TRAIN_VISUAL_FEATURES_PATH=features, VAL_VISUAL_FEATURES_PATH=features,
                                    LAST_CHECKPOINT_PATH=root / "last.pth"):
                    train.main()
                checkpoint = torch.load(common["BEST_CHECKPOINT_PATH"], weights_only=True)
                self.assertEqual(checkpoint["epoch"], 1)
                self.assertEqual(checkpoint["global_step"], 1)
                self.assertTrue(torch.isfinite(torch.tensor(checkpoint["train_loss"])))
                self.assertTrue(all(not key.startswith("cue_encoder") for key in checkpoint["model_state_dict"]))
                self.assertEqual(len(encoders[0].cache), 5)
                calls_after_train = len(tokenizer.calls)
                with patch.multiple(generate, **common, ROOT_DIR=root, BEAM_SIZE=2,
                                    TEST_DF_PATH=test_split, TEST_I2T_PATH=context,
                                    TEST_VISUAL_FEATURES_PATH=features, PREDICTIONS_PATH=root / "predictions.json"):
                    generate.main()
                import json
                predictions = json.loads((root / "predictions.json").read_text(encoding="utf-8"))
                self.assertEqual([item["imgid"] for item in predictions], [7, 8])
                self.assertEqual([item["cocoid"] for item in predictions], [101, 202])
                self.assertTrue(all(isinstance(item["caption"], str) for item in predictions))
                self.assertEqual(len(encoders[1].cache), 5)
                self.assertGreater(len(tokenizer.calls), calls_after_train)
                self.assertEqual(batch_widths, [4, 4, 3])
            for key, value in text_model.state_dict().items():
                torch.testing.assert_close(value, initial_text[key], rtol=0, atol=0)
            self.assertTrue(all(parameter.grad is None for parameter in text_model.parameters()))


if __name__ == "__main__":
    unittest.main()
