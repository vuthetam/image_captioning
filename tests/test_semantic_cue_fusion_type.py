"""First-source cue types, zero-init equivalence, gradients and one-batch scripts."""

import copy
import importlib
import io
import json
from contextlib import ExitStack, redirect_stdout
from datetime import timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from accelerate import Accelerator
import h5py
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from src.semantic_cue_fusion.models import SemanticCueFusionCaptioner
from src.semantic_cue_fusion_type.dataset import (
    RAGFeatureDataset, RAGFeatureCaptionDataset, collate_cue_batch,
    load_typed_context_lookup, select_typed_contexts,
)
from src.semantic_cue_fusion_type.models import SemanticCueFusionTypeCaptioner
from src.shared.cues.dataset import CUE_COLUMNS, load_rag_context_lookup
from src.shared.inference import beam_search
from src.shared.vocabulary import Vocabulary
from tests.test_semantic_cue_fusion import TinyTokenizer, close_loader_stores, tiny_clip, write_context


def vocabulary():
    vocab = Vocabulary(freq_threshold=1)
    vocab.build_vocabulary([["a", "dog", "red", "tree", "near", "shared", "bus"]])
    return vocab


def make_model(vocab, visual_dim=6):
    return SemanticCueFusionTypeCaptioner(len(vocab), 16, 2, 1, 0., 6, vocab.pad_idx(), visual_dim, 8)


def context_rows():
    return [
        dict(imgid=7, captions=["first", "shared", "tied"], itm_scores=[.1, .9, .9],
             object_texts=[["shared", "bus"], ["dog"], ["tree", "shared"]],
             attribute_texts=[["red bus"], [" shared ", "red dog"], ["dog"]],
             triplet_texts=[["bus near road"], ["dog near tree"], []]),
        dict(imgid=8, captions=["A tree."], itm_scores=[.8], object_texts=[[]], attribute_texts=[[]], triplet_texts=[[]]),
    ]


def write_inputs(root):
    context, features, split, grouped = [root / name for name in ("context.parquet", "features.h5", "train.parquet", "grouped.parquet")]
    write_context(context, context_rows())
    with h5py.File(features, "w") as handle:
        handle["imgids"] = [7, 8]
        handle["features"] = torch.randn(2, 4, 6).numpy()
    pd.DataFrame(dict(imgid=[7, 8], tokens=[["red", "dog"], ["tree"]])).to_parquet(split, index=False)
    pd.DataFrame(dict(imgid=[7, 8], cocoid=[101, 202], all_raws=[["A red dog."], ["A tree."]])).to_parquet(grouped, index=False)
    return context, features, split, grouped


def distributed_type_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        vocab = vocabulary()
        model = DistributedDataParallel(make_model(vocab), find_unused_parameters=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        num_cues = 0 if rank == 0 else 3
        features = torch.randn(2, num_cues, 8)
        mask = torch.ones(2, num_cues, dtype=torch.bool)
        types = torch.arange(num_cues).repeat(2, 1)
        ids = torch.tensor([vocab.encode_from_tokens(["dog"], 6)[0]] * 2)
        logits = model(torch.randn(2, 4, 6), ids, ids.ne(vocab.pad_idx()), features, mask, types)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=vocab.pad_idx())
        loss.backward()
        assert torch.isfinite(loss)
        assert model.module.cue_type_embeddings.grad is not None
        assert torch.isfinite(model.module.cue_type_embeddings.grad).all()
        assert model.module.cue_type_embeddings.grad.abs().sum() > 0
        optimizer.step()
        parameters = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
        gathered = [torch.empty_like(parameters) for _ in range(2)]
        dist.all_gather(gathered, parameters)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class TypedCueTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_sort_dedup_first_type_and_untyped_caption_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "context.parquet"
            write_context(path, context_rows())
            contexts, types = load_typed_context_lookup(path, 2, "itm")
            self.assertEqual(contexts[7], ["dog", "shared", "red dog", "dog near tree", "tree"])
            self.assertEqual(types[7], [0, 1, 1, 2, 0])
            self.assertEqual((contexts[8], types[8]), ([], []))
            for sort_by in ("clip", "itm"):
                for mode in ("cues", "captions", "cues,captions", "captions,cues"):
                    for columns in (CUE_COLUMNS, ("attribute_texts",), ("triplet_texts",)):
                        with self.subTest(sort=sort_by, mode=mode, columns=columns):
                            selected, type_lookup = load_typed_context_lookup(path, 2, sort_by, mode, columns)
                            self.assertEqual(selected, load_rag_context_lookup(path, 2, sort_by, mode, columns))
                            for imgid in selected:
                                self.assertEqual(len(selected[imgid]), len(type_lookup[imgid]))
                            if mode == "captions":
                                self.assertTrue(all(type_id == -1 for group in type_lookup.values() for type_id in group))
                            elif columns == ("triplet_texts",):
                                self.assertTrue(all(type_id in {-1, 2} for group in type_lookup.values() for type_id in group))
            combined, combined_types = load_typed_context_lookup(path, 2, "itm", "cues,captions")
            self.assertEqual(combined[7][-2:], ["shared", "tied"])
            self.assertEqual(combined_types[7], [0, 1, 1, 2, 0, -1, -1])
            # Reverse retrieval order makes the same text an object first.
            _, clip_types = load_typed_context_lookup(path, 2, "clip")
            self.assertEqual(clip_types[7][0], 0)
            row = context_rows()[0]
            records = [{"caption": row["captions"][index], **{column: row[column][index] for column in CUE_COLUMNS}}
                       for index in (1, 2)]
            self.assertEqual(select_typed_contexts(records), (contexts[7], types[7]))

    def test_dataset_collation_preserves_type_alignment_and_empty_rows(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            root = Path(directory)
            context, features, split, _ = write_inputs(root)
            frame, vocab = pd.read_parquet(split), vocabulary()
            for mode in ("cues", "captions", "cues,captions"):
                dataset = RAGFeatureCaptionDataset(frame, vocab, features, context, 6, 2, fusion_context_type=mode)
                loader = DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=collate_cue_batch)
                visual, ids, mask, contexts, types = next(iter(loader))
                cleanup.callback(dataset.feature_store._h5_file.close)
                self.assertEqual(types.shape, (2, max(map(len, contexts))))
                for row, strings in enumerate(contexts):
                    self.assertEqual(types[row, :len(strings)].tolist(), dataset.cue_type_lookup[frame.iloc[row]["imgid"]])
                    self.assertTrue(types[row, len(strings):].eq(-1).all())
                expected, _ = vocab.encode_from_tokens(frame.iloc[0]["tokens"], 6)
                self.assertEqual(ids[0].tolist(), expected)
                self.assertEqual(visual.shape, (2, 4, 6))
                self.assertEqual(mask.shape, ids.shape)

    def test_zero_init_matches_original_and_each_slot_receives_only_its_type(self):
        vocab = vocabulary()
        torch.manual_seed(19)
        original = SemanticCueFusionCaptioner(len(vocab), 16, 2, 1, 0., 6, vocab.pad_idx(), 6, 8).eval()
        torch.manual_seed(19)
        model = make_model(vocab).eval()
        self.assertEqual(set(model.state_dict()) - set(original.state_dict()), {"cue_type_embeddings"})
        for name, value in original.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in original.parameters()), 3 * 16)
        visual, features = torch.randn(3, 4, 6), torch.randn(3, 4, 8)
        mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
        types = torch.tensor([[0, 1, 2, -1], [2, -1, -1, -1], [-1, -1, -1, -1]])
        ids = torch.tensor([vocab.encode_from_tokens(["dog"], 6)[0]] * 3)
        with torch.no_grad():
            expected = original(visual, ids, ids.ne(vocab.pad_idx()), features, mask)
            actual = model(visual, ids, ids.ne(vocab.pad_idx()), features, mask, types)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for include_cls in (False, True):
                expected_memory = original.encode_memory(visual, features, mask, include_cls_token=include_cls)
                actual_memory = model.encode_memory(visual, features, mask, types, include_cls_token=include_cls)
                torch.testing.assert_close(actual_memory, expected_memory, rtol=0, atol=0)
            model.cue_type_embeddings.copy_(torch.arange(48).reshape(3, 16) / 20)
            captured = {}

            def capture_fusion_inputs(block, args):
                captured["cue_memory"] = args[1].clone()
                captured["padding_mask"] = args[2].clone()

            handle = model.fusion[0].register_forward_pre_hook(capture_fusion_inputs)
            try:
                memory = model.encode_memory(visual, features, mask, types)
            finally:
                handle.remove()
            typed = captured["cue_memory"]
            padding = captured["padding_mask"]
            projected = model.cue_projector(features)
            for row in range(2):
                for slot in range(4):
                    if not mask[row, slot]:
                        self.assertEqual(typed[row, slot].count_nonzero(), 0)
                    else:
                        addition = model.cue_type_embeddings[types[row, slot]] if types[row, slot] >= 0 else 0
                        torch.testing.assert_close(typed[row, slot], projected[row, slot] + addition)
            torch.testing.assert_close(memory[2], model.visual_projector(visual[2, 1:]))
            self.assertTrue(torch.equal(padding, ~mask[:2]))
        with self.assertRaisesRegex(ValueError, "type IDs"):
            model.encode_memory(visual, features, mask, types.float())
        with self.assertRaisesRegex(ValueError, "type IDs"):
            model.encode_memory(visual, features, mask, types + 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_fp16_one_batch_backward_and_generation(self):
        vocab = vocabulary()
        model = make_model(vocab).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        visual = torch.randn(2, 4, 6, device="cuda")
        features = torch.randn(2, 3, 8, device="cuda")
        mask = torch.tensor([[1, 1, 1], [0, 0, 0]], dtype=torch.bool, device="cuda")
        types = torch.tensor([[0, 1, 2], [-1, -1, -1]], device="cuda")
        ids = torch.tensor([vocab.encode_from_tokens(["dog"], 6)[0]] * 2, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(visual, ids, ids.ne(vocab.pad_idx()), features, mask, types)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=vocab.pad_idx())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.cue_type_embeddings.grad).all())
        self.assertTrue(model.cue_type_embeddings.grad.abs().sum(dim=1).gt(0).all())
        optimizer.step()
        self.assertTrue(model.cue_type_embeddings.abs().sum(dim=1).gt(0).all())
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            memory = model.encode_memory(visual, features, mask, types)
            predictions = beam_search(model.decoder, memory, vocab, beam_size=2, max_length=6)
        self.assertEqual(predictions.shape, (2, 6))

    def test_one_batch_train_save_select_and_offline_generate(self):
        train = importlib.import_module("script.semantic_cue_fusion_type.train_save_epochs")
        select = importlib.import_module("script.semantic_cue_fusion_type.select_checkpoint")
        generate = importlib.import_module("script.semantic_cue_fusion_type.generate_captions")
        for mode, columns in (("cues", CUE_COLUMNS), ("cues,captions", ("triplet_texts",)), ("captions", CUE_COLUMNS)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, ExitStack() as patches:
                root, vocab = Path(directory), vocabulary()
                context, features, split, grouped = write_inputs(root)
                vocab_path = vocab.save(root / "vocab.json")
                accelerator = Accelerator(cpu=True)
                patches.callback(close_loader_stores, accelerator)
                common = dict(SEED=42, BATCH_SIZE=2, NUM_WORKERS=0, DMODEL=16, NHEADS=2, NLAYERS=1, DROPOUT=0.,
                              MAX_LENGTH=6, CUE_FUSION_NLAYERS=1, CUE_TEXT_BATCH_SIZE=2, VISUAL_ENCODER_MODEL="test/clip",
                              VOCAB_PATH=vocab_path, TEXT_RAG_CAPTION_SORT_BY="itm", TOP_K_CAPTIONS=2,
                              FUSION_CONTEXT_TYPE=mode, FUSION_CUE_COLUMNS=columns,
                              FUSION_CUE_TYPES=tuple({"object_texts": "objects", "attribute_texts": "attributes", "triplet_texts": "triplets"}[column] for column in columns))
                training = dict(common, PROJECT_ROOT=root, NUM_EPOCHS=1, RUN_CHECKPOINT_DIR=root / "checkpoints",
                                TRAIN_DF_PATH=split, TRAIN_I2T_PATH=context, TRAIN_VISUAL_FEATURES_PATH=features)
                selection = {name: value for name, value in common.items() if hasattr(select, name)}
                selection.update(BEAM_SIZE=2, RUN_CHECKPOINT_DIR=root / "checkpoints", BEST_CHECKPOINT_PATH=root / "best.pth",
                                 VAL_GROUPED_DF_PATH=grouped, VAL_I2T_PATH=context, VAL_VISUAL_FEATURES_PATH=features)
                generation = dict(common, PROJECT_ROOT=root, BEAM_SIZE=2, BEST_CHECKPOINT_PATH=root / "best.pth",
                                  PREDICTIONS_PATH=root / "predictions.json", TEST_DF_PATH=grouped,
                                  TEST_I2T_PATH=context, TEST_VISUAL_FEATURES_PATH=features)
                for module, settings in ((train, training), (select, selection), (generate, generation)):
                    patches.enter_context(patch.multiple(module, **settings))
                    patches.enter_context(patch.object(module, "Accelerator", return_value=accelerator))
                text_model, tokenizer = tiny_clip(), TinyTokenizer()
                initial_text = copy.deepcopy(text_model.state_dict())
                patches.enter_context(patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer))
                patches.enter_context(patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=text_model))
                scorer = SimpleNamespace(compute=Mock(side_effect=[.7, .9]))
                patches.enter_context(patch.object(select, "ValidationCider", return_value=scorer))
                patches.enter_context(patch("os._exit"))
                with redirect_stdout(io.StringIO()):
                    train.main()
                first = torch.load(root / "checkpoints/epoch_01.pth", weights_only=True)
                self.assertEqual(first["model_config"]["pipeline"], "semantic_cue_fusion_type")
                self.assertEqual(first["model_config"]["cue_type_embedding"], SemanticCueFusionTypeCaptioner.cue_type_config)
                vectors = first["model_state_dict"]["cue_type_embeddings"]
                if mode == "captions":
                    self.assertEqual(vectors.count_nonzero(), 0)
                else:
                    used_types = (0, 1, 2) if columns == CUE_COLUMNS else (2,)
                    self.assertTrue(vectors[list(used_types)].abs().sum(dim=1).gt(0).all())
                second = copy.deepcopy(first)
                second["epoch"] = 2
                torch.save(second, root / "checkpoints/epoch_02.pth")
                with redirect_stdout(io.StringIO()):
                    select.main()
                    generate.main()
                chosen = torch.load(root / "best.pth", weights_only=True)
                self.assertEqual(chosen["epoch"], 2)
                torch.testing.assert_close(chosen["model_state_dict"]["cue_type_embeddings"], vectors)
                predictions = json.loads((root / "predictions.json").read_text())
                self.assertEqual([row["cocoid"] for row in predictions], [101, 202])
                report = json.loads((root / "checkpoints/checkpoint_scores.json").read_text())
                self.assertEqual(report["best_epoch"], 2)
                self.assertEqual([row["CIDEr"] for row in report["epochs"]], [.7, .9])
                log = json.loads((root / "inference_log.json").read_text())
                self.assertEqual(log["pipeline"], "semantic_cue_fusion_type")
                self.assertEqual(log["generation_config"]["cue_type_embedding"], SemanticCueFusionTypeCaptioner.cue_type_config)
                for name, value in text_model.state_dict().items():
                    torch.testing.assert_close(value, initial_text[name], rtol=0, atol=0)

    def test_two_cpu_ranks_with_empty_and_typed_cues(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "gloo").as_uri()
            mp.spawn(distributed_type_worker, args=(rendezvous,), nprocs=2, join=True)

    def test_classic_train_and_validation_use_one_batch(self):
        train = importlib.import_module("script.semantic_cue_fusion_type.train")
        with tempfile.TemporaryDirectory() as directory, ExitStack() as patches:
            root, vocab = Path(directory), vocabulary()
            context, features, split, _ = write_inputs(root)
            accelerator = Accelerator(cpu=True)
            patches.callback(close_loader_stores, accelerator)
            patches.enter_context(patch.object(train, "Accelerator", return_value=accelerator))
            patches.enter_context(patch.multiple(
                train, SEED=42, BATCH_SIZE=2, NUM_WORKERS=0, DMODEL=16, NHEADS=2, NLAYERS=1, DROPOUT=0.,
                MAX_LENGTH=6, NUM_EPOCHS=1, CUE_FUSION_NLAYERS=1, CUE_TEXT_BATCH_SIZE=2,
                VISUAL_ENCODER_MODEL="test/clip", VOCAB_PATH=vocab.save(root / "vocab.json"),
                TEXT_RAG_CAPTION_SORT_BY="itm", TOP_K_CAPTIONS=2, FUSION_CONTEXT_TYPE="cues",
                FUSION_CUE_COLUMNS=CUE_COLUMNS, FUSION_CUE_TYPES=("objects", "attributes", "triplets"),
                TRAIN_DF_PATH=split, VAL_DF_PATH=split, TRAIN_I2T_PATH=context, VAL_I2T_PATH=context,
                TRAIN_VISUAL_FEATURES_PATH=features, VAL_VISUAL_FEATURES_PATH=features,
                BEST_CHECKPOINT_PATH=root / "best.pth", LAST_CHECKPOINT_PATH=root / "last.pth",
            ))
            text_model, tokenizer = tiny_clip(), TinyTokenizer()
            patches.enter_context(patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer))
            patches.enter_context(patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=text_model))
            patches.enter_context(patch("os._exit"))
            with redirect_stdout(io.StringIO()):
                train.main()
            checkpoint = torch.load(root / "best.pth", weights_only=True)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertTrue(checkpoint["model_state_dict"]["cue_type_embeddings"].abs().sum(dim=1).gt(0).all())
            self.assertTrue(torch.isfinite(torch.tensor(checkpoint["best_val_loss"])))

    def test_online_script_encodes_jpegs_and_routes_types_to_fusion(self):
        from PIL import Image
        from transformers import CLIPVisionConfig, CLIPVisionModel
        from src.shared.cues.encoder import CachedCLIPCueEncoder
        from src.shared.encoder import create_clip_transform
        from tests.test_semantic_cue_fusion_online import TinyRetrievalEncoder, kb_records, write_kb

        script = importlib.import_module("script.semantic_cue_fusion_type.generate_captions_online")
        cases = [(mode, sort_by) for mode in ("cues", "captions", "cues,captions") for sort_by in ("clip", "itm")]
        for mode, sort_by in cases:
            with self.subTest(mode=mode, sort=sort_by), tempfile.TemporaryDirectory() as directory, ExitStack() as patches:
                root, vocab = Path(directory), vocabulary()
                metadata_path, index_path = write_kb(root)
                images = root / "images"
                images.mkdir()
                for filename in ("7.jpg", "8.jpg"):
                    Image.new("RGB", (224, 224), color=(230, 10, 10)).save(images / filename)
                frame = pd.DataFrame(dict(imgid=[7, 8], filepath=["", ""], filename=["7.jpg", "8.jpg"]))
                if sort_by == "itm":
                    frame["cocoid"] = [101, 202]
                split = root / "images.parquet"
                frame.to_parquet(split, index=False)
                vocab_path = vocab.save(root / "vocab.json")
                model = make_model(vocab, visual_dim=8).eval()
                with torch.no_grad():
                    model.cue_type_embeddings.copy_(torch.arange(48).reshape(3, 16) / 30)
                model_kwargs = dict(vocab_size=len(vocab), d_model=16, nheads=2, nlayers=1, dropout=0.,
                                    max_length=6, pad_idx=vocab.pad_idx(), visual_feature_dim=8, cue_feature_dim=8, fusion_layers=1)
                checkpoint = root / "best.pth"
                torch.save(dict(epoch=4, model_state_dict=model.state_dict(), vocab_state=vocab.to_state(),
                                model_config=dict(pipeline="semantic_cue_fusion_type", model_kwargs=model_kwargs,
                                                  fusion_context_type=mode, cue_type_embedding=model.cue_type_config)), checkpoint)
                visual = CLIPVisionModel(CLIPVisionConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                                         num_attention_heads=2, image_size=224, patch_size=112)).eval()
                text_model, tokenizer = tiny_clip(), TinyTokenizer()
                encoders = []

                def make_encoder(*args, **kwargs):
                    encoder = CachedCLIPCueEncoder(*args, **kwargs)
                    encoders.append(encoder)
                    return encoder

                captured_types = []
                original_encode = SemanticCueFusionTypeCaptioner.encode_memory

                def capture_encode(network, *args, **kwargs):
                    captured_types.append(kwargs["cue_type_ids"].detach().cpu().clone())
                    return original_encode(network, *args, **kwargs)

                accelerator = Accelerator(cpu=True)
                patches.callback(accelerator.free_memory)
                patches.enter_context(patch.object(script, "Accelerator", return_value=accelerator))
                patches.enter_context(patch("src.shared.encoder.CLIPVisionModel.from_pretrained", return_value=visual))
                patches.enter_context(patch.object(script, "CLIPImageEmbeddingEncoder", return_value=TinyRetrievalEncoder()))
                patches.enter_context(patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer))
                patches.enter_context(patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=text_model))
                patches.enter_context(patch.object(script, "CachedCLIPCueEncoder", side_effect=make_encoder))
                scorer = SimpleNamespace(revision="test", score_batch=lambda paths, captions: [[.1, .9, .9] for _ in paths])
                patches.enter_context(patch.object(script, "BlipITMScorer", return_value=scorer))
                patches.enter_context(patch.multiple(
                    script, SEED=42, BATCH_SIZE=2, NUM_WORKERS=0, DMODEL=16, NHEADS=2, NLAYERS=1, DROPOUT=0.,
                    MAX_LENGTH=6, BEAM_SIZE=2, CUE_FUSION_NLAYERS=1, CUE_TEXT_BATCH_SIZE=16,
                    FUSION_CONTEXT_TYPE=mode, FUSION_CUE_COLUMNS=CUE_COLUMNS,
                    FUSION_CUE_TYPES=("objects", "attributes", "triplets"), TEXT_RAG_CAPTION_SORT_BY=sort_by,
                    TOP_K_CAPTIONS=2, I2T_RETRIEVAL_TOP_K=3, BLIP_ITM_IMAGE_BATCH_SIZE=1,
                    I2T_KB_METADATA_PATH=metadata_path, I2T_KB_FAISS_INDEX_PATH=index_path, VOCAB_PATH=vocab_path,
                    INFERENCE_DF_PATH=split, IMAGES_DIR=images, BEST_CHECKPOINT_PATH=checkpoint,
                    PREDICTIONS_PATH=root / "predictions.json",
                ))
                arguments = ["--log-path", str(root / "log.json")]
                if sort_by == "itm":
                    arguments.append("--use-cache")
                with patch.object(SemanticCueFusionTypeCaptioner, "encode_memory", new=capture_encode), redirect_stdout(io.StringIO()):
                    script.main(arguments)
                self.assertEqual(len(captured_types), 1)
                records = kb_records()[1:] if sort_by == "itm" else kb_records()[:2]
                contexts, expected_types = select_typed_contexts(records, mode)
                self.assertEqual(captured_types[0].tolist(), [expected_types, expected_types])
                with Image.open(images / "7.jpg") as image:
                    pixels = create_clip_transform()(image.convert("RGB")).unsqueeze(0)
                with torch.no_grad():
                    visual_features = visual(pixel_values=pixels).last_hidden_state
                    cue_features, cue_mask = encoders[0].encode([contexts])
                    memory = model.encode_memory(visual_features, cue_features, cue_mask, torch.tensor([expected_types]))
                    expected = beam_search(model.decoder, memory, vocab, beam_size=2, max_length=6)
                expected_caption = " ".join(vocab.decode(expected[0].tolist(), skip_special_tokens=True))
                predictions = json.loads((root / "predictions.json").read_text())
                self.assertTrue(all(row["caption"] == expected_caption for row in predictions))
                self.assertEqual([row["imgid"] for row in predictions], [7, 8])
                if sort_by == "itm":
                    self.assertEqual([row["cocoid"] for row in predictions], [101, 202])
                log = json.loads((root / "log.json").read_text())
                self.assertEqual(log["pipeline"], "semantic_cue_fusion_type_online")
                self.assertEqual(log["generation_config"]["cue_type_embedding"], model.cue_type_config)
                self.assertEqual(log["generation_config"]["use_cache"], sort_by == "itm")
                self.assertFalse(list(root.glob("*.h5")))


if __name__ == "__main__":
    unittest.main()
