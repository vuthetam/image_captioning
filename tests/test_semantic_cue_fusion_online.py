"""Small offline fixtures for the online path; no pretrained downloads or full datasets."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from accelerate import Accelerator
import faiss
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torchvision import transforms
from transformers import CLIPVisionConfig, CLIPVisionModel

from script.semantic_cue_fusion import generate_captions_online as script
from src.semantic_cue_fusion.models import SemanticCueFusionCaptioner
from src.shared.cues.dataset import CUE_COLUMNS, load_rag_cue_lookup, load_rag_context_lookup, select_contexts
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.shared.encoder import create_clip_transform
from src.shared.inference import beam_search
from src.shared.retrieval import OnlineCaptionRetriever
from src.shared.vocabulary import Vocabulary
from tests.test_semantic_cue_fusion import TinyTokenizer, tiny_clip


def kb_records():
    return [
        dict(imgid=7, caption="A red dog.", object_texts=[" dog ", "tree"],
             attribute_texts=["red  dog"], triplet_texts=["dog on grass"]),
        dict(imgid=8, caption="A green tree.", object_texts=["tree", "Dog"],
             attribute_texts=["green tree", "red dog"], triplet_texts=[]),
        dict(imgid=7, caption="A green tree.", object_texts=["dog"],
             attribute_texts=[], triplet_texts=["dog on grass"]),
    ]


def write_kb(root):
    metadata_path = root / "kb.parquet"
    index_path = root / "kb.faiss"
    pq.write_table(pa.Table.from_pylist(kb_records()), metadata_path)
    index = faiss.IndexFlatIP(3)
    index.add(np.array([[1., 0., 0.], [.8, .2, 0.], [0., 1., 0.]], dtype=np.float32))
    faiss.write_index(index, str(index_path))
    return metadata_path, index_path


class TinyRetrievalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_dim = 3
        self.preprocess = transforms.ToTensor()

    def forward(self, pixels):
        return pixels.mean(dim=(2, 3))


class OnlineInferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_cache_switch_reencodes_later_batches_without_changing_features(self):
        for use_cache in (True, False):
            with self.subTest(use_cache=use_cache):
                text_model, tokenizer = tiny_clip(), TinyTokenizer()
                with patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                        patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=text_model):
                    encoder = CachedCLIPCueEncoder("tiny", "cpu", use_cache=use_cache)
                first, first_mask = encoder.encode([[" dog ", "tree"], ["dog"]])
                second, second_mask = encoder.encode([[" dog ", "tree"], ["dog"]])
                torch.testing.assert_close(first, second)
                torch.testing.assert_close(first_mask, second_mask)
                self.assertEqual(first_mask.tolist(), [[True, True], [True, False]])
                self.assertEqual(len(tokenizer.calls), 1 if use_cache else 2)
                self.assertEqual(len(encoder.cache), 2 if use_cache else 0)
                self.assertFalse(first.requires_grad)

    def test_online_selection_matches_existing_offline_loaders(self):
        records = kb_records()
        with tempfile.TemporaryDirectory() as directory:
            metadata_path, index_path = write_kb(Path(directory))
            path = Path(directory) / "contexts.parquet"
            row = dict(imgid=7, captions=[record["caption"] for record in records], itm_scores=[.1, .9, .9])
            for column in CUE_COLUMNS:
                row[column] = [record[column] for record in records]
            pq.write_table(pa.Table.from_pylist([row]), path)
            for sort_by in ("clip", "itm"):
                scorer = SimpleNamespace(score_batch=Mock(return_value=[row["itm_scores"]]))
                retriever = OnlineCaptionRetriever(index_path, metadata_path, 3, 2, sort_by, itm_scorer=scorer)
                selected_records = retriever.retrieve(torch.tensor([[1., 0., 0.]]), [Path("query.jpg")])[0]
                for columns in (CUE_COLUMNS, ("attribute_texts", "triplet_texts")):
                    online = select_contexts(selected_records, cue_columns=columns)
                    offline = load_rag_cue_lookup(path, 2, sort_by, cue_columns=columns)[7]
                    self.assertEqual(online, offline)
                online = select_contexts(selected_records, fusion_context_type="captions")
                offline = load_rag_context_lookup(path, 2, sort_by, fusion_context_type="captions")[7]
                self.assertEqual(online, offline)
                expected_cues = load_rag_cue_lookup(path, 2, sort_by)[7]
                for context_type in ("cues,captions", "captions,cues"):
                    combined = select_contexts(selected_records, fusion_context_type=context_type)
                    self.assertEqual(combined, expected_cues + offline)
                    self.assertEqual(combined, load_rag_context_lookup(path, 2, sort_by, context_type)[7])
            self.assertEqual(select_contexts([dict(object_texts=[], attribute_texts=[], triplet_texts=[])]), [])

    def test_real_faiss_retrieval_itm_order_and_cross_dataset_id_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata_path, index_path = write_kb(Path(directory))
            scorer = SimpleNamespace(score_batch=Mock(return_value=[[.1, .9, .9]]))
            retriever = OnlineCaptionRetriever(index_path, metadata_path, 3, 2, "itm", itm_scorer=scorer)
            selected_groups = retriever.retrieve(torch.tensor([[9., 0., 0.]]), [Path("query.jpg")])
            self.assertEqual([record["imgid"] for record in selected_groups[0]], [8, 7])
            self.assertEqual(select_contexts(selected_groups[0]), select_contexts(kb_records()[1:]))
            self.assertEqual(selected_groups[0][0]["attribute_texts"].tolist(), ["green tree", "red dog"])
            self.assertEqual(scorer.score_batch.call_args.args[1], [[record["caption"] for record in kb_records()]])
            # Raw captions preserve duplicate selected slots; metadata IDs are never used as exclusions.
            raw = OnlineCaptionRetriever(index_path, metadata_path, 3, 2, "itm",
                                         itm_scorer=scorer, metadata_columns=["caption"])
            raw_records = raw.retrieve(torch.tensor([[1., 0., 0.]]), [Path("query.jpg")])[0]
            self.assertEqual(select_contexts(raw_records, fusion_context_type="captions"),
                             ["A green tree.", "A green tree."])
            self.assertEqual(set(raw_records[0]), {"caption"})
            clip = OnlineCaptionRetriever(index_path, metadata_path, 3, 1, "clip", metadata_columns=["caption"])
            clip_records = clip.retrieve(torch.tensor([[1., 0., 0.]]), [Path("query.jpg")])[0]
            self.assertEqual(select_contexts(clip_records, fusion_context_type="captions"), ["A red dog."])
            with self.assertRaisesRegex(ValueError, "TOP_K"):
                OnlineCaptionRetriever(index_path, metadata_path, 1, 2, "clip")

            # A second image has a different retrieval order; ITM ties retain that order.
            batched_scorer = SimpleNamespace(score_batch=Mock(side_effect=[[[.1, .9, .9]], [[.1, .9, .9]]]))
            batched = OnlineCaptionRetriever(index_path, metadata_path, 3, 2, "itm",
                                             itm_scorer=batched_scorer, itm_image_batch_size=1)
            selected_groups = batched.retrieve(torch.tensor([[1., 0., 0.], [0., 1., 0.]]),
                                               [Path("first.jpg"), Path("second.jpg")])
            self.assertEqual([[record["imgid"] for record in group] for group in selected_groups], [[8, 7], [8, 7]])
            self.assertEqual([record["caption"] for record in selected_groups[1]], ["A green tree.", "A red dog."])
            self.assertEqual(batched_scorer.score_batch.call_count, 2)

    def test_one_batch_script_from_jpegs_to_predictions_and_timing_log(self):
        cases = [("clip", "cues", False, "flickr30k"), ("itm", "cues", True, "flickr30k"),
                 ("itm", "captions", False, "flickr30k"), ("clip", "cues", False, "mscoco"),
                 ("itm", "cues", False, "mscoco"), ("clip", "cues,captions", False, "flickr30k"),
                 ("itm", "cues,captions", True, "mscoco")]
        for sort_by, context_type, use_cache, dataset_name in cases:
            with self.subTest(sort_by=sort_by, context_type=context_type, use_cache=use_cache, dataset=dataset_name), \
                    tempfile.TemporaryDirectory() as directory, ExitStack() as patches:
                root = Path(directory)
                metadata_path, index_path = write_kb(root)
                image_dir = root / "images"
                relative_dir = "val2014" if dataset_name == "mscoco" else ""
                actual_image_dir = image_dir / relative_dir
                actual_image_dir.mkdir(parents=True)
                for name in ("7.jpg", "8.jpg"):
                    Image.new("RGB", (224, 224), color=(230, 10, 10)).save(actual_image_dir / name)
                # Deliberately overlap COCO metadata IDs; no reference caption is provided or needed.
                test_path = root / "test.parquet"
                image_rows = dict(imgid=[7, 8], filepath=[relative_dir] * 2, filename=["7.jpg", "8.jpg"])
                if dataset_name == "mscoco":
                    image_rows["cocoid"] = [101, 202]
                pd.DataFrame(image_rows).to_parquet(test_path)
                vocab = Vocabulary(freq_threshold=1)
                vocab.build_vocabulary([["a", "red", "dog", "green", "tree"]])
                vocab_path = vocab.save(root / "vocab.json")
                model_kwargs = dict(vocab_size=len(vocab), d_model=16, nheads=2, nlayers=1, dropout=0.,
                                    max_length=6, pad_idx=vocab.pad_idx(), visual_feature_dim=8,
                                    cue_feature_dim=8, fusion_layers=1)
                model = SemanticCueFusionCaptioner(**model_kwargs).eval()
                checkpoint_path = root / "checkpoint.pth"
                torch.save(dict(model_state_dict=model.state_dict(), epoch=4, vocab_state=vocab.to_state(),
                                model_config=dict(pipeline="semantic_cue_fusion", model_kwargs=model_kwargs,
                                                  fusion_context_type=context_type, fusion_cue_types=list(("objects", "attributes", "triplets")) if context_type != "captions" else None)), checkpoint_path)
                visual = CLIPVisionModel(CLIPVisionConfig(hidden_size=8, intermediate_size=16,
                                                         num_hidden_layers=1, num_attention_heads=2,
                                                         image_size=224, patch_size=112)).eval()
                text_model, tokenizer = tiny_clip(), TinyTokenizer()
                encoder_instances = []

                def make_cue_encoder(*args, **kwargs):
                    encoder = CachedCLIPCueEncoder(*args, **kwargs)
                    encoder_instances.append(encoder)
                    return encoder

                accelerator = Accelerator(cpu=True)
                patches.callback(accelerator.free_memory)
                patches.enter_context(patch.object(script, "Accelerator", return_value=accelerator))
                visual_loader = patches.enter_context(patch("src.shared.encoder.CLIPVisionModel.from_pretrained", return_value=visual))
                retrieval_loader = patches.enter_context(patch.object(script, "CLIPImageEmbeddingEncoder", return_value=TinyRetrievalEncoder()))
                patches.enter_context(patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer))
                patches.enter_context(patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=text_model))
                patches.enter_context(patch.object(script, "CachedCLIPCueEncoder", side_effect=make_cue_encoder))
                scorer = SimpleNamespace(revision="test", score_batch=lambda paths, captions: [[.1, .9, .9] for _ in paths])
                scorer_factory = patches.enter_context(patch.object(script, "BlipITMScorer", return_value=scorer))
                predictions_path, log_path = root / "predictions.json", root / "log.json"
                patches.enter_context(patch.multiple(
                    script, BATCH_SIZE=2, NUM_WORKERS=0, DMODEL=16, NHEADS=2, NLAYERS=1, DROPOUT=0.,
                    MAX_LENGTH=6, BEAM_SIZE=2, CUE_FUSION_NLAYERS=1, CUE_TEXT_BATCH_SIZE=16,
                    FUSION_CONTEXT_TYPE=context_type, FUSION_CUE_COLUMNS=CUE_COLUMNS,
                    FUSION_CUE_TYPES=("objects", "attributes", "triplets"),
                    TEXT_RAG_CAPTION_SORT_BY=sort_by, TOP_K_CAPTIONS=2, I2T_RETRIEVAL_TOP_K=3,
                    BLIP_ITM_IMAGE_BATCH_SIZE=1, I2T_KB_METADATA_PATH=metadata_path,
                    I2T_KB_FAISS_INDEX_PATH=index_path, VOCAB_PATH=vocab_path,
                    INFERENCE_DF_PATH=test_path, IMAGES_DIR=image_dir,
                    BEST_CHECKPOINT_PATH=checkpoint_path, PREDICTIONS_PATH=predictions_path,
                ))
                arguments = ["--log-path", str(log_path)]
                if use_cache:
                    arguments.append("--use-cache")
                with redirect_stdout(io.StringIO()):
                    script.main(arguments)
                predictions = json.loads(predictions_path.read_text())
                self.assertEqual([row["imgid"] for row in predictions], [7, 8])
                expected_fields = {"imgid", "caption", "cocoid"} if dataset_name == "mscoco" else {"imgid", "caption"}
                self.assertTrue(all(set(row) == expected_fields for row in predictions))
                if dataset_name == "mscoco":
                    self.assertEqual([row["cocoid"] for row in predictions], [101, 202])
                self.assertEqual(bool(encoder_instances[0].cache), use_cache)
                self.assertEqual(scorer_factory.call_count, int(sort_by == "itm"))
                self.assertEqual(visual_loader.call_args.kwargs["torch_dtype"], torch.float32)
                self.assertEqual(retrieval_loader.call_args.kwargs["precision"], "fp32")
                log = json.loads(log_path.read_text())
                self.assertEqual(log["test_df_path"], str(test_path))
                self.assertEqual(log["images_dir"], str(image_dir))
                self.assertEqual(log["checkpoint_epoch"], 4)
                self.assertEqual(log["generation_config"]["use_cache"], use_cache)
                self.assertEqual(log["generation_config"]["num_workers"], 0)
                self.assertEqual(log["generation_config"]["image_encoding_precision"], "fp32")
                self.assertEqual(log["generation_config"]["fusion_context_type"], context_type)
                self.assertEqual(log["generation_config"]["fusion_cue_types"],
                                 ["objects", "attributes", "triplets"] if context_type != "captions" else None)
                self.assertEqual(log["num_images"], 2)
                self.assertGreater(log["total_generation_seconds"], 0)
                self.assertAlmostEqual(log["seconds_per_image"], log["total_generation_seconds"] / 2)

                # Compare against the existing decoder from the same weights and direct visual/cue tensors.
                selected_records = kb_records()[1:] if sort_by == "itm" else kb_records()[:2]
                contexts = select_contexts(selected_records, fusion_context_type=context_type)
                with Image.open(actual_image_dir / "7.jpg") as image:
                    pixels = create_clip_transform()(image.convert("RGB")).unsqueeze(0)
                with torch.no_grad():
                    features = visual(pixel_values=pixels).last_hidden_state
                    cue_features, cue_mask = encoder_instances[0].encode([contexts])
                    memory = model.encode_memory(features, cue_features, cue_mask, include_cls_token=False)
                    expected = beam_search(model.decoder, memory, vocab, beam_size=2, max_length=6)
                expected_caption = " ".join(vocab.decode(expected[0].tolist(), skip_special_tokens=True))
                self.assertTrue(all(row["caption"] == expected_caption for row in predictions))
                self.assertEqual(len(list(root.glob("*.h5"))), 0)

                if sort_by == "clip":
                    # Same vocabulary size is insufficient: token IDs must also match training.
                    checkpoint = torch.load(checkpoint_path, weights_only=True)
                    checkpoint["vocab_state"]["itos"] = list(reversed(vocab.itos))
                    torch.save(checkpoint, checkpoint_path)
                    with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Vocabulary token IDs"):
                        script.main(arguments)

                    checkpoint["vocab_state"] = vocab.to_state()
                    checkpoint["model_config"]["fusion_context_type"] = "captions"
                    torch.save(checkpoint, checkpoint_path)
                    with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "fusion_context_type"):
                        script.main(arguments)


if __name__ == "__main__":
    unittest.main()
