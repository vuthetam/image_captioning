"""Single-image profiling checks: real FAISS/fusion/beam search, no model downloads."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from script.semantic_cue_fusion import profile_flops as script
from src.semantic_cue_fusion.models import SemanticCueFusionCaptioner
from src.shared.cues.dataset import CUE_COLUMNS, select_contexts
from src.shared.inference import beam_search
from src.shared.retrieval import OnlineCaptionRetriever
from src.shared.vocabulary import Vocabulary


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 8)
        self.output_dim = 8

    def forward(self, pixels):
        vector = self.projection(pixels.mean(dim=(2, 3)))
        return vector.unsqueeze(1).expand(-1, 5, -1)


class TinyRetrieval(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_dim = 3
        self.preprocess = transforms.ToTensor()

    def forward(self, pixels):
        return pixels.mean(dim=(2, 3))


class TinyCues:
    def __init__(self):
        self.model = nn.Linear(1, 4).eval()
        self.output_dim = 4
        self.use_cache = False
        self.cache = {}
        self.calls = []

    def encode(self, groups):
        self.calls.append(groups)
        vectors = torch.tensor([[len(text)] for text in groups[0]], dtype=torch.float32).reshape(-1, 1)
        features = self.model(vectors).unsqueeze(0)
        mask = torch.ones(features.shape[:2], dtype=torch.bool)
        return features, mask


class TinyITM:
    def __init__(self):
        self.model = nn.Linear(1, 1, bias=False).eval()
        with torch.no_grad():
            self.model.weight.fill_(1)

    def score_batch(self, paths, caption_groups):
        # A tie also checks stable ITM sorting of the FAISS candidate order.
        values = torch.tensor([[0.1], [0.9], [0.9]])
        return [self.model(values).squeeze(-1).tolist()]


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(torch.set_num_threads, self.previous_threads)
        self.root = Path(self.directory.name)
        self.image_path = self.root / "query.jpg"
        Image.new("RGB", (8, 8), color=(255, 0, 0)).save(self.image_path)
        self.row = SimpleNamespace(imgid=7, filepath="", filename=self.image_path.name)

        self.metadata_path = self.root / "kb.parquet"
        self.index_path = self.root / "kb.faiss"
        pd.DataFrame([
            dict(caption="A red dog.", object_texts=["dog"], attribute_texts=["red dog"], triplet_texts=[]),
            dict(caption="A green tree.", object_texts=["tree"], attribute_texts=["green tree"], triplet_texts=[]),
            dict(caption="A dog on grass.", object_texts=["dog"], attribute_texts=[], triplet_texts=["dog on grass"]),
        ]).to_parquet(self.metadata_path, index=False)
        index = faiss.IndexFlatIP(3)
        index.add(np.array([[1., 0., 0.], [.8, .2, 0.], [0., 1., 0.]], dtype=np.float32))
        faiss.write_index(index, str(self.index_path))

        self.vocab = Vocabulary(freq_threshold=1)
        self.vocab.build_vocabulary([["a", "dog", "tree", "grass"]])
        self.model_kwargs = dict(vocab_size=len(self.vocab), d_model=8, nheads=2, nlayers=1,
                                 dropout=0., max_length=5, pad_idx=self.vocab.pad_idx(),
                                 visual_feature_dim=8, cue_feature_dim=4, fusion_layers=1)
        self.model = SemanticCueFusionCaptioner(**self.model_kwargs).eval().requires_grad_(False)
        self.profiler = script.PipelineProfiler(
            self.model, self.vocab, TinyVisual().eval(), TinyRetrieval().eval(),
            self.retriever("itm"), TinyCues(), torch.device("cpu"),
        )
        self.profiler.visual_transform = transforms.ToTensor()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for key, value in dict(IMAGES_DIR=self.root, BEAM_SIZE=2, MAX_LENGTH=5, FUSION_CONTEXT_TYPE="cues",
                               FUSION_CUE_COLUMNS=CUE_COLUMNS, TOP_K_CAPTIONS=2,
                               I2T_RETRIEVAL_TOP_K=3, TEXT_RAG_CAPTION_SORT_BY="itm").items():
            self.stack.enter_context(patch.object(script.config, key, value))

    def retriever(self, sort_by):
        return OnlineCaptionRetriever(self.index_path, self.metadata_path, 3, 2, sort_by,
                                      itm_scorer=TinyITM() if sort_by == "itm" else None)

    def test_profile_matches_production_retrieval_and_generation(self):
        result = self.profiler.run_image(self.row, "flops")
        with torch.no_grad():
            visual_pixels, retrieval_pixels = self.profiler.load_pixels(self.image_path)
            records = self.profiler.retriever.retrieve(self.profiler.retrieval_encoder(retrieval_pixels), [self.image_path])[0]
            contexts = select_contexts(records)
            cues, mask = self.profiler.cue_encoder.encode([contexts])
            memory = self.model.encode_memory(self.profiler.visual_encoder(visual_pixels), cues, mask, include_cls_token=False)
            expected_ids = beam_search(self.model.decoder, memory, self.vocab, beam_size=2, max_length=5)[0].tolist()
        self.assertEqual(result["contexts"], contexts)
        self.assertEqual(result["selected_candidate_positions"], [1, 2])
        self.assertEqual(result["token_ids"], expected_ids)
        self.assertEqual(result["candidate_indices"], [0, 1, 2])
        self.assertTrue(result["decoder_input_shapes"])
        self.assertTrue(all(shape[0] == 2 for shape in result["decoder_input_shapes"]))
        self.assertIsNone(result["stages"]["faiss_search"]["total_flops"])
        self.assertIsNone(result["full_pipeline_flops"])
        totals = []
        for name in ("visual_encoder", "retrieval_image_encoder", "blip_itm", "cue_encoder", "cue_fusion", "decoder_beam_search"):
            stage = result["stages"][name]
            self.assertGreater(stage["total_flops"], 0, name)
            self.assertEqual(stage["total_flops"], stage["pytorch_flops"] + stage["additional_flops"])
            self.assertEqual(stage["total_flops"], sum(stage["by_module"]["Global"].values()))
            self.assertTrue(any(key != "Global" for key in stage["by_module"]))
            totals.append(stage["total_flops"])
        self.assertEqual(result["neural_total_flops"], sum(totals))
        self.assertEqual(self.profiler.cue_encoder.cache, {})
        json.dumps(result)

    def test_latency_and_warmup_disable_counter_and_keep_workload(self):
        flops = self.profiler.run_image(self.row, "flops")
        with patch.object(script, "ExtendedFlopCounterMode", side_effect=AssertionError("Counter enabled during timing")):
            warmup = self.profiler.run_image(self.row, "warmup")
            latency = self.profiler.run_image(self.row, "latency")
        self.assertEqual(warmup["token_ids"], flops["token_ids"])
        summary = script.summarize([flops], [latency])
        self.assertEqual(summary["workload_mismatch_imgids"], [])
        self.assertIsNone(summary["stages"]["faiss_search"]["flops"])
        self.assertIsNone(summary["end_to_end_ms"]["std_sample"])
        self.assertGreater(latency["end_to_end_ms"], 0)
        self.assertGreaterEqual(latency["end_to_end_ms"], sum(stage["latency_ms"] for stage in latency["stages"].values()))
        with patch.object(script, "synchronize", side_effect=AssertionError("CPU FAISS should not synchronize CUDA")):
            self.profiler.measure("faiss_search", lambda: None, "latency", {})
        changed = dict(latency, token_ids=[-1])
        self.assertEqual(script.summarize([flops], [changed])["workload_mismatch_imgids"], [7])
        with self.assertRaisesRegex(ValueError, "same nonempty image list"):
            script.summarize([flops], [])

    def test_clip_sort_skips_itm_and_empty_cues_still_decode(self):
        self.profiler.retriever = self.retriever("clip")
        with patch.object(script.config, "FUSION_CONTEXT_TYPE", "captions,cues"):
            result = self.profiler.run_image(self.row, "flops")
            self.assertEqual(result["stages"]["blip_itm"]["status"], "skipped_clip_sort")
            self.assertEqual(result["selected_candidate_positions"], [0, 1])
            self.assertEqual(result["contexts"][-2:], ["A red dog.", "A green tree."])
        for column in CUE_COLUMNS:
            self.profiler.retriever.metadata[column] = [[] for _ in range(3)]
        result = self.profiler.run_image(self.row, "flops")
        self.assertEqual(result["contexts"], [])
        self.assertTrue(result["decoder_input_shapes"])

    def test_cli_writes_complete_report_for_one_image(self):
        checkpoint_path = self.root / "checkpoint.pth"
        checkpoint_path.touch()
        vocab_path = self.vocab.save(self.root / "vocab.json")
        dataframe_path = self.root / "inference.parquet"
        pd.DataFrame([vars(self.row)]).to_parquet(dataframe_path, index=False)
        output = self.root / "reports" / "profile.json"
        with ExitStack() as stack:
            for key, value in dict(BEST_CHECKPOINT_PATH=checkpoint_path, VOCAB_PATH=vocab_path,
                                   INFERENCE_DF_PATH=dataframe_path, I2T_KB_METADATA_PATH=self.metadata_path,
                                   I2T_KB_FAISS_INDEX_PATH=self.index_path).items():
                stack.enter_context(patch.object(script.config, key, value))
            stack.enter_context(patch.object(script, "load_pipeline", return_value=(self.profiler, 3, {})))
            stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
            stack.enter_context(patch.dict("os.environ", {"WORLD_SIZE": "1"}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            script.main(["--num-images", "1", "--warmup-batches", "1", "--output", str(output)])
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["checkpoint_epoch"], 3)
        self.assertEqual(report["workload"]["imgids"], [7])
        self.assertEqual(report["workload"]["num_workers"], 0)
        self.assertFalse(report["workload"]["cache"])
        self.assertEqual(len(report["flops_per_image"]), 1)
        self.assertEqual(len(report["latency_per_image"]), 1)
        self.assertEqual(report["summary"]["workload_mismatch_imgids"], [])
        self.assertIsNone(report["summary"]["full_pipeline_flops"])
        self.assertFalse((self.root / "predictions.json").exists())

    def test_loader_reads_checkpoint_and_rejects_config_or_vocab_mismatch(self):
        checkpoint_path = self.root / "checkpoint.pth"
        vocab_path = self.vocab.save(self.root / "vocab.json")
        model_config = {"pipeline": "semantic_cue_fusion", "model_kwargs": self.model_kwargs, "top_k": 2}
        checkpoint = dict(epoch=3, model_state_dict=self.model.state_dict(), model_config=model_config,
                          vocab_state=self.vocab.to_state())
        torch.save(checkpoint, checkpoint_path)
        with ExitStack() as stack:
            for key, value in dict(BEST_CHECKPOINT_PATH=checkpoint_path, VOCAB_PATH=vocab_path,
                                   I2T_KB_METADATA_PATH=self.metadata_path, I2T_KB_FAISS_INDEX_PATH=self.index_path,
                                   DMODEL=8, NHEADS=2, NLAYERS=1, DROPOUT=0., CUE_FUSION_NLAYERS=1).items():
                stack.enter_context(patch.object(script.config, key, value))
            stack.enter_context(patch.object(script, "CLIPVisualEncoder", return_value=self.profiler.visual_encoder))
            stack.enter_context(patch.object(script, "CLIPImageEmbeddingEncoder", return_value=self.profiler.retrieval_encoder))
            cue_factory = stack.enter_context(patch.object(script, "CachedCLIPCueEncoder", return_value=self.profiler.cue_encoder))
            stack.enter_context(patch.object(script, "BlipITMScorer", return_value=TinyITM()))
            loaded, epoch, saved = script.load_pipeline(torch.device("cpu"))
            self.assertEqual(epoch, 3)
            self.assertEqual(saved, model_config)
            self.assertFalse(loaded.model.training)
            self.assertFalse(any(parameter.requires_grad for parameter in loaded.model.parameters()))
            cue_factory.assert_called_once_with(script.config.VISUAL_ENCODER_MODEL, torch.device("cpu"),
                                                script.config.CUE_TEXT_BATCH_SIZE, use_cache=False)
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(loaded.model.state_dict()[key], value)
            with patch.object(script.config, "TOP_K_CAPTIONS", 3):
                with self.assertRaisesRegex(ValueError, "configuration differs for top_k"):
                    script.load_pipeline(torch.device("cpu"))
            checkpoint["vocab_state"]["itos"] = list(reversed(self.vocab.itos))
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "Vocabulary token IDs differ"):
                script.load_pipeline(torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
