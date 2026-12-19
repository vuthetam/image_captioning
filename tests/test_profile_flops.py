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
        self.model = nn.Module()
        self.model.visual = nn.Linear(3, 3, bias=False)
        self.model.text = nn.Linear(3, 17)  # Unused OpenCLIP text tower.
        with torch.no_grad():
            self.model.visual.weight.copy_(torch.eye(3))

    def forward(self, pixels):
        return self.model.visual(pixels.mean(dim=(2, 3)))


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
        self.model = nn.Module()
        self.model.vision_model = nn.Linear(1, 1, bias=False)
        self.model.text_encoder = nn.Linear(1, 1, bias=False)
        self.model.itm_head = nn.Linear(1, 1, bias=False)
        self.model.vision_proj = nn.Linear(1, 2)  # Unused contrastive heads.
        self.model.text_proj = nn.Linear(1, 2)
        with torch.no_grad():
            for module in (self.model.vision_model, self.model.text_encoder, self.model.itm_head):
                module.weight.fill_(1)
        self.model.eval().requires_grad_(False)

    def score_batch(self, paths, caption_groups):
        # A tie also checks stable ITM sorting of the FAISS candidate order.
        values = torch.tensor([[0.1], [0.9], [0.9]])
        features = self.model.text_encoder(self.model.vision_model(values))
        return [self.model.itm_head(features).squeeze(-1).tolist()]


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

    def test_parameter_counts_include_frozen_weights_but_exclude_unused_modules(self):
        counts = self.profiler.get_parameter_counts()
        self.assertEqual(counts, {
            "image_loading": None, "visual_encoder": 32, "retrieval_image_encoder": 9,
            "faiss_retrieval": None, "blip_itm": 3, "context_selection": None,
            "cue_encoder": 8, "cue_fusion": 1016, "caption_generation": 35601,
        })
        self.assertFalse(any(parameter.requires_grad for parameter in self.model.parameters()))
        self.assertEqual(counts["cue_fusion"] + counts["caption_generation"], script.count_parameters(self.model))
        self.assertGreater(script.count_parameters(self.profiler.retrieval_encoder), counts["retrieval_image_encoder"])
        self.assertGreater(script.count_parameters(self.profiler.retriever.itm_scorer.model), counts["blip_itm"])
        self.profiler.retriever = self.retriever("clip")
        self.assertIsNone(self.profiler.get_parameter_counts()["blip_itm"])

    def test_parameter_count_deduplicates_shared_weights_and_ignores_buffers(self):
        first = nn.Linear(3, 3, bias=False).requires_grad_(False)
        second = nn.Linear(3, 3, bias=False)
        second.weight = first.weight
        second.register_buffer("cache", torch.zeros(100))
        self.assertEqual(script.count_parameters(first, second), 9)

    def test_profile_matches_production_retrieval_and_generation(self):
        with patch.object(self.profiler, "load_image", wraps=self.profiler.load_image) as load_image:
            result = self.profiler.run_image(self.row, "flops")
        load_image.assert_called_once_with(self.image_path)
        with torch.no_grad():
            with self.profiler.load_image(self.image_path) as image:
                visual_pixels = self.profiler.visual_transform(image).unsqueeze(0)
                retrieval_pixels = self.profiler.retrieval_encoder.preprocess(image).unsqueeze(0)
            records = self.profiler.retriever.retrieve(self.profiler.retrieval_encoder(retrieval_pixels), [self.image_path])[0]
            contexts = select_contexts(records)
            cues, mask = self.profiler.cue_encoder.encode([contexts])
            memory = self.model.encode_memory(self.profiler.visual_encoder(visual_pixels), cues, mask, include_cls_token=False)
            with script.ExtendedFlopCounterMode(display=False) as counter:
                expected_sequences = beam_search(self.model.decoder, memory, self.vocab, beam_size=2, max_length=5)
            expected_ids = expected_sequences[0].tolist()
            expected_generation_flops = counter.get_breakdown()["total_flops"]
        self.assertEqual(result["contexts"], contexts)
        self.assertEqual(result["selected_candidate_positions"], [1, 2])
        self.assertEqual(result["token_ids"], expected_ids)
        self.assertEqual(result["stages"]["caption_generation"]["total_flops"], expected_generation_flops)
        self.assertEqual(result["candidate_indices"], [0, 1, 2])
        self.assertTrue(result["decoder_input_shapes"])
        self.assertTrue(all(shape[0] == 2 for shape in result["decoder_input_shapes"]))
        self.assertIsNone(result["stages"]["faiss_retrieval"]["total_flops"])
        self.assertIsNone(result["full_pipeline_flops"])
        totals = []
        for name in ("visual_encoder", "retrieval_image_encoder", "blip_itm", "cue_encoder", "cue_fusion", "caption_generation"):
            stage = result["stages"][name]
            self.assertGreater(stage["total_flops"], 0, name)
            self.assertEqual(stage["total_flops"], stage["pytorch_flops"] + stage["additional_flops"])
            self.assertEqual(stage["total_flops"], sum(stage["by_module"]["Global"].values()))
            self.assertTrue(any(key != "Global" for key in stage["by_module"]))
            totals.append(stage["total_flops"])
        self.assertEqual(result["neural_total_flops"], sum(totals))
        self.assertEqual(self.profiler.cue_encoder.cache, {})
        json.dumps(result)

    def test_timing_includes_shared_loading_once_and_vocabulary_decoding(self):
        clock = [0.0]
        original_decode = self.vocab.decode
        original_load_image = self.profiler.load_image

        def load_image(path):
            clock[0] += 10.0
            return original_load_image(path)

        def decode(token_ids, skip_special_tokens=False):
            clock[0] += 0.25
            return original_decode(token_ids, skip_special_tokens=skip_special_tokens)

        with patch.object(script, "perf_counter", side_effect=lambda: clock[0]), \
                patch.object(self.profiler, "load_image", side_effect=load_image) as load_call, \
                patch.object(self.vocab, "decode", side_effect=decode) as decode_call:
            result = self.profiler.run_image(self.row, "latency")
        load_call.assert_called_once_with(self.image_path)
        decode_call.assert_called_once_with(result["token_ids"], skip_special_tokens=True)
        self.assertEqual(result["stages"]["caption_generation"]["latency_ms"], 250.0)
        self.assertEqual(result["stages"]["image_loading"]["latency_ms"], 10000.0)
        self.assertEqual(result["end_to_end_ms"], 10250.0)
        self.assertEqual(result["caption"], " ".join(original_decode(result["token_ids"], skip_special_tokens=True)))

    def test_itm_and_context_selection_have_separate_timers(self):
        clock = [0.0]
        original_score = self.profiler.retriever.itm_scorer.score_batch
        original_select = script.select_contexts

        def score(image_paths, caption_groups):
            clock[0] += 0.125
            return original_score(image_paths, caption_groups)

        def select(*args, **kwargs):
            clock[0] += 0.25
            return original_select(*args, **kwargs)

        with patch.object(script, "perf_counter", side_effect=lambda: clock[0]), \
                patch.object(self.profiler.retriever.itm_scorer, "score_batch", side_effect=score) as score_call, \
                patch.object(script, "select_contexts", side_effect=select) as select_call:
            result = self.profiler.run_image(self.row, "latency")
        score_call.assert_called_once()
        select_call.assert_called_once()
        self.assertEqual(result["stages"]["blip_itm"]["latency_ms"], 125.0)
        self.assertEqual(result["stages"]["context_selection"]["latency_ms"], 250.0)
        self.assertNotIn("context_reranking", result["stages"])
        self.assertEqual(result["selected_candidate_positions"], [1, 2])

    def test_encoder_timing_includes_preparation_but_flops_excludes_it(self):
        encoder = nn.Linear(3, 2).eval()
        clock = [0.0]
        events = []

        def prepare():
            events.append("prepare")
            clock[0] += 2.0
            return torch.ones(1, 3) * 2

        def forward(pixels):
            events.append("forward")
            clock[0] += 3.0
            return encoder(pixels)

        def now():
            events.append("clock")
            return clock[0]

        with torch.no_grad():
            pixels = prepare()
            with script.ExtendedFlopCounterMode(display=False) as counter:
                expected = encoder(pixels)
            reference_flops = counter.get_breakdown()["total_flops"]
            stages = {}
            actual = self.profiler.measure("visual_encoder", forward, "flops", stages, encoder, prepare=prepare)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(stages["visual_encoder"]["total_flops"], reference_flops)

            events.clear()
            with patch.object(script, "perf_counter", side_effect=now), \
                    patch.object(script, "synchronize", side_effect=lambda device: events.append("synchronize")):
                actual = self.profiler.measure("visual_encoder", forward, "latency", stages, encoder, prepare=prepare)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(stages["visual_encoder"]["latency_ms"], 5000.0)
            self.assertEqual(events, ["synchronize", "clock", "prepare", "forward", "synchronize", "clock"])

    def test_latency_and_warmup_disable_counter_and_keep_workload(self):
        flops = self.profiler.run_image(self.row, "flops")
        with patch.object(script, "ExtendedFlopCounterMode", side_effect=AssertionError("Counter enabled during timing")):
            warmup = self.profiler.run_image(self.row, "warmup")
            latency = self.profiler.run_image(self.row, "latency")
        self.assertEqual(warmup["token_ids"], flops["token_ids"])
        summary = script.summarize([flops], [latency])
        self.assertEqual(summary["workload_mismatch_imgids"], [])
        self.assertIsNone(summary["stages"]["faiss_retrieval"]["flops"])
        self.assertIsNone(summary["end_to_end_ms"]["std_sample"])
        self.assertGreater(latency["end_to_end_ms"], 0)
        self.assertGreaterEqual(latency["end_to_end_ms"], sum(stage["latency_ms"] for stage in latency["stages"].values()))
        with patch.object(script, "synchronize", side_effect=AssertionError("CPU FAISS should not synchronize CUDA")):
            self.profiler.measure("faiss_retrieval", lambda: None, "latency", {})
        changed = dict(latency, token_ids=[-1])
        self.assertEqual(script.summarize([flops], [changed])["workload_mismatch_imgids"], [7])
        with self.assertRaisesRegex(ValueError, "same nonempty image list"):
            script.summarize([flops], [])

    def test_clip_sort_skips_itm_and_empty_cues_still_decode(self):
        self.profiler.retriever = self.retriever("clip")
        with patch.object(script.config, "FUSION_CONTEXT_TYPE", "captions,cues"):
            with patch.object(TinyITM, "score_batch", side_effect=AssertionError("CLIP sort must skip ITM")):
                result = self.profiler.run_image(self.row, "flops")
            self.assertEqual(result["stages"]["blip_itm"]["status"], "skipped_clip_sort")
            self.assertIsNone(result["stages"]["context_selection"]["total_flops"])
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
        console = io.StringIO()
        with ExitStack() as stack:
            for key, value in dict(BEST_CHECKPOINT_PATH=checkpoint_path, VOCAB_PATH=vocab_path,
                                   INFERENCE_DF_PATH=dataframe_path, I2T_KB_METADATA_PATH=self.metadata_path,
                                   I2T_KB_FAISS_INDEX_PATH=self.index_path).items():
                stack.enter_context(patch.object(script.config, key, value))
            stack.enter_context(patch.object(script, "load_pipeline", return_value=(self.profiler, 3, {})))
            parameter_count_call = stack.enter_context(patch.object(self.profiler, "get_parameter_counts",
                                                                    wraps=self.profiler.get_parameter_counts))
            stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
            stack.enter_context(patch.dict("os.environ", {"WORLD_SIZE": "1"}))
            stack.enter_context(redirect_stdout(console))
            script.main(["--num-images", "1", "--warmup-batches", "1", "--output", str(output)])
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["checkpoint_epoch"], 3)
        parameter_count_call.assert_called_once_with()
        self.assertEqual(report["component_parameters"]["cue_fusion"], 1016)
        self.assertEqual(report["component_parameters"]["caption_generation"], 35601)
        self.assertIsNone(report["component_parameters"]["faiss_retrieval"])
        self.assertIn("Params (M)", console.getvalue())
        self.assertEqual(report["workload"]["imgids"], [7])
        self.assertEqual(report["workload"]["num_workers"], 0)
        self.assertFalse(report["workload"]["cache"])
        self.assertEqual(len(report["flops_per_image"]), 1)
        self.assertEqual(len(report["latency_per_image"]), 1)
        self.assertIn("image_loading", report["summary"]["stages"])
        self.assertNotIn("image_loading_preprocessing", report["summary"]["stages"])
        self.assertIn("faiss_retrieval", report["summary"]["stages"])
        self.assertIn("caption_generation", report["summary"]["stages"])
        self.assertIn("blip_itm", report["summary"]["stages"])
        self.assertIn("context_selection", report["summary"]["stages"])
        for name in ("query_preparation", "faiss_search", "metadata_lookup", "decoder_beam_search",
                     "caption_formatting", "context_reranking"):
            self.assertNotIn(name, report["summary"]["stages"])
        self.assertIn("image_encoder_latency", report["measurement_scope"])
        self.assertIn("faiss_retrieval", report["measurement_scope"])
        self.assertIn("caption_generation", report["measurement_scope"])
        self.assertIn("blip_itm", report["measurement_scope"])
        self.assertIn("context_selection", report["measurement_scope"])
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
