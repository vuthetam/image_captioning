"""Profile online Semantic Cue Fusion FLOPs and serialized per-image latency."""

import argparse
from functools import partial
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from statistics import mean, stdev
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import faiss
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from tqdm.auto import tqdm

from src.semantic_cue_fusion.models import SemanticCueFusionCaptioner
from src.shared import config
from src.shared.blip_itm import BlipITMScorer
from src.shared.checkpoint import load_checkpoint
from src.shared.cues.dataset import select_contexts
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.shared.dataset import rag_caption_order
from src.shared.encoder import CLIPImageEmbeddingEncoder, CLIPVisualEncoder, create_clip_transform
from src.shared.flop_counter import ExtendedFlopCounterMode
from src.shared.inference import beam_search
from src.shared.retrieval import OnlineCaptionRetriever
from src.shared.utils import setup_reproducibility
from src.shared.vocabulary import Vocabulary


class _ProfileCall(nn.Module):
    """Expose module names even when the entry point is encode_memory/encode_image."""

    def __init__(self, function, module):
        super().__init__()
        self.component = module
        self.function = function

    def forward(self):
        return self.function()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def count_parameters(*modules):
    """Count unique parameter elements, including frozen weights; exclude buffers."""
    parameters = {id(parameter): parameter for module in modules for parameter in module.parameters()}
    return sum(parameter.numel() for parameter in parameters.values())


def describe(values):
    return {
        "count": len(values), "mean": mean(values),
        "std_sample": stdev(values) if len(values) > 1 else None,
        "min": min(values), "max": max(values), "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


class PipelineProfiler:
    def __init__(self, model, vocab, visual_encoder, retrieval_encoder, retriever, cue_encoder, device):
        self.model = model
        self.vocab = vocab
        self.visual_encoder = visual_encoder
        self.retrieval_encoder = retrieval_encoder
        self.retriever = retriever
        self.cue_encoder = cue_encoder
        self.device = device
        self.visual_transform = create_clip_transform()

    def get_parameter_counts(self):
        itm_model = self.retriever.itm_scorer.model if self.retriever.caption_sort_by == "itm" else None
        components = {
            "image_loading": (),
            "visual_encoder": (self.visual_encoder,),
            "retrieval_image_encoder": (self.retrieval_encoder.model.visual,),
            "faiss_retrieval": (),
            "blip_itm": (itm_model.vision_model, itm_model.text_encoder, itm_model.itm_head) if itm_model is not None else (),
            "context_selection": (),
            "cue_encoder": (self.cue_encoder.model,),
            "cue_fusion": (self.model.visual_projector, self.model.cue_projector, self.model.fusion),
            "caption_generation": (self.model.decoder,),
        }
        return {name: count_parameters(*modules) if modules else None for name, modules in components.items()}

    def measure(self, name, function, mode, stages, module=None, prepare=None):
        # Preprocessing belongs to encoder latency, but not to neural FLOPs.
        if mode == "flops" and prepare is not None:
            function = partial(function, prepare())
            prepare = None
        if mode == "warmup":
            return function(prepare()) if prepare is not None else function()
        if mode == "flops":
            if module is None:
                output = function()
                stages[name] = {"total_flops": None, "scope": "outside_neural_flop_count"}
                return output
            call = _ProfileCall(function, module)
            with ExtendedFlopCounterMode(display=False) as counter:
                output = call()
            stages[name] = {
                **counter.get_breakdown(),
                "by_module": {
                    key: {str(operator): int(value) for operator, value in operators.items()}
                    for key, operators in counter.get_flop_counts().items()
                },
                "unhandled_ops": dict(counter.get_unhandled_ops()),
            }
            return output

        # CPU-only stages (especially FAISS) must not include CUDA barrier cost.
        uses_cuda = module is not None
        if uses_cuda:
            synchronize(self.device)
        started = perf_counter()
        output = function(prepare()) if prepare is not None else function()
        if uses_cuda:
            synchronize(self.device)
        stages[name] = {"latency_ms": (perf_counter() - started) * 1000}
        return output

    def load_image(self, path):
        with Image.open(path) as original:
            return original.convert("RGB")

    def retrieve_candidates(self, embeddings):
        features = np.array(embeddings.detach().float().cpu().numpy(), dtype=np.float32, copy=True)
        if features.shape != (1, self.retriever.index.d) or not np.isfinite(features).all():
            raise ValueError("Retrieval query must be finite and match the caption index.")

        faiss.normalize_L2(features)
        _, indices = self.retriever.index.search(features, self.retriever.candidate_top_k)
        if (indices < 0).any() or (indices >= len(self.retriever.metadata)).any():
            raise ValueError("FAISS returned invalid caption indices.")
        indices = indices[0]
        records = self.retriever.metadata.iloc[indices].to_dict("records")
        return indices, records

    def choose_contexts(self, records, scores):
        order = rag_caption_order(len(records), self.retriever.caption_sort_by, scores)
        selected_indices = order[:self.retriever.top_k]
        selected_records = [records[index] for index in selected_indices]
        contexts = select_contexts(selected_records, fusion_context_type=config.FUSION_CONTEXT_TYPE,
                                   cue_columns=config.FUSION_CUE_COLUMNS)
        return contexts, selected_indices

    @torch.no_grad()
    def run_image(self, row, mode):
        if mode not in {"flops", "latency", "warmup"}:
            raise ValueError(f"Unknown profiling mode: {mode}")
        stages = {}
        path = config.IMAGES_DIR / row.filepath / row.filename
        if mode == "latency":
            synchronize(self.device)
        started = perf_counter() if mode == "latency" else None

        with self.measure("image_loading", lambda: self.load_image(path), mode, stages) as image:
            visual_features = self.measure(
                "visual_encoder", lambda pixels: self.visual_encoder(pixels), mode, stages, self.visual_encoder,
                prepare=lambda: self.visual_transform(image).unsqueeze(0).to(self.device),
            )
            embeddings = self.measure(
                "retrieval_image_encoder", lambda pixels: self.retrieval_encoder(pixels), mode, stages, self.retrieval_encoder,
                prepare=lambda: self.retrieval_encoder.preprocess(image).unsqueeze(0).to(self.device),
            )
        indices, records = self.measure(
            "faiss_retrieval", lambda: self.retrieve_candidates(embeddings), mode, stages,
        )
        if self.retriever.caption_sort_by == "itm":
            captions = [record["caption"] for record in records]
            scores = self.measure(
                "blip_itm", lambda: self.retriever.itm_scorer.score_batch([path], [captions]),
                mode, stages, self.retriever.itm_scorer.model,
            )[0]
        else:
            scores = None
            stages["blip_itm"] = {"total_flops": 0, "latency_ms": 0.0, "status": "skipped_clip_sort"}
        contexts, selected_indices = self.measure(
            "context_selection", lambda: self.choose_contexts(records, scores), mode, stages,
        )
        cue_features, cue_mask = self.measure(
            "cue_encoder", lambda: self.cue_encoder.encode([contexts]), mode, stages, self.cue_encoder.model,
        )
        memory = self.measure(
            "cue_fusion", lambda: self.model.encode_memory(
                visual_inputs=visual_features, cue_features=cue_features,
                cue_attention_mask=cue_mask, include_cls_token=False,
            ), mode, stages, self.model,
        )

        decoder_inputs = []

        def capture_decoder_input(module, args, kwargs):
            input_ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
            decoder_inputs.append(list(input_ids.shape))

        def generate_caption():
            sequences = beam_search(
                self.model.decoder, memory, self.vocab,
                beam_size=config.BEAM_SIZE, max_length=config.MAX_LENGTH,
            )
            token_ids = sequences[0].tolist()
            words = self.vocab.decode(token_ids, skip_special_tokens=True)
            return token_ids, " ".join(words)

        handle = self.model.decoder.register_forward_pre_hook(capture_decoder_input, with_kwargs=True) if mode != "warmup" else None
        try:
            token_ids, caption = self.measure(
                "caption_generation", generate_caption, mode, stages, self.model.decoder,
            )
        finally:
            if handle is not None:
                handle.remove()

        elapsed_ms = (perf_counter() - started) * 1000 if started is not None else None
        return {
            "imgid": int(row.imgid), "filename": row.filename, "caption": caption, "token_ids": token_ids,
            "candidate_count": len(records), "candidate_indices": [int(index) for index in indices],
            "selected_candidate_positions": selected_indices, "num_contexts": len(contexts),
            "num_unique_contexts": len(set(contexts)), "contexts": contexts,
            "decoder_input_shapes": decoder_inputs, "stages": stages, "end_to_end_ms": elapsed_ms,
            "neural_total_flops": sum(stage["total_flops"] for stage in stages.values()
                                      if stage.get("total_flops") is not None) if mode == "flops" else None,
            "full_pipeline_flops": None,
        }


def load_pipeline(device):
    vocab = Vocabulary.load(config.VOCAB_PATH)
    visual = CLIPVisualEncoder(torch_dtype=torch.float32).to(device).eval()
    retrieval = CLIPImageEmbeddingEncoder(device=device, precision="fp32").eval()
    cues = CachedCLIPCueEncoder(config.VISUAL_ENCODER_MODEL, device, config.CUE_TEXT_BATCH_SIZE, use_cache=False)
    scorer = BlipITMScorer(config.BLIP_ITM_MODEL_ID, device) if config.TEXT_RAG_CAPTION_SORT_BY == "itm" else None
    columns = ["caption", *config.FUSION_CUE_COLUMNS] if config.FUSION_CONTEXT_TYPE != "captions" else ["caption"]
    retriever = OnlineCaptionRetriever(
        config.I2T_KB_FAISS_INDEX_PATH, config.I2T_KB_METADATA_PATH,
        config.I2T_RETRIEVAL_TOP_K, config.TOP_K_CAPTIONS, config.TEXT_RAG_CAPTION_SORT_BY,
        itm_scorer=scorer, itm_image_batch_size=config.BLIP_ITM_IMAGE_BATCH_SIZE, metadata_columns=columns,
    )
    if retriever.index.d != retrieval.output_dim:
        raise ValueError("Retrieval encoder dimension differs from the caption index.")
    kwargs = dict(vocab_size=len(vocab), d_model=config.DMODEL, nheads=config.NHEADS, nlayers=config.NLAYERS,
                  dropout=config.DROPOUT, max_length=config.MAX_LENGTH, pad_idx=vocab.pad_idx(),
                  visual_feature_dim=visual.output_dim, cue_feature_dim=cues.output_dim, fusion_layers=config.CUE_FUSION_NLAYERS)
    model = SemanticCueFusionCaptioner(**kwargs)
    epoch, _, _, metadata = load_checkpoint(config.BEST_CHECKPOINT_PATH, model, return_metadata=True)
    expected = dict(pipeline="semantic_cue_fusion", model_kwargs=kwargs,
                    visual_encoder_model=config.VISUAL_ENCODER_MODEL, retrieval_model=config.RETRIEVAL_OPENCLIP_MODEL_ID,
                    fusion_context_type=config.FUSION_CONTEXT_TYPE,
                    fusion_cue_types=list(config.FUSION_CUE_TYPES) if config.FUSION_CONTEXT_TYPE != "captions" else None,
                    top_k=config.TOP_K_CAPTIONS, caption_sort_by=config.TEXT_RAG_CAPTION_SORT_BY, include_cls_token=False)
    saved = metadata.get("model_config", {})
    for key, value in expected.items():
        if key in saved and saved[key] != value:
            raise ValueError(f"Checkpoint configuration differs for {key}; use its training configuration.")
    saved_vocab = metadata.get("vocab_state")
    if saved_vocab is not None and (saved_vocab["itos"] != vocab.itos or saved_vocab["stoi"] != vocab.stoi):
        raise ValueError("Vocabulary token IDs differ from the checkpoint.")
    model = model.to(device).eval().requires_grad_(False)
    return PipelineProfiler(model, vocab, visual, retrieval, retriever, cues, device), epoch, saved


def summarize(flops_rows, latency_rows):
    if not flops_rows or [row["imgid"] for row in flops_rows] != [row["imgid"] for row in latency_rows]:
        raise ValueError("FLOPs and latency passes must cover the same nonempty image list in the same order.")
    stages = {}
    for name in flops_rows[0]["stages"]:
        flops = [row["stages"][name].get("total_flops") for row in flops_rows]
        milliseconds = [row["stages"][name]["latency_ms"] for row in latency_rows]
        stages[name] = {"flops": describe(flops) if all(value is not None for value in flops) else None,
                        "latency_ms": describe(milliseconds)}
    mismatches = [first["imgid"] for first, second in zip(flops_rows, latency_rows)
                  if first["token_ids"] != second["token_ids"] or first["decoder_input_shapes"] != second["decoder_input_shapes"]
                  or first["candidate_indices"] != second["candidate_indices"] or first["contexts"] != second["contexts"]]
    return {
        "stages": stages, "neural_total_flops": describe([row["neural_total_flops"] for row in flops_rows]),
        "full_pipeline_flops": None, "end_to_end_ms": describe([row["end_to_end_ms"] for row in latency_rows]),
        "workload_mismatch_imgids": mismatches,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-images", type=int, default=100, help="Images in each pass, with batch size 1 (default: 100).")
    parser.add_argument("--warmup-batches", type=int, default=10, help="Warm-up images before timing (default: 10).")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "flops_latency_profile.json", help="JSON report path.")
    args = parser.parse_args(argv)
    if args.num_images < 1 or args.warmup_batches < 0:
        raise ValueError("num-images must be positive and warmup-batches must be nonnegative.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Profiling requires one process; run with python rather than multi-GPU accelerate.")
    for path in (config.BEST_CHECKPOINT_PATH, config.INFERENCE_DF_PATH, config.VOCAB_PATH,
                 config.I2T_KB_FAISS_INDEX_PATH, config.I2T_KB_METADATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    dataframe = pd.read_parquet(config.INFERENCE_DF_PATH)
    if dataframe["imgid"].duplicated().any() or len(dataframe) < args.num_images:
        raise ValueError("Inference dataframe must have unique imgids and enough rows for num-images.")
    rows = list(dataframe.iloc[:args.num_images].itertuples(index=False))
    for row in rows:
        path = config.IMAGES_DIR / row.filepath / row.filename
        if not path.is_file():
            raise FileNotFoundError(path)
    setup_reproducibility(config.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    profiler, epoch, model_config = load_pipeline(device)
    versions = {}
    for package in ("transformers", "open_clip_torch", "faiss-cpu"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = {
        "status": "running", "pipeline": "semantic_cue_fusion", "run_mode": config.RUN_MODE,
        "seed": config.SEED, "checkpoint": str(config.BEST_CHECKPOINT_PATH), "checkpoint_epoch": epoch,
        "model_config": model_config, "inference_df": str(config.INFERENCE_DF_PATH),
        "images_dir": str(config.IMAGES_DIR), "vocab_path": str(config.VOCAB_PATH),
        "kb_index": str(config.I2T_KB_FAISS_INDEX_PATH), "kb_metadata": str(config.I2T_KB_METADATA_PATH),
        "component_parameters": profiler.get_parameter_counts(),
        "encoders": {"visual": config.VISUAL_ENCODER_MODEL, "cue_text": config.VISUAL_ENCODER_MODEL,
                     "retrieval": config.RETRIEVAL_OPENCLIP_MODEL_ID,
                     "blip_itm": config.BLIP_ITM_MODEL_ID if profiler.retriever.itm_scorer is not None else None},
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "cuda": torch.version.cuda, "device": str(device),
                    "num_gpus": 1 if device.type == "cuda" else 0, "num_processes": 1,
                    "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "matmul_precision": torch.get_float32_matmul_precision(),
                    "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "torch_cpu_threads": torch.get_num_threads(), "faiss_threads": faiss.omp_get_max_threads(), **versions},
        "workload": {"num_images": len(rows), "imgids": [int(row.imgid) for row in rows],
                     "batch_size": 1, "num_workers": 0, "warmup_batches": args.warmup_batches,
                     "cache": False, "precision": "fp32", "beam_size": config.BEAM_SIZE,
                     "max_length": config.MAX_LENGTH, "length_penalty": 1.0,
                     "candidate_top_k": profiler.retriever.candidate_top_k, "top_k": config.TOP_K_CAPTIONS,
                     "cue_text_batch_size": config.CUE_TEXT_BATCH_SIZE, "include_cls_token": False,
                     "sort": config.TEXT_RAG_CAPTION_SORT_BY, "context_type": config.FUSION_CONTEXT_TYPE,
                     "cue_columns": list(config.FUSION_CUE_COLUMNS) if config.FUSION_CONTEXT_TYPE != "captions" else None},
        "measurement_scope": {
            "parameters": "unique parameter elements per component, including frozen weights; excludes buffers; retrieval counts the OpenCLIP visual tower only; BLIP counts vision_model, text_encoder and itm_head only; skipped/non-neural stages are null",
            "flops": "ExtendedFlopCounterMode; per neural stage, including actual beam-search forwards; module values inclusive",
            "full_pipeline_flops": "Unavailable: FAISS and non-neural preprocessing/selection are not counted; not treated as zero",
            "latency": "serialized wall time; synchronize CUDA around neural stages; CPU-only stages use perf_counter without CUDA barriers; includes CPU work within each stage",
            "image_loading": "shared image decoding and RGB conversion, counted once; excludes encoder-specific preprocessing and device transfers",
            "image_encoder_latency": "each image encoder includes its own preprocessing, device transfer and model forward",
            "image_encoder_flops": "model forward only; encoder preprocessing and device transfers run outside the counter",
            "caption_generation": "complete beam search with all decoder forwards, token-ID transfer to CPU, vocabulary lookup and caption formatting in one stage",
            "end_to_end": "instrumented wall time from shared image loading through caption formatting; includes encoder preprocessing, transfers, stage synchronization and Python measurement overhead; excludes model/index loading and JSON writes",
            "faiss_retrieval": "query transfer to CPU/NumPy, normalize_L2, index.search and metadata lookup; excludes retrieval image encoding and BLIP ITM",
            "blip_itm": "image/text preparation and BLIP ITM scoring; skipped when sort=clip",
            "context_selection": "caption sorting/top-k selection, context extraction and cue deduplication; CPU processing outside neural FLOP counts",
            "warmup": "counter disabled; same first images cycled; filesystem/OS caches are not flushed",
            "unhandled_ops": "Unregistered float-tensor operators; may include zero-arithmetic views/copies/lookup; inspect before publication",
        },
    }
    print(f"Profiling {len(rows)} images; batch=1; device={device}; epoch={epoch}; cache=False", flush=True)
    report["flops_per_image"] = [profiler.run_image(row, "flops") for row in tqdm(rows, desc="Counting FLOPs")]
    report["status"] = "flops_complete"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for index in tqdm(range(args.warmup_batches), desc="Warming up latency"):
        profiler.run_image(rows[index % len(rows)], "warmup")
    report["latency_per_image"] = [profiler.run_image(row, "latency") for row in tqdm(rows, desc="Measuring latency")]
    report["summary"] = summarize(report["flops_per_image"], report["latency_per_image"])
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'Component':30} {'Params (M)':>14} {'GFLOPs/image':>14} {'ms/image':>14}")
    for name, values in report["summary"]["stages"].items():
        count = report["component_parameters"][name]
        params = f"{count/1e6:.4f}" if count is not None else "--"
        flops = f"{values['flops']['mean']/1e9:.4f}" if values["flops"] is not None else "--"
        print(f"{name:30} {params:>14} {flops:>14} {values['latency_ms']['mean']:14.3f}")
    print(f"Neural FLOPs/image: {report['summary']['neural_total_flops']['mean']/1e9:.4f} G")
    print(f"Instrumented end-to-end: {report['summary']['end_to_end_ms']['mean']:.3f} ms/image")
    print(f"Cross-pass workload mismatches: {len(report['summary']['workload_mismatch_imgids'])}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
