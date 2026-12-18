"""Generate test captions from patches fused with CLIP cues or retrieved captions."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic_cue_fusion_type.dataset import RAGFeatureDataset, collate_cue_batch
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.semantic_cue_fusion_type.inference_rag import generate_captions
from src.semantic_cue_fusion_type.models import SemanticCueFusionTypeCaptioner
from src.shared.checkpoint import load_checkpoint
from src.shared.inference_log import InferenceTimer, save_inference_log
from src.shared.config import (
    SEED,
    BATCH_SIZE, BEAM_SIZE, BEST_CHECKPOINT_PATH, DMODEL, DROPOUT, CUE_FUSION_NLAYERS,
    CUE_TEXT_BATCH_SIZE, FUSION_CONTEXT_TYPE, FUSION_CUE_COLUMNS, FUSION_CUE_TYPES,
    MAX_LENGTH, NHEADS, NLAYERS, NUM_WORKERS, PREDICTIONS_PATH,
    RUN_MODE, TEST_DF_PATH, TEST_I2T_PATH, TEST_VISUAL_FEATURES_PATH,
    TEXT_RAG_CAPTION_SORT_BY, TOP_K_CAPTIONS, VISUAL_ENCODER_MODEL, VOCAB_PATH,
)
from src.shared.utils import log_reproducibility, setup_reproducibility
from src.shared.vocabulary import Vocabulary


def main() -> None:
    setup_reproducibility(SEED)
    accelerator = Accelerator()
    log_reproducibility(accelerator, SEED)
    vocab = Vocabulary.load(VOCAB_PATH)
    test_df = pd.read_parquet(TEST_DF_PATH)
    dataset = RAGFeatureDataset(
        test_df, TEST_VISUAL_FEATURES_PATH, TEST_I2T_PATH,
        TOP_K_CAPTIONS, TEXT_RAG_CAPTION_SORT_BY,
        fusion_context_type=FUSION_CONTEXT_TYPE, cue_columns=FUSION_CUE_COLUMNS,
    )
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, collate_fn=collate_cue_batch,
    )
    if not BEST_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {BEST_CHECKPOINT_PATH}")
    with accelerator.main_process_first():
        cue_encoder = CachedCLIPCueEncoder(VISUAL_ENCODER_MODEL, accelerator.device, CUE_TEXT_BATCH_SIZE)
    model = SemanticCueFusionTypeCaptioner(
        vocab_size=len(vocab), d_model=DMODEL, nheads=NHEADS, nlayers=NLAYERS,
        dropout=DROPOUT, max_length=MAX_LENGTH, pad_idx=vocab.pad_idx(),
        visual_feature_dim=dataset.feature_shape[-1], cue_feature_dim=cue_encoder.output_dim,
        fusion_layers=CUE_FUSION_NLAYERS,
    )
    epoch, _, _, metadata = load_checkpoint(BEST_CHECKPOINT_PATH, model, return_metadata=True)
    saved_model_config = metadata.get("model_config", {})
    if saved_model_config.get("pipeline", "semantic_cue_fusion_type") != "semantic_cue_fusion_type":
        raise ValueError("Checkpoint pipeline differs from semantic_cue_fusion_type.")
    saved_type_config = saved_model_config.get("cue_type_embedding")
    if saved_type_config is not None and saved_type_config != SemanticCueFusionTypeCaptioner.cue_type_config:
        raise ValueError("Cue type embedding configuration differs from the checkpoint.")
    saved_context_type = saved_model_config.get("fusion_context_type")
    if saved_context_type is not None and saved_context_type != FUSION_CONTEXT_TYPE:
        raise ValueError("FUSION_CONTEXT_TYPE differs from the checkpoint's training configuration.")
    saved_cue_types = saved_model_config.get("fusion_cue_types")
    if FUSION_CONTEXT_TYPE != "captions" and saved_cue_types is not None and saved_cue_types != list(FUSION_CUE_TYPES):
        raise ValueError("FUSION_CUE_TYPES differs from the checkpoint's training configuration.")
    accelerator.print(
        f"Semantic Cue Fusion Type; run mode={RUN_MODE}; epoch={epoch}; CLIP Text={VISUAL_ENCODER_MODEL}; "
        f"context={FUSION_CONTEXT_TYPE}; "
        f"cue types={','.join(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != 'captions' else 'n/a'}; "
        f"sort={TEXT_RAG_CAPTION_SORT_BY}; top K captions={TOP_K_CAPTIONS}; "
        f"fusion layers={CUE_FUSION_NLAYERS}; cache=lazy CPU RAM per process"
    )
    model, loader = accelerator.prepare(model, loader)
    inference_timer = InferenceTimer(accelerator)
    inference_timer.start()
    captions = generate_captions(
        model, loader, vocab, BEAM_SIZE, MAX_LENGTH, accelerator, cue_encoder, show_progress=True,
        include_cls_token=False,
    )
    total_generation_seconds = inference_timer.stop()
    if accelerator.is_main_process:
        predictions = [
            {
                "imgid": int(imgid),
                "cocoid": int(cocoid),
                "caption": " ".join(captions[int(imgid)]),
            }
            for imgid, cocoid in test_df[["imgid", "cocoid"]].itertuples(index=False, name=None)
        ]
        PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        PREDICTIONS_PATH.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
        accelerator.print(f"Saved {len(predictions):,} captions to {PREDICTIONS_PATH}")
        save_inference_log(
            PROJECT_ROOT / "inference_log.json",
            metadata={
                "pipeline": "semantic_cue_fusion_type", "run_mode": RUN_MODE, "seed": SEED,
                "checkpoint_path": str(BEST_CHECKPOINT_PATH), "checkpoint_epoch": epoch,
                "test_df_path": str(TEST_DF_PATH), "visual_features_path": str(TEST_VISUAL_FEATURES_PATH),
                "rag_contexts_path": str(TEST_I2T_PATH), "vocab_path": str(VOCAB_PATH),
                "predictions_path": str(PREDICTIONS_PATH), "visual_encoder_model": VISUAL_ENCODER_MODEL,
                "generation_config": {
                    "batch_size_per_gpu": BATCH_SIZE, "num_workers": NUM_WORKERS,
                    "beam_size": BEAM_SIZE, "max_length": MAX_LENGTH, "length_penalty": 1.0,
                    "top_k": TOP_K_CAPTIONS, "caption_sort_by": TEXT_RAG_CAPTION_SORT_BY,
                    "fusion_context_type": FUSION_CONTEXT_TYPE,
                    "cue_type_embedding": SemanticCueFusionTypeCaptioner.cue_type_config,
                    "fusion_cue_types": list(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != "captions" else None,
                    "fusion_layers": CUE_FUSION_NLAYERS, "cue_text_batch_size": CUE_TEXT_BATCH_SIZE,
                },
                "runtime": {
                    "python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "num_processes": accelerator.num_processes, "mixed_precision": accelerator.mixed_precision,
                    "gpu_name": torch.cuda.get_device_name(accelerator.device) if accelerator.device.type == "cuda" else None,
                    "num_gpus": accelerator.num_processes if accelerator.device.type == "cuda" else 0,
                },
                "measurement_scope": "generation_with_precomputed_features_and_contexts",
                "cache_policy": "lazy_cpu_per_process_initially_empty", "warmup_batches": 0,
            },
            total_generation_seconds=total_generation_seconds, num_images=len(captions),
        )
        accelerator.print(f"Generation time={total_generation_seconds:.3f}s; log={PROJECT_ROOT / 'inference_log.json'}")
    accelerator.wait_for_everyone()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
