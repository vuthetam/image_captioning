"""Generate baseline test captions from pre-extracted CLIP visual-token HDF5 files."""

import json
import sys
import os
from pathlib import Path

import pandas as pd
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.shared.checkpoint import load_checkpoint
from src.shared.inference_log import InferenceTimer, save_inference_log
from src.shared.config import (
    SEED,
    BATCH_SIZE,
    BEAM_SIZE,
    BEST_CHECKPOINT_PATH,
    DMODEL,
    DROPOUT,
    MAX_LENGTH,
    NHEADS,
    NLAYERS,
    NUM_WORKERS,
    PREDICTIONS_PATH,
    RUN_MODE,
    TEST_DF_PATH,
    TEST_VISUAL_FEATURES_PATH,
    VISUAL_ENCODER_MODEL,
    VOCAB_PATH,
)
from src.baseline.dataset import FeatureDataset
from src.baseline.inference import generate_captions
from src.baseline.models.baseline import BaselineCaptioner
from src.shared.utils import log_reproducibility, setup_reproducibility
from src.shared.vocabulary import Vocabulary


def main() -> None:
    setup_reproducibility(SEED)
    accelerator = Accelerator()
    log_reproducibility(accelerator, SEED)
    test_df = pd.read_parquet(TEST_DF_PATH)
    vocab = Vocabulary.load(VOCAB_PATH)
    test_dataset = FeatureDataset(test_df, TEST_VISUAL_FEATURES_PATH)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = BaselineCaptioner(
        vocab_size=len(vocab),
        d_model=DMODEL,
        nheads=NHEADS,
        nlayers=NLAYERS,
        dropout=DROPOUT,
        max_length=MAX_LENGTH,
        pad_idx=vocab.pad_idx(),
        visual_feature_dim=test_dataset.feature_shape[-1],
    )
    if not BEST_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {BEST_CHECKPOINT_PATH}")
    epoch, _, _ = load_checkpoint(BEST_CHECKPOINT_PATH, model)
    accelerator.print(f"Baseline; run mode={RUN_MODE}; epoch={epoch}; beam size={BEAM_SIZE}")

    model, test_loader = accelerator.prepare(model, test_loader)
    inference_timer = InferenceTimer(accelerator)
    inference_timer.start()
    caption_dict = generate_captions(
        model, test_loader, vocab, BEAM_SIZE, MAX_LENGTH, accelerator, show_progress=True, include_cls_token=False
    )
    total_generation_seconds = inference_timer.stop()

    if accelerator.is_main_process:
        predictions = [
            {
                "imgid": int(imgid),
                "cocoid": int(cocoid),
                "caption": " ".join(caption_dict[int(imgid)]),
            }
            for imgid, cocoid in test_df[["imgid", "cocoid"]].itertuples(index=False, name=None)
        ]
        PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with PREDICTIONS_PATH.open("w", encoding="utf-8") as output_file:
            json.dump(predictions, output_file, ensure_ascii=False, indent=2)
        accelerator.print(f"Saved {len(predictions):,} captions to {PREDICTIONS_PATH}")
        save_inference_log(
            PROJECT_ROOT / "inference_log.json",
            metadata={
                "pipeline": "baseline", "run_mode": RUN_MODE, "seed": SEED,
                "checkpoint_path": str(BEST_CHECKPOINT_PATH), "checkpoint_epoch": epoch,
                "test_df_path": str(TEST_DF_PATH), "visual_features_path": str(TEST_VISUAL_FEATURES_PATH),
                "vocab_path": str(VOCAB_PATH), "predictions_path": str(PREDICTIONS_PATH),
                "visual_encoder_model": VISUAL_ENCODER_MODEL,
                "generation_config": {
                    "batch_size_per_gpu": BATCH_SIZE, "num_workers": NUM_WORKERS,
                    "beam_size": BEAM_SIZE, "max_length": MAX_LENGTH, "length_penalty": 1.0,
                    "include_cls_token": False,
                },
                "runtime": {
                    "python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "num_processes": accelerator.num_processes, "mixed_precision": accelerator.mixed_precision,
                    "gpu_name": torch.cuda.get_device_name(accelerator.device) if accelerator.device.type == "cuda" else None,
                    "num_gpus": accelerator.num_processes if accelerator.device.type == "cuda" else 0,
                },
                "measurement_scope": "generation_with_precomputed_visual_features", "warmup_batches": 0,
            },
            total_generation_seconds=total_generation_seconds, num_images=len(caption_dict),
        )
        accelerator.print(f"Generation time={total_generation_seconds:.3f}s; log={PROJECT_ROOT / 'inference_log.json'}")
        
    # Ép Kaggle/Jupyter kết thúc tiến trình
    accelerator.wait_for_everyone()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

