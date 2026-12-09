"""Select the Baseline epoch with the highest grouped-validation CIDEr."""

import sys
from pathlib import Path

import pandas as pd
from accelerate import Accelerator
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.baseline.train_save_epochs import build_model_config
from src.baseline.dataset import FeatureDataset
from src.baseline.inference import generate_captions
from src.baseline.models.baseline import BaselineCaptioner
from src.shared.checkpoint_selection import ValidationCider, load_epoch_weights, select_best_checkpoint
from src.shared.config import (
    BATCH_SIZE, BEAM_SIZE, BEST_CHECKPOINT_PATH, MAX_LENGTH, NUM_WORKERS, RUN_CHECKPOINT_DIR,
    SEED, VAL_GROUPED_DF_PATH, VAL_VISUAL_FEATURES_PATH, VOCAB_PATH,
)
from src.shared.utils import log_reproducibility, setup_reproducibility
from src.shared.vocabulary import Vocabulary


def main() -> None:
    setup_reproducibility(SEED)
    accelerator = Accelerator()
    log_reproducibility(accelerator, SEED)
    checkpoint_paths = list(RUN_CHECKPOINT_DIR.glob("epoch_*.pth"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No epoch checkpoints in {RUN_CHECKPOINT_DIR}.")
    vocab = Vocabulary.load(VOCAB_PATH)
    val_df = pd.read_parquet(VAL_GROUPED_DF_PATH)
    dataset = FeatureDataset(val_df, VAL_VISUAL_FEATURES_PATH)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True,
    )
    model_config = build_model_config(dataset.feature_shape[-1], vocab)
    model = BaselineCaptioner(**model_config["model_kwargs"])
    model, loader = accelerator.prepare(model, loader)
    scorer = ValidationCider(val_df) if accelerator.is_main_process else None

    def evaluate_checkpoint(checkpoint_path):
        epoch = load_epoch_weights(checkpoint_path, accelerator.unwrap_model(model), vocab, model_config)
        accelerator.print(f"Generating validation captions for epoch {epoch:02d}")
        captions = generate_captions(
            model, loader, vocab, BEAM_SIZE, MAX_LENGTH, accelerator,
            length_penalty=1.0, show_progress=True, include_cls_token=False,
        )
        score = scorer.compute(captions) if accelerator.is_main_process else 0.0
        return epoch, score

    settings = {
        "selection_metric": "CIDEr", "split": "val_grouped", "seed": SEED,
        "validation_path": str(VAL_GROUPED_DF_PATH), "num_images": len(val_df),
        "beam_size": BEAM_SIZE, "max_length": MAX_LENGTH, "length_penalty": 1.0,
    }
    scores_path = RUN_CHECKPOINT_DIR / "checkpoint_scores.json"
    select_best_checkpoint(
        checkpoint_paths, evaluate_checkpoint, BEST_CHECKPOINT_PATH, scores_path, settings, accelerator,
    )
    accelerator.print(f"Saved {BEST_CHECKPOINT_PATH} and {scores_path}")
    accelerator.wait_for_everyone()
    sys.stdout.flush()


if __name__ == "__main__":
    main()
