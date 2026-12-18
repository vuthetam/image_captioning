"""Train from scratch and save each epoch for offline validation-CIDEr selection."""
import sys
from time import perf_counter
from pathlib import Path

import pandas as pd
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic_cue_fusion_type.dataset import RAGFeatureCaptionDataset, collate_cue_batch
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.semantic_cue_fusion_type.engine_rag import train_one_epoch
from src.semantic_cue_fusion_type.models import SemanticCueFusionTypeCaptioner
from src.shared.checkpoint import save_epoch_checkpoint
from src.shared.config import (
    SEED,
    BATCH_SIZE, RUN_CHECKPOINT_DIR, RETRIEVAL_OPENCLIP_MODEL_ID, RAG_CONTEXTS_SUBDIR, DMODEL, DROPOUT, CUE_FUSION_NLAYERS,
    CUE_TEXT_BATCH_SIZE, FUSION_CONTEXT_TYPE, FUSION_CUE_COLUMNS, FUSION_CUE_TYPES, LEARNING_RATE, MAX_GRAD_NORM,
    MAX_LENGTH, MIN_LR_RATIO, NHEADS, NLAYERS, NUM_EPOCHS, NUM_WORKERS, RUN_MODE,
    TEXT_RAG_CAPTION_SORT_BY, TOP_K_CAPTIONS, TRAIN_DF_PATH, TRAIN_I2T_PATH,
    TRAIN_VISUAL_FEATURES_PATH,
    VISUAL_ENCODER_MODEL, VOCAB_PATH, WARMUP_RATIO, WARMUP_START_FACTOR, WEIGHT_DECAY,
)
from src.shared.scheduler import create_accelerated_warmup_cosine_scheduler
from src.shared.utils import (
    create_seeded_generator, log_reproducibility, seed_worker,
    setup_reproducibility, trainable_parameters,
)
from src.shared.training_log import TrainingLog
from src.shared.vocabulary import Vocabulary


def build_model_config(visual_feature_dim, cue_feature_dim, vocab):
    model_kwargs = dict(
        vocab_size=len(vocab), d_model=DMODEL, nheads=NHEADS, nlayers=NLAYERS,
        dropout=DROPOUT, max_length=MAX_LENGTH, pad_idx=vocab.pad_idx(),
        visual_feature_dim=visual_feature_dim,
        cue_feature_dim=cue_feature_dim, fusion_layers=CUE_FUSION_NLAYERS,
    )
    return {
        "pipeline": "semantic_cue_fusion_type", "seed": SEED, "model_kwargs": model_kwargs,
        "visual_encoder_model": VISUAL_ENCODER_MODEL,
        "retrieval_model": RETRIEVAL_OPENCLIP_MODEL_ID,
        "rag_contexts_subdir": RAG_CONTEXTS_SUBDIR,
        "fusion_context_type": FUSION_CONTEXT_TYPE,
        "cue_type_embedding": SemanticCueFusionTypeCaptioner.cue_type_config,
        "fusion_cue_types": list(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != "captions" else None,
        "top_k": TOP_K_CAPTIONS, "caption_sort_by": TEXT_RAG_CAPTION_SORT_BY,
        "include_cls_token": False,
    }


def main() -> None:
    setup_reproducibility(SEED)
    # A batch can bypass cue projection/fusion, so DDP must allow unused parameters.
    accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    log_reproducibility(accelerator, SEED)
    if any(RUN_CHECKPOINT_DIR.glob("epoch_*.pth")):
        raise FileExistsError(f"Epoch checkpoints already exist in {RUN_CHECKPOINT_DIR}. Use a new RUN_MODE.")
    vocab = Vocabulary.load(VOCAB_PATH)
    train_dataset = RAGFeatureCaptionDataset(
        pd.read_parquet(TRAIN_DF_PATH), vocab, TRAIN_VISUAL_FEATURES_PATH, TRAIN_I2T_PATH,
        MAX_LENGTH, TOP_K_CAPTIONS, TEXT_RAG_CAPTION_SORT_BY,
        fusion_context_type=FUSION_CONTEXT_TYPE, cue_columns=FUSION_CUE_COLUMNS,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=True, drop_last=True, collate_fn=collate_cue_batch,
        worker_init_fn=seed_worker, generator=create_seeded_generator(SEED),
    )
    # Each rank owns its frozen text tower and lazy CPU cache.
    with accelerator.main_process_first():
        cue_encoder = CachedCLIPCueEncoder(VISUAL_ENCODER_MODEL, accelerator.device, CUE_TEXT_BATCH_SIZE)
        
    model_config = build_model_config(train_dataset.feature_shape[-1], cue_encoder.output_dim, vocab)
    model = SemanticCueFusionTypeCaptioner(**model_config["model_kwargs"])
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    train_loader = accelerator.prepare(train_loader)
    lr_schedule = create_accelerated_warmup_cosine_scheduler(
        optimizer, total_updates=len(train_loader) * NUM_EPOCHS, num_processes=accelerator.num_processes,
        warmup_ratio=WARMUP_RATIO, warmup_start_factor=WARMUP_START_FACTOR, min_lr_ratio=MIN_LR_RATIO,
    )
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, lr_schedule)
    accelerator.print(
        f"Semantic Cue Fusion Type; run mode={RUN_MODE}; context={FUSION_CONTEXT_TYPE}; "
        f"cue types={','.join(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != 'captions' else 'n/a'}; "
        f"sort={TEXT_RAG_CAPTION_SORT_BY}; top-k={TOP_K_CAPTIONS}; "
        f"batch/GPU={BATCH_SIZE}; global batch={BATCH_SIZE * accelerator.num_processes}; "
        f"captioner params={sum(p.numel() for p in model.parameters()):,}; "
        f"trainable params={sum(p.numel() for p in trainable_parameters(model)):,}"
    )
    training_log = TrainingLog(
        PROJECT_ROOT / "training_log.json",
        metadata={
            "run_mode": RUN_MODE, "seed": SEED, "model_config": model_config,
            "training_config": {
                "num_epochs": NUM_EPOCHS, "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY, "max_grad_norm": MAX_GRAD_NORM,
                "batch_size_per_gpu": BATCH_SIZE, "global_batch_size": BATCH_SIZE * accelerator.num_processes,
                "num_workers": NUM_WORKERS, "train_rows": len(train_dataset), "steps_per_epoch": len(train_loader),
                "cue_text_batch_size": CUE_TEXT_BATCH_SIZE, "scheduler": lr_schedule.schedule_config,
                "train_df_path": str(TRAIN_DF_PATH), "visual_features_path": str(TRAIN_VISUAL_FEATURES_PATH),
                "rag_contexts_path": str(TRAIN_I2T_PATH), "vocab_path": str(VOCAB_PATH),
            },
            "runtime": {
                "python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "num_processes": accelerator.num_processes, "mixed_precision": accelerator.mixed_precision,
                "gpu_name": torch.cuda.get_device_name(accelerator.device) if accelerator.device.type == "cuda" else None,
                "num_gpus": accelerator.num_processes if accelerator.device.type == "cuda" else 0,
            },
            "captioner_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in trainable_parameters(model)),
        },
        enabled=accelerator.is_main_process,
    )
    for epoch in range(NUM_EPOCHS):
        epoch_started = perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, vocab.pad_idx(), accelerator, cue_encoder,
            MAX_GRAD_NORM, show_progress=True, scheduler=scheduler,
            include_cls_token=False,
        )
        accelerator.print(
            f"[Epoch {epoch + 1:02d}/{NUM_EPOCHS}] train loss={train_loss:.4f}; "
            f"LR={optimizer.param_groups[0]['lr']:.3e}"
        )
        if accelerator.is_main_process:
            checkpoint_path = RUN_CHECKPOINT_DIR / f"epoch_{epoch + 1:02d}.pth"
            save_epoch_checkpoint(
                checkpoint_path, model, epoch + 1, train_loss, model_config, vocab, SEED, accelerator,
            )
            accelerator.print(f"Saved {checkpoint_path}")
            training_log.record_epoch(
                epoch=epoch + 1, train_loss=train_loss, learning_rate=optimizer.param_groups[0]["lr"],
                duration_seconds=perf_counter() - epoch_started,
            )
        accelerator.wait_for_everyone()
    training_log.finish()
    accelerator.print("TRAINING COMPLETE Semantic Cue Fusion Type!")
    accelerator.wait_for_everyone()
    sys.stdout.flush()


if __name__ == "__main__":
    main()
