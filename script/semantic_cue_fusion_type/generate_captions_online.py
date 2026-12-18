"""Generate captions directly from raw images using an existing COCO caption KB."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys

import pandas as pd
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic_cue_fusion_type.inference_online import (
    OnlineImageTransform, generate_captions_online,
)
from src.semantic_cue_fusion_type.models import SemanticCueFusionTypeCaptioner
from src.shared.blip_itm import BlipITMScorer
from src.shared.checkpoint import load_checkpoint
from src.shared.config import (
    BATCH_SIZE, BEAM_SIZE, BEST_CHECKPOINT_PATH, BLIP_ITM_IMAGE_BATCH_SIZE, BLIP_ITM_MODEL_ID,
    CUE_FUSION_NLAYERS, CUE_TEXT_BATCH_SIZE, DMODEL, DROPOUT,
    FUSION_CONTEXT_TYPE, FUSION_CUE_COLUMNS, FUSION_CUE_TYPES,
    I2T_KB_FAISS_INDEX_PATH, I2T_KB_METADATA_PATH, I2T_RETRIEVAL_TOP_K,
    IMAGES_DIR, INFERENCE_DF_PATH, MAX_LENGTH,
    NHEADS, NLAYERS, NUM_WORKERS, PREDICTIONS_PATH, RETRIEVAL_OPENCLIP_MODEL_ID,
    RUN_MODE, SEED, TEXT_RAG_CAPTION_SORT_BY, TOP_K_CAPTIONS, VISUAL_ENCODER_MODEL, VOCAB_PATH,
)
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.shared.dataset import RawImageDataset
from src.shared.encoder import CLIPImageEmbeddingEncoder, CLIPVisualEncoder, create_clip_transform
from src.shared.inference_log import InferenceTimer, save_inference_log
from src.shared.retrieval import OnlineCaptionRetriever
from src.shared.utils import log_reproducibility, setup_reproducibility
from src.shared.vocabulary import Vocabulary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-path", type=Path, default=PROJECT_ROOT / "inference_log.json")
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=False,
                        help="Reuse cue embeddings between batches (default: disabled).")
    args = parser.parse_args(argv)

    setup_reproducibility(SEED)
    accelerator = Accelerator(kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=24))])
    log_reproducibility(accelerator, SEED)
    for path in (INFERENCE_DF_PATH, BEST_CHECKPOINT_PATH, I2T_KB_METADATA_PATH, I2T_KB_FAISS_INDEX_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    test_df = pd.read_parquet(INFERENCE_DF_PATH)
    if test_df.empty or test_df["imgid"].duplicated().any():
        raise ValueError("Test dataframe must contain exactly one row per image and must not be empty.")
    image_paths = {
        int(row.imgid): IMAGES_DIR / row.filepath / row.filename
        for row in test_df.itertuples(index=False)
    }
    for path in image_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    vocab = Vocabulary.load(VOCAB_PATH)

    with accelerator.main_process_first():
        visual_encoder = CLIPVisualEncoder(torch_dtype=torch.float32).to(accelerator.device).eval()
        retrieval_encoder = CLIPImageEmbeddingEncoder(device=accelerator.device, precision="fp32").eval()
        cue_encoder = CachedCLIPCueEncoder(
            VISUAL_ENCODER_MODEL, accelerator.device, CUE_TEXT_BATCH_SIZE, use_cache=args.use_cache,
        )
        itm_scorer = BlipITMScorer(BLIP_ITM_MODEL_ID, accelerator.device) if TEXT_RAG_CAPTION_SORT_BY == "itm" else None
    metadata_columns = ["caption", *FUSION_CUE_COLUMNS] if FUSION_CONTEXT_TYPE != "captions" else ["caption"]
    retriever = OnlineCaptionRetriever(
        I2T_KB_FAISS_INDEX_PATH, I2T_KB_METADATA_PATH, I2T_RETRIEVAL_TOP_K, TOP_K_CAPTIONS,
        TEXT_RAG_CAPTION_SORT_BY, itm_scorer=itm_scorer,
        itm_image_batch_size=BLIP_ITM_IMAGE_BATCH_SIZE, metadata_columns=metadata_columns,
    )
    if retriever.index.d != retrieval_encoder.output_dim:
        raise ValueError("Retrieval encoder dimension differs from the caption index.")

    model_kwargs = dict(
        vocab_size=len(vocab), d_model=DMODEL, nheads=NHEADS, nlayers=NLAYERS,
        dropout=DROPOUT, max_length=MAX_LENGTH, pad_idx=vocab.pad_idx(),
        visual_feature_dim=visual_encoder.output_dim, cue_feature_dim=cue_encoder.output_dim,
        fusion_layers=CUE_FUSION_NLAYERS,
    )
    model = SemanticCueFusionTypeCaptioner(**model_kwargs)
    epoch, _, _, metadata = load_checkpoint(BEST_CHECKPOINT_PATH, model, return_metadata=True)
    expected_config = dict(
        pipeline="semantic_cue_fusion_type", model_kwargs=model_kwargs,
        visual_encoder_model=VISUAL_ENCODER_MODEL, retrieval_model=RETRIEVAL_OPENCLIP_MODEL_ID,
        fusion_context_type=FUSION_CONTEXT_TYPE,
        cue_type_embedding=SemanticCueFusionTypeCaptioner.cue_type_config,
        fusion_cue_types=list(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != "captions" else None,
        top_k=TOP_K_CAPTIONS, caption_sort_by=TEXT_RAG_CAPTION_SORT_BY, include_cls_token=False,
    )
    saved_config = metadata.get("model_config", {})
    accelerator.print("Checkpoint model_config:")
    accelerator.print(json.dumps(saved_config, ensure_ascii=False, indent=2))
    for key, value in expected_config.items():
        if key in saved_config and saved_config[key] != value:
            raise ValueError(f"Checkpoint configuration differs for {key}; use its training configuration.")
    saved_vocab = metadata.get("vocab_state")
    if saved_vocab is not None and (saved_vocab["itos"] != vocab.itos or saved_vocab["stoi"] != vocab.stoi):
        raise ValueError("Vocabulary token IDs differ from the checkpoint.")
    model = model.to(accelerator.device).eval().requires_grad_(False)

    transform = OnlineImageTransform(create_clip_transform(), retrieval_encoder.preprocess)
    # Reference captions are not read by the online generation path.
    dataset = RawImageDataset(test_df[["imgid", "filepath", "filename"]], IMAGES_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                        pin_memory=accelerator.device.type == "cuda")
    loader = accelerator.prepare(loader)
    accelerator.print(
        f"Semantic Cue Fusion Type online; seed={SEED}; epoch={epoch}; images={len(test_df)}; "
        f"context={FUSION_CONTEXT_TYPE}; sort={TEXT_RAG_CAPTION_SORT_BY}; "
        f"cue columns={','.join(FUSION_CUE_COLUMNS) if FUSION_CONTEXT_TYPE != 'captions' else 'n/a'}; "
        f"candidates={I2T_RETRIEVAL_TOP_K}; top K={TOP_K_CAPTIONS}; use_cache={args.use_cache}"
    )
    timer = InferenceTimer(accelerator)
    timer.start()
    captions = generate_captions_online(
        model, loader, vocab, visual_encoder, retrieval_encoder, retriever, cue_encoder,
        image_paths, accelerator, beam_size=BEAM_SIZE, max_length=MAX_LENGTH,
        fusion_context_type=FUSION_CONTEXT_TYPE, cue_columns=FUSION_CUE_COLUMNS,
    )
    total_seconds = timer.stop()

    if accelerator.is_main_process:
        if set(captions) != set(image_paths):
            raise ValueError("Generated captions do not cover exactly the requested test images.")
        predictions = []
        for row in test_df.itertuples(index=False):
            prediction = {"imgid": int(row.imgid), "caption": " ".join(captions[int(row.imgid)])}
            if hasattr(row, "cocoid"):
                prediction["cocoid"] = int(row.cocoid)
            predictions.append(prediction)
        PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        PREDICTIONS_PATH.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
        save_inference_log(
            args.log_path,
            metadata={
                "pipeline": "semantic_cue_fusion_type_online", "run_mode": RUN_MODE, "seed": SEED,
                "checkpoint_path": str(BEST_CHECKPOINT_PATH), "checkpoint_epoch": epoch,
                "test_df_path": str(INFERENCE_DF_PATH), "images_dir": str(IMAGES_DIR), "vocab_path": str(VOCAB_PATH),
                "predictions_path": str(PREDICTIONS_PATH), "visual_encoder_model": VISUAL_ENCODER_MODEL,
                "retrieval_model": RETRIEVAL_OPENCLIP_MODEL_ID, "kb_index_path": str(I2T_KB_FAISS_INDEX_PATH),
                "kb_metadata_path": str(I2T_KB_METADATA_PATH),
                "blip_itm_model_id": BLIP_ITM_MODEL_ID if itm_scorer is not None else None,
                "blip_itm_revision": itm_scorer.revision if itm_scorer is not None else None,
                "generation_config": {
                    "batch_size_per_gpu": BATCH_SIZE, "num_workers": NUM_WORKERS,
                    "beam_size": BEAM_SIZE, "max_length": MAX_LENGTH, "length_penalty": 1.0,
                    "candidate_top_k": I2T_RETRIEVAL_TOP_K, "top_k": TOP_K_CAPTIONS,
                    "caption_sort_by": TEXT_RAG_CAPTION_SORT_BY, "fusion_context_type": FUSION_CONTEXT_TYPE,
                    "cue_type_embedding": SemanticCueFusionTypeCaptioner.cue_type_config,
                    "fusion_cue_types": list(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != "captions" else None,
                    "fusion_cue_columns": list(FUSION_CUE_COLUMNS) if FUSION_CONTEXT_TYPE != "captions" else None,
                    "fusion_layers": CUE_FUSION_NLAYERS, "cue_text_batch_size": CUE_TEXT_BATCH_SIZE,
                    "itm_image_batch_size": BLIP_ITM_IMAGE_BATCH_SIZE, "include_cls_token": False,
                    "use_cache": args.use_cache, "image_encoding_precision": "fp32",
                },
                "runtime": {
                    "python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "num_processes": accelerator.num_processes, "mixed_precision": accelerator.mixed_precision,
                    "gpu_name": torch.cuda.get_device_name(accelerator.device) if accelerator.device.type == "cuda" else None,
                    "num_gpus": accelerator.num_processes if accelerator.device.type == "cuda" else 0,
                },
                "measurement_scope": "raw_image_loading_encoding_retrieval_itm_cue_encoding_fusion_beam_search_and_gather",
                "cache_policy": "lazy_cpu_per_process_initially_empty" if args.use_cache else "disabled_reencode_each_batch",
                "warmup_batches": 0,
            },
            total_generation_seconds=total_seconds, num_images=len(captions),
        )
        accelerator.print(f"Saved {len(predictions)} captions to {PREDICTIONS_PATH}")
        accelerator.print(f"Online generation={total_seconds:.3f}s; log={args.log_path}")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
