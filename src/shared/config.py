"""Shared configuration for baseline and retrieval-augmented captioning runs."""

import os
from pathlib import Path

from dotenv import load_dotenv


def safe_mkdir(path: Path) -> None:
    """Create an output directory when writable, including on Kaggle."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

# ==========================================
# 1. PROJECT, ENVIRONMENT & EXPERIMENT
# ==========================================
ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT_DIR / ".env"

if ENV_PATH.exists():
    # Values in .env take precedence over the current process environment.
    load_dotenv(ENV_PATH, override=True)

RUN_MODE = os.getenv("RUN_MODE", "baseline")
SEED = int(os.getenv("SEED", "42"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
safe_mkdir(ARTIFACTS_DIR)

# ==========================================
# 2. PRETRAINED ENCODERS
# ==========================================
VISUAL_ENCODER_MODEL_ID = os.getenv("VISUAL_ENCODER_MODEL_ID", "openai/clip-vit-base-patch32")
RETRIEVAL_OPENCLIP_MODEL_ID = os.getenv("RETRIEVAL_OPENCLIP_MODEL_ID", "hf-hub:apple/DFN5B-CLIP-ViT-H-14")
BLIP_ITM_MODEL_ID = os.getenv("BLIP_ITM_MODEL_ID", "Salesforce/blip-itm-base-coco")

# Model-specific folder names for features and retrieval artifacts.
VISUAL_SAFE_NAME = VISUAL_ENCODER_MODEL_ID.replace("/", "-")
RETRIEVAL_SAFE_NAME = RETRIEVAL_OPENCLIP_MODEL_ID.removeprefix("hf-hub:").replace("/", "-")

# ==========================================
# 3. DATASET, SPLITS & VOCABULARY
# ==========================================
DATASET_COCO_PATH = Path(os.getenv(
    "DATASET_COCO_PATH", str(ROOT_DIR / "dataset" / "mscoco" / "dataset_coco.json"),
))
IMAGES_DIR = Path(os.getenv("IMAGES_DIR", str(ROOT_DIR / "dataset" / "mscoco" / "images")))
COCO_ANNOTATIONS_DIR = Path(os.getenv("COCO_ANNOTATIONS_DIR", str(DATASET_COCO_PATH.parent / "annotations")))

# Caption-level training/validation and image-level validation/test splits.
SPLITS_DIR = ARTIFACTS_DIR / "splits"
safe_mkdir(SPLITS_DIR)
TRAIN_DF_PATH = SPLITS_DIR / "train_df.parquet"
VAL_CAPTION_DF_PATH = SPLITS_DIR / "val_caption_df.parquet"
VAL_DF_PATH = SPLITS_DIR / "val_df.parquet"
TEST_DF_PATH = SPLITS_DIR / "test_df.parquet"

# Online inference can use another dataframe; images are under IMAGES_DIR.
INFERENCE_DF_PATH = Path(os.getenv("INFERENCE_DF_PATH", str(TEST_DF_PATH)))
VOCAB_PATH = Path(os.getenv("VOCAB_PATH", str(ARTIFACTS_DIR / "vocab.json")))
FREQ_THRESHOLD = int(os.getenv("FREQ_THRESHOLD", "5"))

# ==========================================
# 4. PRECOMPUTED IMAGE FEATURES & EMBEDDINGS
# ==========================================
# CLS and patch tokens for the captioner.
VISUAL_FEATURES_DIR = Path(os.getenv(
    "VISUAL_FEATURES_DIR", str(ARTIFACTS_DIR / VISUAL_SAFE_NAME / "visual_features"),
))
safe_mkdir(VISUAL_FEATURES_DIR)
TRAIN_VISUAL_FEATURES_PATH = VISUAL_FEATURES_DIR / "train_visual_features.h5"
VAL_VISUAL_FEATURES_PATH = VISUAL_FEATURES_DIR / "val_visual_features.h5"
TEST_VISUAL_FEATURES_PATH = VISUAL_FEATURES_DIR / "test_visual_features.h5"

# Global retrieval embeddings and extraction batch size per GPU.
RETRIEVAL_IMAGE_BATCH_SIZE = int(os.getenv("RETRIEVAL_IMAGE_BATCH_SIZE", "32"))
IMAGE_EMBEDDINGS_DIR = Path(os.getenv(
    "IMAGE_EMBEDDINGS_DIR", str(ARTIFACTS_DIR / RETRIEVAL_SAFE_NAME / "image_embeddings"),
))
safe_mkdir(IMAGE_EMBEDDINGS_DIR)
TRAIN_IMAGE_EMBEDDINGS_PATH = IMAGE_EMBEDDINGS_DIR / "train_image_embeddings.h5"
VAL_IMAGE_EMBEDDINGS_PATH = IMAGE_EMBEDDINGS_DIR / "val_image_embeddings.h5"
TEST_IMAGE_EMBEDDINGS_PATH = IMAGE_EMBEDDINGS_DIR / "test_image_embeddings.h5"

# ==========================================
# 5. KNOWLEDGE BASE & SAVED RETRIEVAL CONTEXTS
# ==========================================
# FACTUAL graph extraction and caption encoding batches for KB construction.
SCENE_GRAPH_MODEL = "lizhuang144/flan-t5-base-VG-factual-sg-id"
SCENE_GRAPH_BATCH_SIZE = int(os.getenv("SCENE_GRAPH_BATCH_SIZE", "64"))
KB_I2T_INDEX_BATCH_SIZE = int(os.getenv("KB_I2T_INDEX_BATCH_SIZE", "64"))
KB_DIR = ARTIFACTS_DIR / RETRIEVAL_SAFE_NAME / "kb"
safe_mkdir(KB_DIR)
I2T_KB_FAISS_INDEX_PATH = KB_DIR / "kb_i2t_index.faiss"
I2T_KB_METADATA_PATH = Path(os.getenv(
    "I2T_KB_METADATA_PATH", str(KB_DIR / "kb_i2t_metadata.parquet"),
))
I2T_KB_MANIFEST_PATH = KB_DIR / "kb_i2t_manifest.json"
I2I_KB_FAISS_INDEX_PATH = KB_DIR / "kb_i2i_index.faiss"
I2I_KB_METADATA_PATH = KB_DIR / "kb_i2i_metadata.parquet"

# Saved contexts share the selected retrieval model folder.
RAG_CONTEXTS_SUBDIR = os.getenv("RAG_CONTEXTS_SUBDIR", "rag_contexts")
RAG_CONTEXTS_DIR = ARTIFACTS_DIR / RETRIEVAL_SAFE_NAME / RAG_CONTEXTS_SUBDIR
safe_mkdir(RAG_CONTEXTS_DIR)
TRAIN_I2T_PATH = RAG_CONTEXTS_DIR / "train_i2t_contexts.parquet"
VAL_I2T_PATH = RAG_CONTEXTS_DIR / "val_i2t_contexts.parquet"
TEST_I2T_PATH = RAG_CONTEXTS_DIR / "test_i2t_contexts.parquet"
TRAIN_I2I_PATH = RAG_CONTEXTS_DIR / "train_i2i_contexts.parquet"
VAL_I2I_PATH = RAG_CONTEXTS_DIR / "val_i2i_contexts.parquet"
TEST_I2I_PATH = RAG_CONTEXTS_DIR / "test_i2i_contexts.parquet"

# ==========================================
# 6. CHECKPOINTS & EVALUATION OUTPUTS
# ==========================================
# Checkpoint directories are isolated by seed and run mode.
CHECKPOINTS_DIR = Path(os.getenv("CHECKPOINTS_DIR", str(ARTIFACTS_DIR / "checkpoints")))
RUN_CHECKPOINT_DIR = CHECKPOINTS_DIR / f"seed_{SEED}" / RUN_MODE
safe_mkdir(RUN_CHECKPOINT_DIR)
LAST_CHECKPOINT_PATH = RUN_CHECKPOINT_DIR / "last_checkpoint.pth"
BEST_CHECKPOINT_PATH = Path(os.getenv("BEST_CHECKPOINT_PATH", str(RUN_CHECKPOINT_DIR / "best_checkpoint.pth")))

# Predictions, metrics and CHAIR details for the current experiment.
RESULT_DIR = Path(os.getenv("RESULT_DIR", str(ARTIFACTS_DIR / "results" / f"seed_{SEED}" / RUN_MODE)))
safe_mkdir(RESULT_DIR)
PREDICTIONS_PATH = RESULT_DIR / "predictions.json"
METRICS_PATH = RESULT_DIR / "metrics.json"
CHAIR_DETAILS_PATH = RESULT_DIR / "chair_details.json"

# Baseline comparison input and shared CHAIR evaluator cache.
BASELINE_PREDICTIONS_PATH = Path(os.getenv(
    "BASELINE_PREDICTIONS_PATH",
    str(ARTIFACTS_DIR / "results" / f"seed_{SEED}" / f"baseline_{SEED}" / "predictions.json"),
))
CHAIR_CACHE_PATH = ARTIFACTS_DIR / "chair" / "opera_cli.pkl"

# ==========================================
# 7. CAPTIONER ARCHITECTURE & GENERATION
# ==========================================
DMODEL = int(os.getenv("DMODEL", "512"))
NHEADS = int(os.getenv("NHEADS", "8"))
NLAYERS = int(os.getenv("NLAYERS", "4"))
DROPOUT = float(os.getenv("DROPOUT", "0.1"))

# Caption length and beam search are independent of context token budgets.
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "40"))
BEAM_SIZE = int(os.getenv("BEAM_SIZE", "5"))

# ==========================================
# 8. RETRIEVAL, CUE FUSION & CONTEXT MEMORY
# ==========================================
# Retrieve candidates, optionally rerank with BLIP ITM, then select context.
RETRIEVAL_TOP_N = int(os.getenv("RETRIEVAL_TOP_N", "10"))
BLIP_ITM_IMAGE_BATCH_SIZE = int(os.getenv("BLIP_ITM_IMAGE_BATCH_SIZE", "2"))
TOP_K_RAG_IMAGES = int(os.getenv("TOP_K_RAG_IMAGES", "4"))
CONTEXT_TOP_K = int(os.getenv("CONTEXT_TOP_K", "6"))
TEXT_RAG_CAPTION_SORT_BY = os.getenv("TEXT_RAG_CAPTION_SORT_BY", "itm").strip().lower()

if TEXT_RAG_CAPTION_SORT_BY not in {"itm", "clip"}:
    raise ValueError("TEXT_RAG_CAPTION_SORT_BY must be 'itm' or 'clip'.")

# Context sources: cues, captions, or both, stored in canonical order.
_fusion_context_types = tuple(value.strip().lower() for value in os.getenv(
    "FUSION_CONTEXT_TYPE", "cues",
).split(","))

if (len(set(_fusion_context_types)) != len(_fusion_context_types)
        or any(value not in {"cues", "captions"} for value in _fusion_context_types)):
    raise ValueError("FUSION_CONTEXT_TYPE must contain unique names from cues,captions.")

FUSION_CONTEXT_TYPE = ",".join(value for value in ("cues", "captions") if value in _fusion_context_types)

# Cue-type ablations retain canonical order regardless of env input order.
_fusion_cue_column_by_type = {"objects": "object_texts", "attributes": "attribute_texts", "triplets": "triplet_texts"}
FUSION_CUE_TYPES = tuple(value.strip().lower() for value in os.getenv(
    "FUSION_CUE_TYPES", "objects,attributes,triplets",
).split(","))

if (not FUSION_CUE_TYPES or len(set(FUSION_CUE_TYPES)) != len(FUSION_CUE_TYPES)
        or any(value not in _fusion_cue_column_by_type for value in FUSION_CUE_TYPES)):
    raise ValueError("FUSION_CUE_TYPES must contain unique names from objects,attributes,triplets.")

FUSION_CUE_TYPES = tuple(cue_type for cue_type in _fusion_cue_column_by_type if cue_type in FUSION_CUE_TYPES)
FUSION_CUE_COLUMNS = tuple(_fusion_cue_column_by_type[cue_type] for cue_type in FUSION_CUE_TYPES)

# Context encoder and token budget for retrieved captions, including separators.
CTX_NLAYERS = int(os.getenv("CTX_NLAYERS", "2"))
CTX_TOKENS_PER_CAPTION = int(os.getenv("CTX_TOKENS_PER_CAPTION", "22"))
MAX_CTX_LENGTH = int(os.getenv(
    "MAX_CTX_LENGTH", str(CONTEXT_TOP_K * CTX_TOKENS_PER_CAPTION + CONTEXT_TOP_K),
))

# Supplementary cue tokens include EOS separators and preserve complete cues.
CUE_CTX_TOKENS_PER_CAPTION = int(os.getenv("CUE_CTX_TOKENS_PER_CAPTION", "20"))
MAX_CUE_CTX_LENGTH = CONTEXT_TOP_K * CUE_CTX_TOKENS_PER_CAPTION

# Cue prefix budget includes separators and the final SOS.
CUE_PREFIX_TOKENS_PER_CAPTION = int(os.getenv("CUE_PREFIX_TOKENS_PER_CAPTION", "30"))

if CUE_PREFIX_TOKENS_PER_CAPTION < 1:
    raise ValueError("CUE_PREFIX_TOKENS_PER_CAPTION must be positive.")

MAX_CUE_PREFIX_LENGTH = CONTEXT_TOP_K * CUE_PREFIX_TOKENS_PER_CAPTION + 1

# Fusion depth and maximum number of uncached phrases encoded per batch.
CUE_FUSION_NLAYERS = int(os.getenv("CUE_FUSION_NLAYERS", "1"))
CUE_TEXT_BATCH_SIZE = int(os.getenv("CUE_TEXT_BATCH_SIZE", "128"))

# ==========================================
# 9. TRAINING, DATA LOADING & LR SCHEDULE
# ==========================================
# BATCH_SIZE is per GPU; global batch size also depends on process count.
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "4"))
NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", "10"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "1e-4"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))
MAX_GRAD_NORM = float(os.getenv("MAX_GRAD_NORM", "1.0"))

# Linear warmup followed by cosine decay; LEARNING_RATE is the peak LR.
WARMUP_RATIO = float(os.getenv("WARMUP_RATIO", "0.05"))
WARMUP_START_FACTOR = float(os.getenv("WARMUP_START_FACTOR", "0.01"))
MIN_LR_RATIO = float(os.getenv("MIN_LR_RATIO", "0.05"))
