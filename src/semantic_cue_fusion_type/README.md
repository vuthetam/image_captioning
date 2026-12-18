# Semantic Cue Fusion Type

This pipeline adds three learnable cue-type vectors to Semantic Cue Fusion.

```text
CLIP Text vector → Linear → LayerNorm → + cue type vector → fusion K/V
Image patches   → visual projector                     → fusion Q
```

- IDs are fixed: `object_texts=0`, `attribute_texts=1`, `triplet_texts=2`.
- Sort and top-k selection happen before cue collection. Whitespace normalization,
  case sensitivity, cue deduplication and first-encounter ordering match the base pipeline.
- The first retained occurrence determines a cue's only type. Later duplicates do not
  overwrite its type, including duplicates from a different column/caption.
- Raw captions and padded slots use type ID `-1` and receive no type vector. There
  is no fourth learnable embedding. Caption slots remain distinct from cue slots.
- Type vectors are initialized to zero and trained using the normal caption loss.
  They add `3 * d_model` parameters. Type assignment/initialization are recorded in
  epoch checkpoint metadata and inference logs.
- The frozen CLIP encoder/cache, fusion blocks, decoder, beam search, loss
  normalization and LR schedule are unchanged. Type vectors are added after the
  trainable cue projector, so they are never stored in the CLIP cache.

Use the existing config variables and a separate run name, for example:

```dotenv
RUN_MODE=semantic_cue_fusion_type_42
SEED=42
FUSION_CONTEXT_TYPE=cues
FUSION_CUE_TYPES=objects,attributes,triplets
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
```

Run the copied scripts in `script/semantic_cue_fusion_type/`:

```bash
accelerate launch script/semantic_cue_fusion_type/train_save_epochs.py
accelerate launch script/semantic_cue_fusion_type/select_checkpoint.py
accelerate launch script/semantic_cue_fusion_type/generate_captions.py
```

`train.py` retains validation-loss checkpoint selection. For raw-image inference,
use `generate_captions_online.py` with `INFERENCE_DF_PATH`, `IMAGES_PATH`, and the
same model/context configuration as training. `--use-cache` is optional as before.

Validation: `python -m unittest tests.test_semantic_cue_fusion_type -v`.
Script tests use tiny models and one batch per case with `num_workers=0`; online
retrieval image features and ITM scores use test doubles. No full dataset or
pretrained model download is required.
