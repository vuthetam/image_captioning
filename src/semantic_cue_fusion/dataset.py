"""Choose deduplicated cues or whole retrieved captions for the same fusion model."""

from pathlib import Path

import pyarrow.parquet as pq
import torch

from src.shared.cues.dataset import CUE_COLUMNS, RAGFeatureDataset as CueFeatureDataset
from src.shared.dataset import H5FeatureStore, rag_caption_order
from src.shared.vocabulary import Vocabulary


def load_rag_caption_text_lookup(context_path: str | Path, top_k: int, caption_sort_by: str = "itm"):
    """Select whole captions in retrieval order, preserving wording and repeated slots."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if caption_sort_by not in {"clip", "itm"}:
        raise ValueError("caption_sort_by must be 'clip' or 'itm'.")
    columns = ["imgid", "captions"]
    if caption_sort_by == "itm":
        columns.append("itm_scores")
    missing = set(columns) - set(pq.read_schema(context_path).names)
    if missing:
        raise ValueError(f"Missing caption context columns {sorted(missing)}: {context_path}")

    caption_lookup = {}
    for row in pq.read_table(context_path, columns=columns).to_pylist():
        imgid = int(row["imgid"])
        if imgid in caption_lookup:
            raise ValueError(f"Duplicate caption context imgid={imgid}: {context_path}")
        captions = row["captions"]
        if not isinstance(captions, list):
            raise ValueError(f"Invalid captions for imgid={imgid}: {context_path}")
        order = rag_caption_order(len(captions), caption_sort_by, row.get("itm_scores"), f"for imgid={imgid}: {context_path}")
        selected_captions = [captions[index] for index in order[:top_k]]
        if any(not isinstance(caption, str) or not caption.strip() for caption in selected_captions):
            raise ValueError(f"Selected captions must be nonempty strings for imgid={imgid}: {context_path}")
        caption_lookup[imgid] = selected_captions

    return caption_lookup


class RAGFeatureDataset(CueFeatureDataset):
    def __init__(self, df, features_path: str | Path, rag_contexts_path: str | Path,
                 top_k: int, caption_sort_by: str = "itm", fusion_context_type: str = "cues",
                 cue_columns: tuple[str, ...] = CUE_COLUMNS):
        if fusion_context_type not in {"cues", "captions"}:
            raise ValueError("fusion_context_type must be 'cues' or 'captions'.")
        if fusion_context_type == "cues":
            super().__init__(df, features_path, rag_contexts_path, top_k, caption_sort_by, cue_columns=cue_columns)
            return

        self.dataframe = df.reset_index(drop=True)
        self.feature_store = H5FeatureStore(features_path)
        # The encoder/model use the same string-list interface in both modes.
        self.cue_lookup = load_rag_caption_text_lookup(rag_contexts_path, top_k, caption_sort_by)
        imgids = set(map(int, self.dataframe["imgid"]))
        missing = imgids - self.cue_lookup.keys()
        if missing:
            raise ValueError(f"Missing caption contexts for {len(missing)} images, e.g. imgid={min(missing)}")
        for imgid in imgids:
            if not self.cue_lookup[imgid]:
                raise ValueError(f"No captions selected for imgid={imgid}; each image must have at least one caption.")


class RAGFeatureCaptionDataset(RAGFeatureDataset):
    def __init__(self, df, vocab: Vocabulary, features_path: str | Path, rag_contexts_path: str | Path,
                 max_length: int, top_k: int, caption_sort_by: str = "itm", fusion_context_type: str = "cues",
                 cue_columns: tuple[str, ...] = CUE_COLUMNS):
        super().__init__(df, features_path, rag_contexts_path, top_k, caption_sort_by,
                         fusion_context_type=fusion_context_type, cue_columns=cue_columns)
        self.vocab = vocab
        self.max_length = max_length

    def __getitem__(self, index):
        visual_inputs, contexts, _ = super().__getitem__(index)
        row = self.dataframe.iloc[index]
        input_ids, attention_mask = self.vocab.encode_from_tokens(row["tokens"], self.max_length)
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

        return visual_inputs, input_ids, attention_mask, contexts
