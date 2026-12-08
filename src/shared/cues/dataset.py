from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, default_collate

from src.shared.dataset import H5FeatureStore, rag_caption_order
from src.shared.vocabulary import Vocabulary


CUE_COLUMNS = ("object_texts", "attribute_texts", "triplet_texts")


def normalize_cue(text: str) -> str:
    """Normalize whitespace without changing case or the cue's wording."""
    if not isinstance(text, str):
        raise ValueError("Cues must be strings.")
    return " ".join(text.split())


def load_rag_cue_lookup(context_path: str | Path, top_k: int, caption_sort_by: str = "itm",
                        return_indices: bool = False, cue_columns: tuple[str, ...] = CUE_COLUMNS):
    """Gather deduplicated cues, optionally returning their indices by source column."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if caption_sort_by not in {"clip", "itm"}:
        raise ValueError("caption_sort_by must be 'clip' or 'itm'.")
    cue_columns = tuple(cue_columns)
    if not cue_columns or len(set(cue_columns)) != len(cue_columns) or any(column not in CUE_COLUMNS for column in cue_columns):
        raise ValueError(f"cue_columns must be a nonempty, unique subset of {CUE_COLUMNS}.")
    columns = ["imgid", "captions", *cue_columns]
    if caption_sort_by == "itm":
        columns.append("itm_scores")
    missing = set(columns) - set(pq.read_schema(context_path).names)
    if missing:
        raise ValueError(f"Missing cue context columns {sorted(missing)}: {context_path}")

    cue_lookup = {}
    cue_index_lookup = {}
    for row in pq.read_table(context_path, columns=columns).to_pylist():
        imgid = int(row["imgid"])
        if imgid in cue_lookup:
            raise ValueError(f"Duplicate cue context imgid={imgid}: {context_path}")
        captions = row["captions"]
        if not isinstance(captions, list):
            raise ValueError(f"Invalid captions for imgid={imgid}: {context_path}")
        for column in cue_columns:
            groups = row[column]
            if not isinstance(groups, list) or len(groups) != len(captions):
                raise ValueError(f"{column} must align with captions for imgid={imgid}: {context_path}")
            if any(not isinstance(group, list) for group in groups):
                raise ValueError(f"{column} must contain cue lists for imgid={imgid}: {context_path}")
        order = rag_caption_order(
            len(captions), caption_sort_by, row.get("itm_scores"), f"for imgid={imgid}: {context_path}"
        )
        selected_indices = order[:top_k]
        cues = []
        cue_to_index = {}
        if return_indices:
            indices_by_column = {column: [] for column in cue_columns}
            seen_indices = {column: set() for column in cue_columns}
        for caption_index in selected_indices:
            for column in cue_columns:
                for text in row[column][caption_index]:
                    cue = normalize_cue(text)
                    if not cue:
                        continue
                    if cue not in cue_to_index:
                        cue_to_index[cue] = len(cues)
                        cues.append(cue)
                    if return_indices:
                        index = cue_to_index[cue]
                        if index not in seen_indices[column]:
                            seen_indices[column].add(index)
                            indices_by_column[column].append(index)
        cue_lookup[imgid] = cues
        if return_indices:
            cue_index_lookup[imgid] = indices_by_column
    if return_indices:
        return cue_lookup, cue_index_lookup
    return cue_lookup


class RAGFeatureDataset(Dataset):
    """Return (visual_inputs, cues, imgid); CLIP runs in the main process."""

    def __init__(self, df, features_path: str | Path, rag_contexts_path: str | Path,
                 top_k: int, caption_sort_by: str = "itm", return_indices: bool = False,
                 cue_columns: tuple[str, ...] = CUE_COLUMNS):
        self.dataframe = df.reset_index(drop=True)
        self.feature_store = H5FeatureStore(features_path)
        if return_indices:
            self.cue_lookup, self.cue_index_lookup = load_rag_cue_lookup(
                rag_contexts_path, top_k, caption_sort_by, return_indices=True, cue_columns=cue_columns,
            )
        else:
            self.cue_lookup = load_rag_cue_lookup(rag_contexts_path, top_k, caption_sort_by, cue_columns=cue_columns)
        imgids = set(map(int, self.dataframe["imgid"]))
        missing = imgids - self.cue_lookup.keys()
        if missing:
            raise ValueError(f"Missing cue contexts for {len(missing)} images, e.g. imgid={min(missing)}")
        for imgid in imgids:
            if not self.cue_lookup[imgid]:
                raise ValueError(f"No cues selected for imgid={imgid}; each image must have at least one cue.")

    @property
    def feature_shape(self):
        return self.feature_store.feature_shape

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        imgid = int(row["imgid"])
        visual_inputs = self.feature_store.get_feature(imgid)
        cues = self.cue_lookup[imgid]

        return visual_inputs, cues, imgid


class RAGFeatureCaptionDataset(RAGFeatureDataset):
    """Return (visual_inputs, input_ids, attention_mask, cues) for training."""

    def __init__(self, df, vocab: Vocabulary, features_path: str | Path,
                 rag_contexts_path: str | Path, max_length: int, top_k: int,
                 caption_sort_by: str = "itm"):
        super().__init__(df, features_path, rag_contexts_path, top_k, caption_sort_by)
        self.vocab = vocab
        self.max_length = max_length

    def __getitem__(self, index):
        visual_inputs, cues, _ = super().__getitem__(index)
        row = self.dataframe.iloc[index]
        input_ids, attn_mask = self.vocab.encode_from_tokens(row["tokens"], self.max_length)
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attn_mask = torch.tensor(attn_mask, dtype=torch.long)

        return visual_inputs, input_ids, attn_mask, cues


def collate_cue_batch(samples):
    """Preserve tuple order and keep variable-length cues grouped by image."""
    if len(samples[0]) == 3:
        visual_inputs, cues, imgids = zip(*samples)
        visual_inputs = default_collate(visual_inputs)
        cues = list(cues)
        imgids = default_collate(imgids)

        return visual_inputs, cues, imgids

    visual_inputs, input_ids, attention_mask, cues = zip(*samples)
    visual_inputs = default_collate(visual_inputs)
    input_ids = default_collate(input_ids)
    attention_mask = default_collate(attention_mask)
    cues = list(cues)

    return visual_inputs, input_ids, attention_mask, cues
