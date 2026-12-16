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


def _parse_context_options(fusion_context_type: str, cue_columns: tuple[str, ...]):
    """Validate context sources and return only the cue columns that will be used."""
    context_types = tuple(item.strip().lower() for item in fusion_context_type.split(","))
    if (len(set(context_types)) != len(context_types)
            or any(item not in {"cues", "captions"} for item in context_types)):
        raise ValueError("fusion_context_type must contain unique names from cues,captions.")
    context_types = tuple(item for item in ("cues", "captions") if item in context_types)
    selected_cue_columns = tuple(cue_columns) if "cues" in context_types else ()
    if "cues" in context_types and (not selected_cue_columns or len(set(selected_cue_columns)) != len(selected_cue_columns)
                                    or any(column not in CUE_COLUMNS for column in selected_cue_columns)):
        raise ValueError("cue_columns must be a nonempty, unique subset of CUE_COLUMNS.")
    return context_types, selected_cue_columns


def select_contexts(records, fusion_context_type="cues", cue_columns=CUE_COLUMNS, return_indices=False):
    """Return deduplicated cues first, then captions; indices refer to the cue slots."""
    if not records:
        raise ValueError("At least one retrieved caption record is required.")
    context_types, cue_columns = _parse_context_options(fusion_context_type, cue_columns)
    contexts = []
    indices_by_column = {}
    if "cues" in context_types:
        cue_to_index = {}
        if return_indices:
            indices_by_column = {column: [] for column in cue_columns}
            seen_indices = {column: set() for column in cue_columns}
        for record in records:
            for column in cue_columns:
                for text in record[column]:
                    cue = normalize_cue(text)
                    if not cue:
                        continue
                    if cue not in cue_to_index:
                        cue_to_index[cue] = len(contexts)
                        contexts.append(cue)
                    if return_indices:
                        index = cue_to_index[cue]
                        if index not in seen_indices[column]:
                            seen_indices[column].add(index)
                            indices_by_column[column].append(index)
    if "captions" in context_types:
        captions = [record["caption"] for record in records]
        if any(not isinstance(caption, str) or not caption.strip() for caption in captions):
            raise ValueError("Retrieved captions must be nonempty strings.")
        contexts.extend(captions)
    if return_indices:
        return contexts, indices_by_column
    return contexts


def load_rag_context_lookup(context_path: str | Path, top_k: int, caption_sort_by: str = "itm",
                            fusion_context_type: str = "cues", cue_columns: tuple[str, ...] = CUE_COLUMNS,
                            return_indices: bool = False):
    """Sort/select once, then extract contexts using the same rules as online retrieval."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if caption_sort_by not in {"clip", "itm"}:
        raise ValueError("caption_sort_by must be 'clip' or 'itm'.")
    context_types, selected_cue_columns = _parse_context_options(fusion_context_type, cue_columns)
    context_name = "cue" if context_types == ("cues",) else "caption"
    columns = ["imgid", "captions", *selected_cue_columns]
    if caption_sort_by == "itm":
        columns.append("itm_scores")
    missing = set(columns) - set(pq.read_schema(context_path).names)
    if missing:
        raise ValueError(f"Missing {context_name} context columns {sorted(missing)}: {context_path}")

    context_lookup = {}
    context_index_lookup = {}
    for row in pq.read_table(context_path, columns=columns).to_pylist():
        imgid = int(row["imgid"])
        if imgid in context_lookup:
            raise ValueError(f"Duplicate {context_name} context imgid={imgid}: {context_path}")
        captions = row["captions"]
        if not isinstance(captions, list):
            raise ValueError(f"Invalid captions for imgid={imgid}: {context_path}")
        for column in selected_cue_columns:
            groups = row[column]
            if not isinstance(groups, list) or len(groups) != len(captions):
                raise ValueError(f"{column} must be aligned with captions for imgid={imgid}: {context_path}")
            if any(not isinstance(group, list) for group in groups):
                raise ValueError(f"{column} must contain cue lists for imgid={imgid}: {context_path}")
        order = rag_caption_order(
            len(captions), caption_sort_by, row.get("itm_scores"), f"for imgid={imgid}: {context_path}"
        )
        records = [
            {"caption": captions[index], **{column: row[column][index] for column in selected_cue_columns}}
            for index in order[:top_k]
        ]
        if not records:
            context_lookup[imgid] = []
            if return_indices:
                context_index_lookup[imgid] = {column: [] for column in selected_cue_columns}
        elif return_indices:
            context_lookup[imgid], context_index_lookup[imgid] = select_contexts(
                records, fusion_context_type, selected_cue_columns, return_indices=True,
            )
        else:
            context_lookup[imgid] = select_contexts(records, fusion_context_type, selected_cue_columns)
    if return_indices:
        return context_lookup, context_index_lookup
    return context_lookup


def load_rag_cue_lookup(context_path: str | Path, top_k: int, caption_sort_by: str = "itm",
                        return_indices: bool = False, cue_columns: tuple[str, ...] = CUE_COLUMNS):
    """Keep the cue-only API for pipelines that also request indices by cue type."""
    return load_rag_context_lookup(context_path, top_k, caption_sort_by, cue_columns=cue_columns,
                                   return_indices=return_indices)


class RAGFeatureDataset(Dataset):
    """Return (visual_inputs, contexts, imgid); CLIP runs in the main process."""

    def __init__(self, df, features_path: str | Path, rag_contexts_path: str | Path,
                 top_k: int, caption_sort_by: str = "itm", return_indices: bool = False,
                 cue_columns: tuple[str, ...] = CUE_COLUMNS, fusion_context_type: str = "cues"):
        context_types, cue_columns = _parse_context_options(fusion_context_type, cue_columns)
        self.dataframe = df.reset_index(drop=True)
        self.feature_store = H5FeatureStore(features_path)
        if return_indices:
            self.context_lookup, self.cue_index_lookup = load_rag_context_lookup(
                rag_contexts_path, top_k, caption_sort_by, fusion_context_type=fusion_context_type,
                return_indices=True, cue_columns=cue_columns,
            )
        else:
            self.context_lookup = load_rag_context_lookup(
                rag_contexts_path, top_k, caption_sort_by, fusion_context_type=fusion_context_type, cue_columns=cue_columns,
            )
        imgids = set(map(int, self.dataframe["imgid"]))
        missing = imgids - self.context_lookup.keys()
        if missing:
            context_name = "cue" if context_types == ("cues",) else "caption"
            raise ValueError(f"Missing {context_name} contexts for {len(missing)} images, e.g. imgid={min(missing)}")
        if "captions" in context_types:
            for imgid in imgids:
                if not self.context_lookup[imgid]:
                    raise ValueError(f"No captions selected for imgid={imgid}; each image must have at least one caption.")

    @property
    def feature_shape(self):
        return self.feature_store.feature_shape

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        imgid = int(row["imgid"])
        visual_inputs = self.feature_store.get_feature(imgid)
        contexts = self.context_lookup[imgid]

        return visual_inputs, contexts, imgid


class RAGFeatureCaptionDataset(RAGFeatureDataset):
    """Return (visual_inputs, input_ids, attention_mask, contexts) for training."""

    def __init__(self, df, vocab: Vocabulary, features_path: str | Path,
                 rag_contexts_path: str | Path, max_length: int, top_k: int,
                 caption_sort_by: str = "itm", fusion_context_type: str = "cues",
                 cue_columns: tuple[str, ...] = CUE_COLUMNS):
        super().__init__(df, features_path, rag_contexts_path, top_k, caption_sort_by,
                         cue_columns=cue_columns, fusion_context_type=fusion_context_type)
        self.vocab = vocab
        self.max_length = max_length

    def __getitem__(self, index):
        visual_inputs, contexts, _ = super().__getitem__(index)
        row = self.dataframe.iloc[index]
        input_ids, attn_mask = self.vocab.encode_from_tokens(row["tokens"], self.max_length)
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attn_mask = torch.tensor(attn_mask, dtype=torch.long)

        return visual_inputs, input_ids, attn_mask, contexts


def collate_cue_batch(samples):
    """Preserve tuple order and keep variable-length cues grouped by image."""
    if len(samples[0]) == 3:
        visual_inputs, contexts, imgids = zip(*samples)
        visual_inputs = default_collate(visual_inputs)
        contexts = list(contexts)
        imgids = default_collate(imgids)

        return visual_inputs, contexts, imgids

    visual_inputs, input_ids, attention_mask, contexts = zip(*samples)
    visual_inputs = default_collate(visual_inputs)
    input_ids = default_collate(input_ids)
    attention_mask = default_collate(attention_mask)
    contexts = list(contexts)

    return visual_inputs, input_ids, attention_mask, contexts
