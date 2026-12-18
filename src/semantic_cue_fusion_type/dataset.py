"""Keep each deduplicated cue's first source type aligned with its CLIP slot."""

from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, default_collate

from src.shared.cues.dataset import CUE_COLUMNS, normalize_cue, select_contexts
from src.shared.dataset import H5FeatureStore, rag_caption_order
from src.shared.vocabulary import Vocabulary


def select_typed_contexts(records, fusion_context_type="cues", cue_columns=CUE_COLUMNS):
    contexts, indices_by_column = select_contexts(
        records, fusion_context_type, cue_columns, return_indices=True,
    )
    cue_types_by_text = {}
    for record in records:
        for column in indices_by_column:
            for text in record[column]:
                cue = normalize_cue(text)
                if cue and cue not in cue_types_by_text:
                    cue_types_by_text[cue] = CUE_COLUMNS.index(column)

    # Dict insertion order matches the retained cue order; raw captions follow it.
    cue_type_ids = list(cue_types_by_text.values())
    cue_type_ids.extend([-1] * (len(contexts) - len(cue_type_ids)))
    return contexts, cue_type_ids


def load_typed_context_lookup(context_path: str | Path, top_k: int, caption_sort_by: str = "itm",
                              fusion_context_type: str = "cues", cue_columns: tuple[str, ...] = CUE_COLUMNS):
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if caption_sort_by not in {"clip", "itm"}:
        raise ValueError("caption_sort_by must be 'clip' or 'itm'.")
    context_types = tuple(value.strip().lower() for value in fusion_context_type.split(","))
    if len(set(context_types)) != len(context_types) or any(value not in {"cues", "captions"} for value in context_types):
        raise ValueError("fusion_context_type must contain unique names from cues,captions.")
    selected_cue_columns = tuple(cue_columns) if "cues" in context_types else ()
    if "cues" in context_types and (not selected_cue_columns or len(set(selected_cue_columns)) != len(selected_cue_columns)
                                    or any(column not in CUE_COLUMNS for column in selected_cue_columns)):
        raise ValueError("cue_columns must be a nonempty, unique subset of CUE_COLUMNS.")
    columns = ["imgid", "captions", *selected_cue_columns]
    if caption_sort_by == "itm":
        columns.append("itm_scores")
    missing = set(columns) - set(pq.read_schema(context_path).names)
    if missing:
        raise ValueError(f"Missing typed context columns {sorted(missing)}: {context_path}")

    context_lookup, cue_type_lookup = {}, {}
    for row in pq.read_table(context_path, columns=columns).to_pylist():
        imgid = int(row["imgid"])
        if imgid in context_lookup:
            raise ValueError(f"Duplicate context imgid={imgid}: {context_path}")
        captions = row["captions"]
        if not isinstance(captions, list):
            raise ValueError(f"Invalid captions for imgid={imgid}: {context_path}")
        for column in selected_cue_columns:
            groups = row[column]
            if not isinstance(groups, list) or len(groups) != len(captions) or any(not isinstance(group, list) for group in groups):
                raise ValueError(f"{column} must contain cue lists aligned with captions for imgid={imgid}.")
        order = rag_caption_order(len(captions), caption_sort_by, row.get("itm_scores"), f"for imgid={imgid}: {context_path}")
        records = [
            {"caption": captions[index], **{column: row[column][index] for column in selected_cue_columns}}
            for index in order[:top_k]
        ]
        if records:
            context_lookup[imgid], cue_type_lookup[imgid] = select_typed_contexts(
                records, fusion_context_type, selected_cue_columns,
            )
        else:
            context_lookup[imgid], cue_type_lookup[imgid] = [], []
    return context_lookup, cue_type_lookup


def pad_cue_type_ids(cue_type_ids_per_sample):
    # -1 denotes raw captions and padding; neither receives a type vector.
    tensors = [torch.as_tensor(type_ids, dtype=torch.long) for type_ids in cue_type_ids_per_sample]
    return pad_sequence(tensors, batch_first=True, padding_value=-1)


class RAGFeatureDataset(Dataset):
    def __init__(self, df, features_path: str | Path, rag_contexts_path: str | Path,
                 top_k: int, caption_sort_by: str = "itm", fusion_context_type: str = "cues",
                 cue_columns: tuple[str, ...] = CUE_COLUMNS):
        self.dataframe = df.reset_index(drop=True)
        self.feature_store = H5FeatureStore(features_path)
        self.context_lookup, self.cue_type_lookup = load_typed_context_lookup(
            rag_contexts_path, top_k, caption_sort_by, fusion_context_type, cue_columns,
        )
        imgids = set(map(int, self.dataframe["imgid"]))
        missing = imgids - self.context_lookup.keys()
        if missing:
            raise ValueError(f"Missing contexts for {len(missing)} images, e.g. imgid={min(missing)}")
        if "captions" in {value.strip().lower() for value in fusion_context_type.split(",")}:
            for imgid in imgids:
                if not self.context_lookup[imgid]:
                    raise ValueError(f"No captions selected for imgid={imgid}.")

    @property
    def feature_shape(self):
        return self.feature_store.feature_shape

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        imgid = int(self.dataframe.iloc[index]["imgid"])
        visual_inputs = self.feature_store.get_feature(imgid)
        contexts = self.context_lookup[imgid]
        cue_type_ids = torch.tensor(self.cue_type_lookup[imgid], dtype=torch.long)
        return visual_inputs, contexts, cue_type_ids, imgid


class RAGFeatureCaptionDataset(RAGFeatureDataset):
    def __init__(self, df, vocab: Vocabulary, features_path: str | Path, rag_contexts_path: str | Path,
                 max_length: int, top_k: int, caption_sort_by: str = "itm", fusion_context_type: str = "cues",
                 cue_columns: tuple[str, ...] = CUE_COLUMNS):
        super().__init__(df, features_path, rag_contexts_path, top_k, caption_sort_by,
                         fusion_context_type=fusion_context_type, cue_columns=cue_columns)
        self.vocab = vocab
        self.max_length = max_length

    def __getitem__(self, index):
        visual_inputs, contexts, cue_type_ids, _ = super().__getitem__(index)
        input_ids, attention_mask = self.vocab.encode_from_tokens(self.dataframe.iloc[index]["tokens"], self.max_length)
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        return visual_inputs, input_ids, attention_mask, contexts, cue_type_ids


def collate_cue_batch(samples):
    if len(samples[0]) == 4:
        visual_inputs, contexts, cue_type_ids, imgids = zip(*samples)
        visual_inputs = default_collate(visual_inputs)
        contexts = list(contexts)
        cue_type_ids = pad_cue_type_ids(cue_type_ids)
        imgids = default_collate(imgids)
        return visual_inputs, contexts, cue_type_ids, imgids

    visual_inputs, input_ids, attention_mask, contexts, cue_type_ids = zip(*samples)
    visual_inputs = default_collate(visual_inputs)
    input_ids = default_collate(input_ids)
    attention_mask = default_collate(attention_mask)
    contexts = list(contexts)
    cue_type_ids = pad_cue_type_ids(cue_type_ids)
    return visual_inputs, input_ids, attention_mask, contexts, cue_type_ids
