from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq
import torch
from torch.utils.data import default_collate

from src.shared.dataset import rag_caption_order
from src.shared.cues.dataset import RAGFeatureDataset as CueFeatureDataset, normalize_cue
from src.shared.cues.dataset import collate_cue_batch as collate_fusion_batch
from src.shared.vocabulary import Vocabulary


TOKEN_CUE_COLUMNS = ("attribute_texts", "triplet_texts")


def tokenize_cue(text: str) -> list[str]:
    """Use decoder vocabulary casing; split hyphens and remove apostrophes."""
    return text.lower().replace("-", " ").replace("'", "").split()


def load_cue_token_context_lookup(context_path: str | Path, top_k: int,
                                   caption_sort_by: str = "itm"):
    """Select attributes/triplets per caption using the fusion caption order."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if caption_sort_by not in {"clip", "itm"}:
        raise ValueError("caption_sort_by must be 'clip' or 'itm'.")
    columns = ["imgid", "captions", *TOKEN_CUE_COLUMNS]
    if caption_sort_by == "itm":
        columns.append("itm_scores")
    missing = set(columns) - set(pq.read_schema(context_path).names)
    if missing:
        raise ValueError(f"Missing cue token context columns {sorted(missing)}: {context_path}")

    context_lookup = {}
    for row in pq.read_table(context_path, columns=columns).to_pylist():
        imgid = int(row["imgid"])
        if imgid in context_lookup:
            raise ValueError(f"Duplicate cue token context imgid={imgid}: {context_path}")
        captions = row["captions"]
        if not isinstance(captions, list):
            raise ValueError(f"Invalid captions for imgid={imgid}: {context_path}")
        for column in TOKEN_CUE_COLUMNS:
            groups = row[column]
            if not isinstance(groups, list) or len(groups) != len(captions):
                raise ValueError(f"{column} must align with captions for imgid={imgid}: {context_path}")
            if any(not isinstance(group, list) for group in groups):
                raise ValueError(f"{column} must contain cue lists for imgid={imgid}: {context_path}")
        order = rag_caption_order(
            len(captions), caption_sort_by, row.get("itm_scores"), f"for imgid={imgid}: {context_path}",
        )
        caption_cue_groups = []
        for caption_index in order[:top_k]:
            cues = []
            for column in TOKEN_CUE_COLUMNS:
                for text in row[column][caption_index]:
                    cue = normalize_cue(text)
                    if cue:
                        cues.append(cue)
            caption_cue_groups.append(cues)
        context_lookup[imgid] = caption_cue_groups
    return context_lookup


def encode_cue_context(
    caption_cue_groups: Sequence[Sequence[str]],
    vocab: Vocabulary,
    tokens_per_caption: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep whole cues within each caption budget, counting each cue's EOS.

    Deduplication uses whitespace-normalized original strings. Only cues actually
    retained in memory are marked seen, so an omitted cue can fit a later group.
    """
    if tokens_per_caption < 1 or top_k < 1:
        raise ValueError("tokens_per_caption and top_k must be positive.")
    token_ids = []
    seen = set()
    for cues in caption_cue_groups[:top_k]:
        caption_token_ids = []
        for text in cues:
            cue = normalize_cue(text)
            if not cue or cue in seen:
                continue
            words = tokenize_cue(cue)
            if not words:
                continue
            cue_token_ids = [vocab.token_to_idx(word) for word in words]
            cue_token_ids.append(vocab.eos_idx())
            if len(caption_token_ids) + len(cue_token_ids) > tokens_per_caption:
                break
            caption_token_ids.extend(cue_token_ids)
            seen.add(cue)
        token_ids.extend(caption_token_ids)

    attention_mask = [1] * len(token_ids)
    max_context_length = top_k * tokens_per_caption
    padding_length = max_context_length - len(token_ids)
    token_ids.extend([vocab.pad_idx()] * padding_length)
    attention_mask.extend([0] * padding_length)
    token_ids = torch.tensor(token_ids, dtype=torch.long)
    attention_mask = torch.tensor(attention_mask, dtype=torch.long)
    return token_ids, attention_mask


class RAGFeatureDataset(CueFeatureDataset):
    """Return patches, unchanged CLIP cues and supplementary cue token IDs."""

    def __init__(self, df, vocab: Vocabulary, features_path: str | Path,
                 rag_contexts_path: str | Path, tokens_per_caption: int, top_k: int,
                 caption_sort_by: str = "itm"):
        if tokens_per_caption < 1:
            raise ValueError("tokens_per_caption must be positive.")
        super().__init__(df, features_path, rag_contexts_path, top_k, caption_sort_by)
        self.vocab = vocab
        self.tokens_per_caption = tokens_per_caption
        self.top_k = top_k
        self.max_context_length = top_k * tokens_per_caption
        self.token_context_lookup = load_cue_token_context_lookup(rag_contexts_path, top_k, caption_sort_by)

    def __getitem__(self, index):
        visual_inputs, cues, imgid = super().__getitem__(index)
        rag_input_ids, rag_attention_mask = encode_cue_context(
            self.token_context_lookup[imgid], self.vocab, self.tokens_per_caption, self.top_k,
        )
        return visual_inputs, cues, rag_input_ids, rag_attention_mask, imgid


class RAGFeatureCaptionDataset(RAGFeatureDataset):
    def __init__(self, df, vocab: Vocabulary, features_path: str | Path,
                 rag_contexts_path: str | Path, max_length: int, tokens_per_caption: int,
                 top_k: int, caption_sort_by: str = "itm"):
        super().__init__(
            df, vocab, features_path, rag_contexts_path, tokens_per_caption, top_k,
            caption_sort_by,
        )
        self.max_length = max_length

    def __getitem__(self, index):
        visual_inputs, cues, rag_input_ids, rag_attention_mask, _ = super().__getitem__(index)
        row = self.dataframe.iloc[index]
        input_ids, attention_mask = self.vocab.encode_from_tokens(row["tokens"], self.max_length)
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        return visual_inputs, input_ids, attention_mask, cues, rag_input_ids, rag_attention_mask


def collate_cue_batch(samples):
    """Use Cue RAG collation for fusion inputs and stack supplementary IDs."""
    if len(samples[0]) == 5:
        fusion_samples = [(visual, cues, imgid) for visual, cues, _, _, imgid in samples]
        visual_inputs, cues, imgids = collate_fusion_batch(fusion_samples)
        rag_input_ids = default_collate([sample[2] for sample in samples])
        rag_attention_mask = default_collate([sample[3] for sample in samples])
        return visual_inputs, cues, rag_input_ids, rag_attention_mask, imgids

    fusion_samples = [sample[:4] for sample in samples]
    visual_inputs, input_ids, attention_mask, cues = collate_fusion_batch(fusion_samples)
    rag_input_ids = default_collate([sample[4] for sample in samples])
    rag_attention_mask = default_collate([sample[5] for sample in samples])
    return visual_inputs, input_ids, attention_mask, cues, rag_input_ids, rag_attention_mask


