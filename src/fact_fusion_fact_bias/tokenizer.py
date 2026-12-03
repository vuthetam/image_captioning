"""Map fusion cues to decoder vocabulary IDs without changing CLIP inputs."""

from typing import Sequence

import torch
from torch import Tensor

from src.shared.cues.tokenizer import tokenize_cue
from src.shared.vocabulary import Vocabulary


def encode_cue_token_ids(
    cues_per_sample: Sequence[Sequence[str]], vocab: Vocabulary, device,
) -> tuple[Tensor, Tensor]:
    """Keep cue order and deduplicate vocabulary IDs within each cue."""
    if not cues_per_sample or any(not cues for cues in cues_per_sample):
        raise ValueError("Each sample must contain at least one cue.")
    special_ids = {vocab.stoi[token] for token in vocab.special_tokens}
    batch_token_ids = []
    max_cues = max(len(cues) for cues in cues_per_sample)
    max_tokens = 1  # Keep a masked slot even when every word is out of vocabulary.
    for cues in cues_per_sample:
        sample_token_ids = []
        for cue in cues:
            token_ids = []
            seen = set()
            for word in tokenize_cue(cue):
                token_id = vocab.stoi.get(word)
                if token_id is None or token_id in special_ids or token_id in seen:
                    continue
                seen.add(token_id)
                token_ids.append(token_id)
            max_tokens = max(max_tokens, len(token_ids))
            sample_token_ids.append(token_ids)
        batch_token_ids.append(sample_token_ids)

    shape = (len(cues_per_sample), max_cues, max_tokens)
    cue_token_ids = torch.full(shape, vocab.pad_idx(), dtype=torch.long)
    cue_token_mask = torch.zeros(shape, dtype=torch.bool)
    for sample_index, sample_token_ids in enumerate(batch_token_ids):
        for cue_index, token_ids in enumerate(sample_token_ids):
            num_tokens = len(token_ids)
            cue_token_ids[sample_index, cue_index, :num_tokens] = torch.tensor(token_ids, dtype=torch.long)
            cue_token_mask[sample_index, cue_index, :num_tokens] = True

    cue_token_ids = cue_token_ids.to(device)
    cue_token_mask = cue_token_mask.to(device)
    return cue_token_ids, cue_token_mask
