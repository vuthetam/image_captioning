from typing import Iterable

import torch
from accelerate import Accelerator
from torch import nn
from tqdm.auto import tqdm

from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.semantic_cue_fusion_prefix_segment.beam_search import beam_search
from src.shared.vocabulary import Vocabulary


@torch.no_grad()
def generate_captions(
    model: nn.Module, dataloader: Iterable, vocab: Vocabulary, beam_size: int,
    max_length: int, accelerator: Accelerator, cue_encoder: CachedCLIPCueEncoder,
    length_penalty: float = 1.0, show_progress: bool = False,
    include_cls_token: bool = False,
) -> dict[int, list[str]]:
    model.eval()
    base_model = accelerator.unwrap_model(model)
    captions = {}
    iterator = tqdm(dataloader, disable=not (show_progress and accelerator.is_local_main_process),
                    leave=False, desc="Generating Semantic Cue Fusion Prefix Segment")
    for visual_inputs, prefix_ids, prefix_lengths, cues, image_ids in iterator:
        visual_inputs = visual_inputs.to(accelerator.device)
        image_ids = image_ids.to(accelerator.device)
        prefix_ids = prefix_ids.to(accelerator.device)
        prefix_lengths = prefix_lengths.to(accelerator.device)
        cue_features, cue_mask = cue_encoder.encode(cues)
        with accelerator.autocast():
            memory = base_model.encode_memory(
                visual_inputs, cue_features, cue_mask,
                include_cls_token=include_cls_token,
            )
            sequences = beam_search(
                base_model.decoder, memory, vocab, prefix_ids, prefix_lengths, beam_size, max_length, length_penalty,
            )
        gathered_sequences = accelerator.gather_for_metrics(sequences)
        gathered_ids = accelerator.gather_for_metrics(image_ids)
        if accelerator.is_main_process:
            for image_id, token_ids in zip(gathered_ids.tolist(), gathered_sequences.tolist()):
                captions[int(image_id)] = vocab.decode(token_ids, skip_special_tokens=True)
    return captions
