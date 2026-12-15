"""Online image encoding, COCO KB retrieval and Semantic Cue Fusion decoding."""

import torch
from tqdm.auto import tqdm

from src.shared.cues.dataset import CUE_COLUMNS, normalize_cue
from src.shared.inference import beam_search


class OnlineImageTransform:
    """Apply each encoder's existing image transform in RawImageDataset workers."""

    def __init__(self, visual_transform, retrieval_transform):
        self.visual_transform = visual_transform
        self.retrieval_transform = retrieval_transform

    def __call__(self, image):
        visual_pixels = self.visual_transform(image)
        retrieval_pixels = self.retrieval_transform(image)
        return {"visual_pixels": visual_pixels, "retrieval_pixels": retrieval_pixels}


def select_contexts(records, fusion_context_type="cues", cue_columns=CUE_COLUMNS):
    """Extract contexts from already selected records, preserving their order."""
    if not records:
        raise ValueError("At least one retrieved caption record is required.")
    if fusion_context_type not in {"cues", "captions"}:
        raise ValueError("fusion_context_type must be 'cues' or 'captions'.")
    if not cue_columns or len(set(cue_columns)) != len(cue_columns) or any(column not in CUE_COLUMNS for column in cue_columns):
        raise ValueError("cue_columns must be a nonempty, unique subset of CUE_COLUMNS.")

    if fusion_context_type == "captions":
        contexts = [record["caption"] for record in records]
        if any(not isinstance(caption, str) or not caption.strip() for caption in contexts):
            raise ValueError("Retrieved captions must be nonempty strings.")
        return contexts

    contexts = []
    seen = set()
    for record in records:
        for column in cue_columns:
            for text in record[column]:
                cue = normalize_cue(text)
                if cue and cue not in seen:
                    seen.add(cue)
                    contexts.append(cue)
    return contexts


@torch.no_grad()
def generate_captions_online(model, dataloader, vocab, visual_encoder, retrieval_encoder, retriever,
                             cue_encoder, image_paths, accelerator, beam_size=5, max_length=40,
                             length_penalty=1.0, show_progress=True,
                             fusion_context_type="cues", cue_columns=CUE_COLUMNS):
    model.eval()
    visual_encoder.eval()
    retrieval_encoder.eval()
    base_model = accelerator.unwrap_model(model)
    captions = {}
    iterator = tqdm(dataloader, desc="Generating online Semantic Cue Fusion", leave=False, miniters=5, mininterval=0,
                    disable=not (show_progress and accelerator.is_local_main_process))
    for image_inputs, image_ids in iterator:
        visual_pixels = image_inputs["visual_pixels"].to(accelerator.device)
        retrieval_pixels = image_inputs["retrieval_pixels"].to(accelerator.device)
        paths = [image_paths[int(imgid)] for imgid in image_ids.tolist()]
        visual_features = visual_encoder(visual_pixels)
        image_embeddings = retrieval_encoder(retrieval_pixels)
        selected_record_groups = retriever.retrieve(image_embeddings, paths)
        contexts = [
            select_contexts(records, fusion_context_type=fusion_context_type, cue_columns=cue_columns)
            for records in selected_record_groups
        ]
        cue_features, cue_mask = cue_encoder.encode(contexts)
        with accelerator.autocast():
            fused_memory = base_model.encode_memory(
                visual_inputs=visual_features, cue_features=cue_features,
                cue_attention_mask=cue_mask, include_cls_token=False,
            )
            sequences = beam_search(
                base_model.decoder, fused_memory, vocab, beam_size=beam_size,
                max_length=max_length, length_penalty=length_penalty,
            )

        image_ids = image_ids.to(accelerator.device)
        gathered_ids, gathered_sequences = accelerator.gather_for_metrics((image_ids, sequences))
        if accelerator.is_main_process:
            for imgid, token_ids in zip(gathered_ids.tolist(), gathered_sequences.tolist()):
                captions[int(imgid)] = vocab.decode(token_ids, skip_special_tokens=True)
    return captions
