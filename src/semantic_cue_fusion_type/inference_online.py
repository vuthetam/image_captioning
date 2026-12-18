"""Online image encoding, COCO KB retrieval and Semantic Cue Fusion Type decoding."""

import torch
from tqdm.auto import tqdm

from src.semantic_cue_fusion_type.dataset import pad_cue_type_ids, select_typed_contexts
from src.shared.cues.dataset import CUE_COLUMNS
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
    iterator = tqdm(dataloader, desc="Generating online Semantic Cue Fusion Type", leave=False, miniters=5, mininterval=0,
                    disable=not (show_progress and accelerator.is_local_main_process))
    for image_inputs, image_ids in iterator:
        visual_pixels = image_inputs["visual_pixels"].to(accelerator.device)
        retrieval_pixels = image_inputs["retrieval_pixels"].to(accelerator.device)
        paths = [image_paths[int(imgid)] for imgid in image_ids.tolist()]
        visual_features = visual_encoder(visual_pixels)
        image_embeddings = retrieval_encoder(retrieval_pixels)
        selected_record_groups = retriever.retrieve(image_embeddings, paths)
        contexts = []
        cue_type_ids_per_sample = []
        for records in selected_record_groups:
            sample_contexts, sample_type_ids = select_typed_contexts(records, fusion_context_type, cue_columns)
            contexts.append(sample_contexts)
            cue_type_ids_per_sample.append(sample_type_ids)
        cue_type_ids = pad_cue_type_ids(cue_type_ids_per_sample).to(accelerator.device)
        cue_features, cue_mask = cue_encoder.encode(contexts)
        with accelerator.autocast():
            fused_memory = base_model.encode_memory(
                visual_inputs=visual_features, cue_features=cue_features,
                cue_attention_mask=cue_mask, include_cls_token=False,
                cue_type_ids=cue_type_ids,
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
