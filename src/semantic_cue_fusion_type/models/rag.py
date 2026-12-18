import torch
from torch import Tensor, nn

from src.shared.decoder import TransformerCaptionDecoder
from src.shared.cues.fusion import SemanticCueFusionEncoder


class SemanticCueFusionTypeCaptioner(SemanticCueFusionEncoder):
    cue_type_config = {
        "type_ids": {"object_texts": 0, "attribute_texts": 1, "triplet_texts": 2},
        "initialization": "zeros", "assignment": "first_occurrence", "position": "after_cue_projector",
    }

    def __init__(self, vocab_size: int, d_model: int, nheads: int, nlayers: int,
                 dropout: float, max_length: int, pad_idx: int,
                 visual_feature_dim: int, cue_feature_dim: int, fusion_layers: int = 1):
        super().__init__(
            visual_feature_dim, cue_feature_dim, d_model, nheads, dropout, fusion_layers,
        )
        # No random draw: common weights start identically to the original model.
        self.cue_type_embeddings = nn.Parameter(torch.zeros(3, d_model))
        self.decoder = TransformerCaptionDecoder(
            vocab_size=vocab_size, d_model=d_model, nhead=nheads, num_layers=nlayers,
            dropout=dropout, max_length=max_length, pad_idx=pad_idx,
        )

    def encode_memory(self, visual_inputs: Tensor, cue_features: Tensor, cue_attention_mask: Tensor,
                      cue_type_ids: Tensor, include_cls_token: bool = False) -> Tensor:
        if visual_inputs.ndim != 3:
            raise ValueError("Visual features must have shape [batch, tokens, feature_dim].")
        if not include_cls_token and visual_inputs.size(1) < 2:
            raise ValueError("Visual features must contain CLS followed by patch tokens.")
        if cue_features.ndim != 3 or cue_features.shape[:2] != cue_attention_mask.shape:
            raise ValueError("Cue features and their attention mask must align.")
        if cue_features.size(0) != visual_inputs.size(0):
            raise ValueError("Visual and cue batch sizes must match.")
        if cue_type_ids.shape != cue_attention_mask.shape or cue_type_ids.dtype != torch.long:
            raise ValueError("Cue type IDs must be int64 and aligned with the cue mask.")
        if ((cue_type_ids < -1) | (cue_type_ids > 2)).any():
            raise ValueError("Cue type IDs must be -1, 0, 1, or 2.")
        valid = cue_attention_mask.to(dtype=torch.bool)
        has_cues = valid.any(dim=1)

        visual_tokens = visual_inputs if include_cls_token else visual_inputs[:, 1:]
        visual_memory = self.visual_projector(visual_tokens.to(dtype=self.visual_projector[0].weight.dtype))
        cue_memory = self.cue_projector(cue_features.to(dtype=self.cue_projector[0].weight.dtype))
        # Each retained cue receives its own type vector; captions/padding receive zero.
        type_memory = self.cue_type_embeddings[cue_type_ids.clamp_min(0)].to(dtype=cue_memory.dtype)
        typed_slots = valid & cue_type_ids.ge(0)
        type_memory = type_memory.masked_fill(~typed_slots.unsqueeze(-1), 0)
        cue_memory = cue_memory + type_memory
        cue_padding_mask = ~valid
        cue_memory = cue_memory.masked_fill(cue_padding_mask.unsqueeze(-1), 0)

        fused_memory = visual_memory
        if has_cues.all():
            for block in self.fusion:
                fused_memory = block(fused_memory, cue_memory, cue_padding_mask)
        elif has_cues.any():
            active_indices = has_cues.nonzero(as_tuple=True)[0]
            active_memory = visual_memory.index_select(0, active_indices)
            active_cues = cue_memory.index_select(0, active_indices)
            active_padding_mask = cue_padding_mask.index_select(0, active_indices)
            for block in self.fusion:
                active_memory = block(active_memory, active_cues, active_padding_mask)
            fused_memory = visual_memory.index_copy(0, active_indices, active_memory)
        return fused_memory

    def forward(self, visual_inputs: Tensor, input_ids: Tensor, attention_mask: Tensor,
                cue_features: Tensor, cue_attention_mask: Tensor, cue_type_ids: Tensor,
                include_cls_token: bool = False) -> Tensor:
        memory = self.encode_memory(
            visual_inputs, cue_features, cue_attention_mask, cue_type_ids,
            include_cls_token=include_cls_token,
        )
        return self.decoder(
            input_ids=input_ids[:, :-1], memory=memory, attention_mask=attention_mask[:, :-1],
        )
