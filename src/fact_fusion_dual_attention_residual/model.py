"""Original Cue fusion plus adapted attribute/triplet memory for the decoder."""

from torch import Tensor

from src.fact_fusion_dual_attention_residual.adapter import FactAdapter
from src.fact_fusion_dual_attention_residual.decoder import DualAttentionCaptionDecoder
from src.shared.cues.fusion import SemanticCueFusionEncoder


class FactFusionDualAttentionCaptioner(SemanticCueFusionEncoder):
    def __init__(self, vocab_size: int, d_model: int, nheads: int, nlayers: int,
                 dropout: float, max_length: int, pad_idx: int, visual_feature_dim: int,
                 cue_feature_dim: int, fusion_layers: int = 1, initial_gate: float = 0.1):
        super().__init__(visual_feature_dim, cue_feature_dim, d_model, nheads, dropout, fusion_layers)
        self.cue_adapter = FactAdapter(cue_feature_dim, d_model, dropout)
        self.decoder = DualAttentionCaptionDecoder(
            vocab_size, d_model, nheads, nlayers, dropout, max_length, pad_idx, initial_gate,
        )

    def encode_memory(self, visual_inputs: Tensor, cue_features: Tensor, cue_attention_mask: Tensor,
                      attr_triplet_cue_indices: Tensor, attr_triplet_cue_mask: Tensor,
                      include_cls_token: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        fused_memory, _, fusion_cue_padding_mask = self.encode_fusion(
            visual_inputs, cue_features, cue_attention_mask, include_cls_token=include_cls_token,
        )
        if attr_triplet_cue_indices.ndim != 2 or attr_triplet_cue_indices.shape != attr_triplet_cue_mask.shape:
            raise ValueError("Direct cue indices and mask must have shape [batch, direct cues].")
        if attr_triplet_cue_indices.size(0) != cue_features.size(0):
            raise ValueError("Direct indices and fusion cues must have the same batch size.")

        valid = attr_triplet_cue_mask.bool()
        indices = attr_triplet_cue_indices.masked_fill(~valid, 0)
        if ((indices < 0) | (indices >= cue_features.size(1))).any():
            raise ValueError("A direct cue index is outside the fusion cue memory.")
        if (fusion_cue_padding_mask.gather(1, indices) & valid).any():
            raise ValueError("A direct cue index refers to fusion padding.")

        # Gather raw CLIP vectors in the same cue order, before the fusion projector.
        gather_indices = indices.unsqueeze(-1).expand(-1, -1, cue_features.size(2))
        raw_cue_memory = cue_features.gather(1, gather_indices)
        if valid.any():
            cue_memory = self.cue_adapter(raw_cue_memory)
        else:
            cue_memory = fused_memory.new_zeros(*indices.shape, fused_memory.size(2))
        cue_padding_mask = ~valid
        cue_memory = cue_memory.masked_fill(cue_padding_mask.unsqueeze(-1), 0)
        return fused_memory, cue_memory, cue_padding_mask

    def forward(self, visual_inputs: Tensor, input_ids: Tensor, attention_mask: Tensor,
                cue_features: Tensor, cue_attention_mask: Tensor, attr_triplet_cue_indices: Tensor,
                attr_triplet_cue_mask: Tensor, include_cls_token: bool = False) -> Tensor:
        fused_memory, cue_memory, cue_padding_mask = self.encode_memory(
            visual_inputs, cue_features, cue_attention_mask,
            attr_triplet_cue_indices, attr_triplet_cue_mask,
            include_cls_token=include_cls_token,
        )
        logits = self.decoder(
            input_ids=input_ids[:, :-1], attention_mask=attention_mask[:, :-1], memory=fused_memory,
            cue_memory=cue_memory, cue_padding_mask=cue_padding_mask,
        )
        return logits
