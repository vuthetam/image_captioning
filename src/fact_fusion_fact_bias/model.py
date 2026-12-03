"""Keep Cue RAG fusion and adjust decoder logits with cue-level gates."""

from torch import Tensor

from src.fact_fusion_fact_bias.decoder import FactBiasCaptionDecoder
from src.shared.cues.fusion import SemanticCueFusionEncoder


class FactFusionFactBiasCaptioner(SemanticCueFusionEncoder):
    def __init__(
        self, vocab_size: int, d_model: int, nheads: int, nlayers: int,
        dropout: float, max_length: int, pad_idx: int,
        visual_feature_dim: int, cue_feature_dim: int, fusion_layers: int = 1,
        initial_alpha: float = 0.1,
    ):
        super().__init__(visual_feature_dim, cue_feature_dim, d_model, nheads, dropout, fusion_layers)
        self.decoder = FactBiasCaptionDecoder(
            vocab_size, d_model, nheads, nlayers, dropout, max_length, pad_idx,
            initial_alpha=initial_alpha,
        )

    def encode_memory(
        self, visual_inputs: Tensor, cue_features: Tensor, cue_attention_mask: Tensor,
        include_cls_token: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Prepare fused memory and projected cues for decoder logit bias."""
        memory, cue_memory, cue_padding_mask = self.encode_fusion(
            visual_inputs, cue_features, cue_attention_mask, include_cls_token=include_cls_token,
        )
        return memory, cue_memory, cue_padding_mask

    def forward(
        self, visual_inputs: Tensor, input_ids: Tensor, attention_mask: Tensor,
        cue_features: Tensor, cue_attention_mask: Tensor,
        cue_token_ids: Tensor, cue_token_mask: Tensor, include_cls_token: bool = False,
    ) -> Tensor:
        memory, cue_memory, cue_padding_mask = self.encode_memory(
            visual_inputs, cue_features, cue_attention_mask, include_cls_token=include_cls_token,
        )
        logits = self.decoder(
            input_ids=input_ids[:, :-1], attention_mask=attention_mask[:, :-1], memory=memory,
            cue_memory=cue_memory, cue_padding_mask=cue_padding_mask,
            cue_token_ids=cue_token_ids, cue_token_mask=cue_token_mask,
        )
        return logits
