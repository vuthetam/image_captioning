"""Shared image-to-cue fusion; cues remain available as decoder memory."""

import torch
from torch import Tensor, nn


class SemanticCueFusionBlock(nn.Module):
    """Image-to-cue cross-attention and position-wise FFN, both post-norm."""

    def __init__(self, d_model: int, nheads: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, visual: Tensor, cues: Tensor, padding_mask: Tensor):
        attended, _ = self.attention(
            visual, cues, cues, key_padding_mask=padding_mask, need_weights=False,
        )
        hidden = self.attention_norm(visual + self.dropout(attended))
        memory = self.ffn_norm(hidden + self.dropout(self.ffn(hidden)))
        return memory


class SemanticCueFusionEncoder(nn.Module):
    """Project visual/cue features and fuse them without changing token order."""

    def __init__(self, visual_feature_dim: int, cue_feature_dim: int, d_model: int,
                 nheads: int, dropout: float, fusion_layers: int = 1):
        super().__init__()
        if fusion_layers < 1:
            raise ValueError("fusion_layers must be positive.")
        self.visual_projector = nn.Sequential(
            nn.Linear(visual_feature_dim, d_model), nn.LayerNorm(d_model),
        )
        self.cue_projector = nn.Sequential(
            nn.Linear(cue_feature_dim, d_model), nn.LayerNorm(d_model),
        )
        self.fusion = nn.ModuleList([
            SemanticCueFusionBlock(d_model, nheads, dropout) for _ in range(fusion_layers)
        ])

    def encode_fusion(self, visual_inputs: Tensor, cue_features: Tensor,
                      cue_attention_mask: Tensor, include_cls_token: bool = False
                      ) -> tuple[Tensor, Tensor, Tensor]:
        if visual_inputs.ndim != 3:
            raise ValueError("Visual features must have shape [batch, tokens, feature_dim].")
        if not include_cls_token and visual_inputs.size(1) < 2:
            raise ValueError("Visual features must contain CLS followed by patch tokens.")
        if cue_features.ndim != 3 or cue_features.shape[:2] != cue_attention_mask.shape:
            raise ValueError("Cue features and their attention mask must align.")
        if cue_features.size(0) != visual_inputs.size(0):
            raise ValueError("Visual and cue batch sizes must match.")
        if cue_features.size(1) == 0:
            raise ValueError("Cue features must contain at least one slot.")
        valid = cue_attention_mask.to(dtype=torch.bool)
        if not valid.any(dim=1).all():
            raise ValueError("Each sample must contain at least one valid cue.")

        visual_tokens = visual_inputs if include_cls_token else visual_inputs[:, 1:]
        visual_memory = self.visual_projector(
            visual_tokens.to(dtype=self.visual_projector[0].weight.dtype),
        )
        cue_memory = self.cue_projector(
            cue_features.to(dtype=self.cue_projector[0].weight.dtype),
        )
        cue_padding_mask = ~valid
        cue_memory = cue_memory.masked_fill(cue_padding_mask.unsqueeze(-1), 0)
        fused_memory = visual_memory
        for block in self.fusion:
            fused_memory = block(fused_memory, cue_memory, cue_padding_mask)
        return fused_memory, cue_memory, cue_padding_mask
