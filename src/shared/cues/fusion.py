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
        valid = cue_attention_mask.to(dtype=torch.bool)
        has_cues = valid.any(dim=1)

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
        if has_cues.all():
            for block in self.fusion:
                fused_memory = block(fused_memory, cue_memory, cue_padding_mask)
        elif has_cues.any():
            # Only samples with real cues enter attention; fully masked rows can produce NaNs.
            active_indices = has_cues.nonzero(as_tuple=True)[0]
            active_memory = visual_memory.index_select(0, active_indices)
            active_cues = cue_memory.index_select(0, active_indices)
            active_padding_mask = cue_padding_mask.index_select(0, active_indices)
            for block in self.fusion:
                active_memory = block(active_memory, active_cues, active_padding_mask)
            fused_memory = visual_memory.index_copy(0, active_indices, active_memory)
        # Samples without cues keep the projected visual patches, bypassing every fusion block.
        return fused_memory, cue_memory, cue_padding_mask
