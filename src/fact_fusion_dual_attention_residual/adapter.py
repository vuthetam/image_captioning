"""A position-wise residual FFN from raw CLIP cues to decoder memory."""

from torch import Tensor, nn


class FactAdapter(nn.Module):
    def __init__(self, cue_feature_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(cue_feature_dim)
        self.residual_projection = (
            nn.Identity() if cue_feature_dim == d_model else nn.Linear(cue_feature_dim, d_model)
        )
        self.ffn = nn.Sequential(
            nn.Linear(cue_feature_dim, 4 * d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout),
        )

    def forward(self, cues: Tensor) -> Tensor:
        cues = cues.to(dtype=self.norm.weight.dtype)
        return self.residual_projection(cues) + self.ffn(self.norm(cues))
