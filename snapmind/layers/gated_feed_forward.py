# ─── SECTION: Gated FeedForward ──────────────────────────
import torch
import torch.nn as nn

from snapmind.core.registry import FFN
from snapmind.layers.activation.silu import SiLU
from snapmind.layers.ffn_base import FFNBase


# ANCHOR: GatedFeedForward
@FFN.register("gated")
class GatedFeedForward(FFNBase):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.act = SiLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x)))


# ENDANCHOR: GatedFeedForward
# ─── ENDSECTION: Gated FeedForward ───────────────────────
