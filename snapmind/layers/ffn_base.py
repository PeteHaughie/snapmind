# ─── SECTION: FFN Base ──────────────────────────────────
import abc

import torch
import torch.nn as nn


# ANCHOR: FFNBase
class FFNBase(nn.Module, abc.ABC):
    """Base class for feed-forward blocks (dense, gated, MoE, …).

    Contract: every implementation accepts ``(d_model, d_ff, dropout=0.0)``
    keyword arguments and maps ``(..., d_model)`` to ``(..., d_model)``.
    """

    d_model: int
    d_ff: int

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward block, preserving all leading dimensions."""


# ENDANCHOR: FFNBase
# ─── ENDSECTION: FFN Base ───────────────────────────────
