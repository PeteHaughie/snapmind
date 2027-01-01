# ─── SECTION: MoE Router Base ───────────────────────────
import abc

import torch
import torch.nn as nn


# ANCHOR: RouterABC
class RouterABC(nn.Module, abc.ABC):
    """Base class for MoE token routers.

    Implementations map hidden states ``(..., d_model)`` to ``top_k`` expert
    indices and gate weights per token.  ``indices`` is a ``(N, top_k)`` long
    tensor and ``weights`` a ``(N, top_k)`` tensor in the input dtype, where
    ``N`` is the product of the leading dimensions.
    """

    n_experts: int
    top_k: int

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(selected_expert_indices, gate_weights)``."""


# ENDANCHOR: RouterABC
# ─── ENDSECTION: MoE Router Base ────────────────────────
