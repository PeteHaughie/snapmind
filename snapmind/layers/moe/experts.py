# ─── SECTION: Stacked Experts ───────────────────────────
import torch
import torch.nn as nn

from snapmind.layers.activation.silu import SiLU


# ANCHOR: StackedExperts
class StackedExperts(nn.Module):
    """Per-expert gated MLP weights stacked across experts.

    Layout matches HuggingFace ``nn.Linear`` order with a leading expert axis:
    ``gate_proj`` and ``up_proj`` are ``(n_experts, d_expert, d_model)``,
    ``down_proj`` is ``(n_experts, d_model, d_expert)``.
    """

    def __init__(self, n_experts: int, d_model: int, d_expert: int):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.d_expert = d_expert
        self.gate_proj = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.up_proj = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.down_proj = nn.Parameter(torch.empty(n_experts, d_model, d_expert))
        self.act = SiLU()
        for param in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.normal_(param, std=0.02)

    def forward(self, x: torch.Tensor, expert_idx: int) -> torch.Tensor:
        """Run expert *expert_idx* on ``x`` of shape ``(tokens, d_model)``."""
        gate = x @ self.gate_proj[expert_idx].t()
        up = x @ self.up_proj[expert_idx].t()
        return (self.act(gate) * up) @ self.down_proj[expert_idx].t()


# ENDANCHOR: StackedExperts
# ─── ENDSECTION: Stacked Experts ────────────────────────
