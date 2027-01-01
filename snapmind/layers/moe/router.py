# ─── SECTION: Top-K Softmax Router ──────────────────────
import torch
import torch.nn as nn

from snapmind.core.registry import ROUTER
from snapmind.layers.moe.base import RouterABC


# ANCHOR: TopKSoftmaxRouter
@ROUTER.register("topk_softmax")
class TopKSoftmaxRouter(RouterABC):
    """Token-choice top-k router: softmax over all experts, then top-k.

    Mirrors Mixtral/OLMoE-style routing.  Softmax is computed in float32 for
    stable ranking; returned weights are cast to the input dtype.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int = 2,
        norm_topk_prob: bool = False,
        routed_scaling_factor: float = 1.0,
    ):
        super().__init__()
        if n_experts <= 0:
            raise ValueError("n_experts must be > 0")
        if not (1 <= top_k <= n_experts):
            raise ValueError(f"top_k must be in [1, n_experts]; got top_k={top_k}, n_experts={n_experts}")
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.gate = nn.Linear(d_model, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1, x.shape[-1])
        scores = torch.softmax(self.gate(flat).float(), dim=-1)
        top_scores, indices = torch.topk(scores, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_scores = top_scores / top_scores.sum(dim=-1, keepdim=True)
        weights = (top_scores * self.routed_scaling_factor).to(x.dtype)
        return indices, weights


# ENDANCHOR: TopKSoftmaxRouter
# ─── ENDSECTION: Top-K Softmax Router ───────────────────
