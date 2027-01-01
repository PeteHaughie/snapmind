# ─── SECTION: Sparse MoE FFN ────────────────────────────
from typing import Any

import torch
import torch.nn as nn

# Import router implementations for their ROUTER registration side effect.
import snapmind.layers.moe.router  # noqa: F401
from snapmind.core.registry import FFN, ROUTER
from snapmind.layers.ffn_base import FFNBase
from snapmind.layers.moe.experts import StackedExperts


# ANCHOR: SparseMoE
@FFN.register("moe")
class SparseMoE(FFNBase):
    """Token-choice sparse mixture-of-experts feed-forward block.

    Dispatches only the tokens routed to each active expert (gather tokens,
    run the expert, weighted scatter-add) instead of materializing outputs for
    every expert.  An optional set of always-on shared experts is added to the
    routed output.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        *,
        n_experts: int = 8,
        top_k: int = 2,
        d_expert: int | None = None,
        router_type: str = "topk_softmax",
        norm_topk_prob: bool = False,
        routed_scaling_factor: float = 1.0,
        shared_experts: int = 0,
        record_routing: bool = False,
    ):
        super().__init__()
        if n_experts <= 0:
            raise ValueError("n_experts must be > 0")
        if not (1 <= top_k <= n_experts):
            raise ValueError(f"top_k must be in [1, n_experts]; got top_k={top_k}, n_experts={n_experts}")
        if shared_experts < 0:
            raise ValueError("shared_experts must be >= 0")
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.d_expert = d_expert if d_expert is not None else d_ff
        self.shared_experts = shared_experts
        self.record_routing = record_routing
        self.last_routing: dict[str, Any] | None = None
        self.forced_routing: tuple[torch.Tensor, torch.Tensor] | None = None

        self.router = ROUTER.create(
            router_type,
            d_model=d_model,
            n_experts=n_experts,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=routed_scaling_factor,
        )
        self.experts = StackedExperts(n_experts, d_model, self.d_expert)
        self.shared = StackedExperts(shared_experts, d_model, self.d_expert) if shared_experts > 0 else None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        n_tokens = flat.shape[0]
        if n_tokens == 0:
            self.last_routing = (
                {
                    "expert_counts": torch.zeros(self.n_experts, dtype=torch.long, device=flat.device),
                    "tokens": 0,
                    "indices": torch.zeros(0, self.top_k, dtype=torch.long, device=flat.device),
                    "weights": torch.zeros(0, self.top_k, dtype=flat.dtype, device=flat.device),
                }
                if self.record_routing
                else None
            )
            return torch.zeros_like(x)

        if self.forced_routing is not None:
            indices, weights = self.forced_routing
            self.forced_routing = None
            if indices.shape != weights.shape or indices.ndim != 2 or indices.shape[1] != self.top_k:
                raise ValueError(
                    f"forced routing must have shape (tokens, {self.top_k}); got {tuple(indices.shape)}"
                )
            if indices.shape[0] != n_tokens:
                raise ValueError(
                    f"forced routing has {indices.shape[0]} tokens but input has {n_tokens}"
                )
            indices = indices.to(device=flat.device, dtype=torch.long)
            weights = weights.to(device=flat.device, dtype=flat.dtype)
        else:
            indices, weights = self.router(flat)  # (N, top_k)
        output = torch.zeros_like(flat)

        if self.record_routing:
            self.last_routing = {
                "expert_counts": torch.bincount(indices.reshape(-1), minlength=self.n_experts).detach(),
                "tokens": n_tokens,
                "indices": indices.detach(),
                "weights": weights.detach(),
            }

        if self.shared is not None:
            for e in range(self.shared_experts):
                output = output + self.shared(flat, e)

        flat_experts = indices.reshape(-1)
        flat_weights = weights.reshape(-1)
        token_ids = torch.arange(n_tokens, device=flat.device).repeat_interleave(self.top_k)

        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tokens = token_ids[order]
        sorted_weights = flat_weights[order]
        unique_experts, counts = torch.unique_consecutive(sorted_experts, return_counts=True)

        start = 0
        for expert_id, count in zip(unique_experts.tolist(), counts.tolist()):
            stop = start + count
            tokens = sorted_tokens[start:stop]
            expert_out = self.experts(flat.index_select(0, tokens), expert_id)
            expert_out = expert_out * sorted_weights[start:stop].unsqueeze(-1)
            output = output.index_add(0, tokens, expert_out)
            start = stop

        output = self.dropout(output)
        return output.reshape(orig_shape)

    def set_forced_routing(self, indices: torch.Tensor, weights: torch.Tensor) -> None:
        """Force the next forward call to use recorded expert routes (one-shot)."""
        if indices.ndim != 2 or weights.ndim != 2 or indices.shape != weights.shape:
            raise ValueError("forced routing indices and weights must have the same 2-D shape")
        if indices.shape[1] != self.top_k:
            raise ValueError(f"forced routing must select {self.top_k} experts per token")
        self.forced_routing = (indices.detach().clone(), weights.detach().clone())

    def clear_forced_routing(self) -> None:
        """Drop any pending forced routing without consuming it."""
        self.forced_routing = None


# ENDANCHOR: SparseMoE
# ─── ENDSECTION: Sparse MoE FFN ─────────────────────────
