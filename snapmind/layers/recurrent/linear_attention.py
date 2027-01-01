# ─── SECTION: Linear Attention Mixer ────────────────────
"""Minimal fixed-state causal linear-attention mixer.

Reference stateful layer for the Phase 3 layer-state contract: recurrence state
is a fixed ``(batch, n_heads, head_dim, head_dim)`` tensor instead of a growing
KV cache.  Causal by construction (each output only sees the running state up
to its own token), and chunked prefill equals token-by-token recurrence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from snapmind.layers.state import StatefulLayerABC


# ANCHOR: LinearAttentionMixer
class LinearAttentionMixer(StatefulLayerABC):
    """Ungated causal linear attention with ``elu + 1`` key features."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int | None = None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim if head_dim is not None else d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(
            batch_size, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=dtype
        )

    def forward(
        self,
        x: torch.Tensor,
        layer_state: dict | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.elu(self.k_proj(x)).add(1.0).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        state = None
        if layer_state is not None:
            state = layer_state.get("state")
        if state is None:
            state = self.init_state(batch, x.device, x.dtype)
        else:
            state = state.to(device=x.device, dtype=x.dtype)

        outputs = []
        for t in range(seq_len):
            kt = k[:, :, t, :]
            vt = v[:, :, t, :]
            qt = q[:, :, t, :]
            state = state + kt.unsqueeze(-1) * vt.unsqueeze(-2)
            outputs.append(torch.einsum("bhd,bhde->bhe", qt, state))

        out = torch.stack(outputs, dim=2).transpose(1, 2).reshape(batch, seq_len, self.n_heads * self.head_dim)
        if layer_state is not None:
            layer_state["state"] = state
        return self.out_proj(out)


# ENDANCHOR: LinearAttentionMixer
# ─── ENDSECTION: Linear Attention Mixer ────────────────
