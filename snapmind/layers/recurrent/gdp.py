# ─── SECTION: Gated DeltaProduct Mixer ──────────────────
"""Gated DeltaProduct (GDP) fixed-state mixer.

Implements the Dory2.0 GDP recurrence as a model-internal
:class:`~snapmind.layers.state.StatefulLayerABC`:

    S <- exp(g_t) S
    S <- (I - beta_{t,j} k_{t,j} k_{t,j}^T) S + beta_{t,j} k_{t,j} v_{t,j}^T   j = 0..m-1
    o_t = (S^T q_t / sqrt(d_k)) * silu(z_t), grouped RMSNorm, out_proj

Keys/queries are L2-normalized and use ``linear_num_key_heads`` shared across
groups of value heads; the depthwise causal convolution is stateful too.

Equation/weight-layout reference: NVIDIA-NeMo/Automodel Dory2 GDP reference
(Apache-2.0, `dory2/gdp.py` + `generate_reference.py`, checked 2027-01-01) and
`docs/research/dory2.md`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from snapmind.layers.state import StatefulLayerABC


# ANCHOR: GatedGroupRMSNorm
class GatedGroupRMSNorm(nn.Module):
    """RMSNorm over each contiguous group of *groups* equal slices, then affine scale."""

    def __init__(self, dim: int, groups: int, eps: float = 1e-5):
        super().__init__()
        if groups <= 0 or dim % groups != 0:
            raise ValueError(f"dim={dim} must be divisible by groups={groups}")
        self.dim = dim
        self.groups = groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        grouped = x.reshape(*shape[:-1], self.groups, self.dim // self.groups)
        grouped = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + self.eps)
        return grouped.reshape(shape) * self.weight


# ENDANCHOR: GatedGroupRMSNorm


# ANCHOR: GatedDeltaProductMixer
class GatedDeltaProductMixer(StatefulLayerABC):
    """Gated DeltaProduct mixer with ``num_householder`` delta steps per token."""

    def __init__(
        self,
        d_model: int,
        *,
        num_value_heads: int,
        value_head_dim: int,
        num_key_heads: int,
        key_head_dim: int,
        conv_kernel_dim: int = 4,
        num_householder: int = 3,
        rms_norm_eps: float = 1e-5,
        l2_norm_eps: float = 1e-6,
    ):
        super().__init__()
        if num_value_heads <= 0 or num_key_heads <= 0:
            raise ValueError("num_value_heads and num_key_heads must be > 0")
        if num_value_heads % num_key_heads != 0:
            raise ValueError("num_value_heads must be a multiple of num_key_heads")
        if value_head_dim <= 0 or key_head_dim <= 0 or conv_kernel_dim <= 0 or num_householder <= 0:
            raise ValueError("head dims, conv_kernel_dim, and num_householder must be > 0")

        self.d_model = d_model
        self.num_value_heads = num_value_heads
        self.value_head_dim = value_head_dim
        self.num_key_heads = num_key_heads
        self.key_head_dim = key_head_dim
        self.conv_kernel_dim = conv_kernel_dim
        self.num_householder = num_householder
        self.l2_norm_eps = l2_norm_eps
        self.value_heads_per_key = num_value_heads // num_key_heads

        value_dim = num_value_heads * value_head_dim
        key_dim = num_key_heads * key_head_dim
        self.value_dim = value_dim
        self.key_dim = key_dim
        self.conv_dim = num_householder * value_dim + (num_householder + 1) * key_dim

        self.v_proj = nn.Linear(d_model, num_householder * value_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_householder * key_dim, bias=False)
        self.q_proj = nn.Linear(d_model, key_dim, bias=False)
        self.z_proj = nn.Linear(d_model, value_dim, bias=False)
        self.b_proj = nn.Linear(d_model, num_householder * num_value_heads, bias=False)
        self.a_proj = nn.Linear(d_model, num_value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=conv_kernel_dim, groups=self.conv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.zeros(num_value_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_value_heads))
        self.norm = GatedGroupRMSNorm(value_dim, groups=num_key_heads, eps=rms_norm_eps)
        self.out_proj = nn.Linear(value_dim, d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict:
        return {
            "recurrent": torch.zeros(
                batch_size, self.num_value_heads, self.key_head_dim, self.value_head_dim, device=device, dtype=dtype
            ),
            "conv": torch.zeros(
                batch_size, self.conv_kernel_dim - 1, self.conv_dim, device=device, dtype=dtype
            ),
        }

    def _causal_conv(self, mixed: torch.Tensor, conv_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = mixed.shape
        full = torch.cat([conv_state, mixed], dim=1)
        weight = self.conv1d.weight[:, 0, :]  # (conv_dim, width)
        conv_out = torch.zeros(batch, seq_len, self.conv_dim, device=mixed.device, dtype=mixed.dtype)
        for j in range(self.conv_kernel_dim):
            conv_out = conv_out + full[:, j : j + seq_len, :] * weight[:, j].view(1, 1, -1)
        new_state = (
            full[:, -(self.conv_kernel_dim - 1) :, :]
            if self.conv_kernel_dim > 1
            else full[:, :0, :]
        )
        return F.silu(conv_out), new_state

    def forward(
        self,
        x: torch.Tensor,
        layer_state: dict | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        mixed = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], dim=-1)

        payload = layer_state.get("state") if layer_state is not None else None
        if isinstance(payload, dict) and "recurrent" in payload and "conv" in payload:
            recurrent = payload["recurrent"].to(device=x.device, dtype=x.dtype)
            conv_state = payload["conv"].to(device=x.device, dtype=x.dtype)
        else:
            init = self.init_state(batch, x.device, x.dtype)
            recurrent = init["recurrent"]
            conv_state = init["conv"]

        conv_out, new_conv_state = self._causal_conv(mixed, conv_state)
        v_size = self.num_householder * self.value_dim
        k_size = self.num_householder * self.key_dim
        v_raw, k_raw, q_raw = conv_out.split([v_size, k_size, self.key_dim], dim=-1)
        v = v_raw.view(batch, seq_len, self.num_householder, self.num_value_heads, self.value_head_dim)
        k = k_raw.view(batch, seq_len, self.num_householder, self.num_key_heads, self.key_head_dim)
        q = q_raw.view(batch, seq_len, self.num_key_heads, self.key_head_dim)

        k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + self.l2_norm_eps)
        q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + self.l2_norm_eps)

        g = -torch.exp(self.A_log) * F.softplus(self.a_proj(x) + self.dt_bias)
        beta = torch.sigmoid(self.b_proj(x)).view(
            batch, seq_len, self.num_householder, self.num_value_heads
        )

        k = k.repeat_interleave(self.value_heads_per_key, dim=3)
        q = q.repeat_interleave(self.value_heads_per_key, dim=2)

        outputs = []
        for t in range(seq_len):
            recurrent = recurrent * torch.exp(g[:, t])[:, :, None, None]
            for step in range(self.num_householder):
                key = k[:, t, step]
                val = v[:, t, step]
                pred = torch.einsum("bhkd,bhk->bhd", recurrent, key)
                err = val - pred
                recurrent = (
                    recurrent
                    + beta[:, t, step][:, :, None, None] * key.unsqueeze(-1) * err.unsqueeze(-2)
                )
            read = q[:, t] * (self.key_head_dim**-0.5)
            outputs.append(torch.einsum("bhkd,bhk->bhd", recurrent, read))

        out = torch.stack(outputs, dim=1).reshape(batch, seq_len, self.value_dim)
        gated = self.norm(out * F.silu(self.z_proj(x)))
        result = self.out_proj(gated)
        if layer_state is not None:
            layer_state["state"] = {"recurrent": recurrent, "conv": new_conv_state}
        return result


# ENDANCHOR: GatedDeltaProductMixer
# ─── ENDSECTION: Gated DeltaProduct Mixer ───────────────
