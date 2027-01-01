# ─── SECTION: LoFaR Low-Frequency Far-field RoPE ─────────
"""Training-free long-context positional encoding: LoFaR.

Reference: Tai et al., "LoFaR: Understanding RoPE and Extending Models Far
Beyond Their Training Length Efficiently", arXiv:2612.50938 (2026).

Near-field pairs (m - n <= L_n) use ordinary RoPE over all bands.  Far-field
non-sink pairs keep only low-frequency RoPE bands (j >= j_s) evaluated at the
fixed distance L_n, with high/mid-frequency bands dropped.  Sink keys
(n < n_s) keep high/mid bands at their true distance and use L_n for low bands.
Far-field non-sink logits are scaled around a sink-derived pivot b(m) by
lambda(m) = 1 + c(max(1, ln m / ln L) - 1), with optional pivot offset delta.
"""
from __future__ import annotations

import math

import torch

from snapmind.core.config import LoFARConfig
from snapmind.core.registry import PE
from snapmind.layers.positional.base import PositionalEncodingABC


# ─── SECTION: LoFaR Math Helpers ──────────────────────────
def lofar_frequencies(dim: int, theta: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """RoPE band frequencies ``theta_j = Theta^(-2j/d)`` for j in [0, d/2)."""
    if dim <= 0 or dim % 2 != 0:
        raise ValueError("dim must be a positive even head dimension")
    return 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=dtype) / float(dim)))


def lofar_length_scale(
    query_positions: torch.Tensor,
    *,
    strength_c: float,
    training_length: int,
) -> torch.Tensor:
    """Compute ``lambda(m) = 1 + c(max(1, ln m / ln L) - 1)`` (Eq. 8)."""
    if strength_c < 0:
        raise ValueError("strength_c must be non-negative")
    if training_length <= 1:
        raise ValueError("training_length must be >= 2")
    work_dtype = torch.float32 if query_positions.device.type == "mps" else torch.float64
    pos = query_positions.to(work_dtype).clamp(min=1.0)
    ratio = torch.log(pos) / math.log(float(training_length))
    factor = torch.clamp(ratio, min=1.0)
    return 1.0 + strength_c * (factor - 1.0)


def lofar_attention_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    config: LoFARConfig,
    *,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Compute LoFaR attention logits ``(B, H, Q, K)`` for one attention layer.

    ``q`` and ``k`` are *unrotated* queries/keys of shape ``(B, H, Q, d)`` and
    ``(B, H, K, d)``.  Positions are 1-D integer tensors of length Q and K.
    The returned logits are unscaled (the attention layer divides by sqrt(d)).
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must have shape (B, H, Q, d) and (B, H, K, d)")
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1] or q.shape[3] != k.shape[3]:
        raise ValueError("q and k must share batch, head count, and head dimension")
    dim = int(q.shape[3])
    if dim % 2 != 0:
        raise ValueError("head dimension must be even")
    half = dim // 2
    if not (0 <= config.first_low_band < half):
        raise ValueError(f"first_low_band must be in [0, {half - 1}]")
    if config.window_near < 1:
        raise ValueError("window_near must be >= 1")
    if config.num_sinks < 1:
        raise ValueError("num_sinks must be >= 1")
    if config.training_length <= 1:
        raise ValueError("training_length must be >= 2")
    if config.strength_c < 0:
        raise ValueError("strength_c must be non-negative")

    out_dtype = q.dtype
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    device = q.device
    qw = q.to(dtype=work_dtype)
    kw = k.to(dtype=work_dtype)
    qp = query_positions.to(device=device, dtype=torch.long).reshape(-1)
    kp = key_positions.to(device=device, dtype=torch.long).reshape(-1)
    if qp.numel() != q.shape[2]:
        raise ValueError("query_positions length must match q sequence length")
    if kp.numel() != k.shape[2]:
        raise ValueError("key_positions length must match k sequence length")

    freqs = lofar_frequencies(dim, theta, device, work_dtype)
    delta = (qp.unsqueeze(1) - kp.unsqueeze(0)).to(dtype=work_dtype)  # (Q, K)
    high_true = torch.zeros(q.shape[0], q.shape[1], q.shape[2], k.shape[2], device=device, dtype=work_dtype)
    low_true = torch.zeros_like(high_true)
    low_fixed = torch.zeros_like(high_true)
    fixed_distance = float(config.window_near)

    for j in range(half):
        q1 = qw[..., j]
        q2 = qw[..., j + half]
        k1 = kw[..., j]
        k2 = kw[..., j + half]
        a = torch.einsum("bhq,bhk->bhqk", q1, k1) + torch.einsum("bhq,bhk->bhqk", q2, k2)
        b = torch.einsum("bhq,bhk->bhqk", q2, k1) - torch.einsum("bhq,bhk->bhqk", q1, k2)
        theta_j = freqs[j]
        angle = delta * theta_j
        band_true = a * torch.cos(angle) - b * torch.sin(angle)
        if j < config.first_low_band:
            high_true = high_true + band_true
        else:
            low_true = low_true + band_true
            fixed_angle = fixed_distance * float(theta_j.item())
            cval = math.cos(fixed_angle)
            sval = math.sin(fixed_angle)
            low_fixed = low_fixed + (a * cval - b * sval)

    full_logits = high_true + low_true
    sink_logits = high_true + low_fixed

    near_mask = (qp.unsqueeze(1) - kp.unsqueeze(0)) <= config.window_near  # (Q, K)
    sink_keys = kp < config.num_sinks  # (K,)
    near_b = near_mask.unsqueeze(0).unsqueeze(0)
    sink_k_b = sink_keys.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1,1,1,K)

    # Sink reference b(m): maximum logit over causal sink keys, using the
    # sink's own scoring rule (near field full RoPE; far sink special).
    sink_scores = torch.where(near_b, full_logits, sink_logits)
    causal_sink = sink_keys.unsqueeze(0) & (kp.unsqueeze(0) <= qp.unsqueeze(1))  # (Q, K)
    masked_sink = torch.where(
        causal_sink.unsqueeze(0).unsqueeze(0),
        sink_scores,
        torch.full_like(sink_scores, float("-inf")),
    )
    b_ref = masked_sink.max(dim=-1).values  # (B, H, Q)
    b_ref = torch.where(torch.isfinite(b_ref), b_ref, torch.zeros_like(b_ref))

    lambda_m = lofar_length_scale(
        qp, strength_c=config.strength_c, training_length=config.training_length
    ).to(device=device, dtype=work_dtype)  # (Q,)
    lambda_view = lambda_m.unsqueeze(0).unsqueeze(0).unsqueeze(-1)  # (1,1,Q,1)
    pivot = b_ref.unsqueeze(-1) - float(config.offset_delta) * math.sqrt(float(dim))
    far_scaled = pivot + lambda_view * (low_fixed - pivot)

    far_choice = torch.where(sink_k_b, sink_logits, far_scaled)
    combined = torch.where(near_b, full_logits, far_choice)
    return combined.to(dtype=out_dtype)


# ─── SECTION: LoFaR Positional Encoding ───────────────────
# ANCHOR: LoFARPositionalEncoding
@PE.register("lofar")
class LoFARPositionalEncoding(PositionalEncodingABC):
    """LoFaR positional encoding with custom band-aware attention logits."""

    uses_custom_attention_scores = True

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 8192,
        theta: float = 10000.0,
        config: LoFARConfig | None = None,
    ) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError("dim must be a positive even head dimension")
        self.dim = int(dim)
        self.max_seq_len = int(max_seq_len)
        self.theta = float(theta)
        self.config = config if config is not None else LoFARConfig()
        self._validate_config()
        self._injection_point = "attention"

    def _validate_config(self) -> None:
        cfg = self.config
        half = self.dim // 2
        if not (0 <= cfg.first_low_band < half):
            raise ValueError(f"first_low_band must be in [0, {half - 1}]")
        if cfg.window_near < 1:
            raise ValueError("window_near must be >= 1")
        if cfg.strength_c < 0:
            raise ValueError("strength_c must be non-negative")
        if cfg.num_sinks < 1:
            raise ValueError("num_sinks must be >= 1")
        if cfg.training_length <= 1:
            raise ValueError("training_length must be >= 2")

    @property
    def injection_point(self) -> str:
        return self._injection_point

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        return x

    def apply_to_qk(
        self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # LoFaR scoring is pair-dependent (near/far/sink), so it is applied
        # through compute_attention_scores rather than a q/k rotation.
        return q, k

    def compute_attention_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
    ) -> torch.Tensor:
        return lofar_attention_logits(
            q, k, query_positions, key_positions, self.config, theta=self.theta
        )


# ENDANCHOR: LoFARPositionalEncoding
# ─── ENDSECTION: LoFaR Low-Frequency Far-field RoPE ──────
