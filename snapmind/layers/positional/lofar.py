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
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute LoFaR attention logits ``(B, H, Q, K)`` for one attention layer.

    ``q`` and ``k`` are *unrotated* queries/keys of shape ``(B, H, Q, d)`` and
    ``(B, H, K, d)``.  Positions may be 1-D integer tensors shared across the
    batch or 2-D tensors ``(B, Q)`` / ``(B, K)`` (with batch size 1 broadcast).
    ``mask`` is an optional additive attention mask (``-inf`` entries masked);
    masked sink keys are excluded from the sink-reference maximum.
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

    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    device = q.device
    batch = int(q.shape[0])
    qw = q.to(dtype=work_dtype)
    kw = k.to(dtype=work_dtype)

    def _broadcast_positions(pos: torch.Tensor, length: int, name: str) -> torch.Tensor:
        prepared = pos.to(device=device, dtype=torch.long)
        if prepared.ndim == 1:
            if prepared.numel() != length:
                raise ValueError(f"{name} length must match sequence length")
            return prepared.unsqueeze(0).expand(batch, length)
        if prepared.ndim == 2:
            if prepared.shape[1] != length:
                raise ValueError(f"{name} length must match sequence length")
            if prepared.shape[0] == 1:
                return prepared.expand(batch, length)
            if prepared.shape[0] != batch:
                raise ValueError(f"{name} batch dimension must be 1 or batch size")
            return prepared
        raise ValueError(f"{name} must be 1-D or 2-D")

    qp = _broadcast_positions(query_positions, q.shape[2], "query_positions")
    kp = _broadcast_positions(key_positions, k.shape[2], "key_positions")

    freqs = lofar_frequencies(dim, theta, device, work_dtype)
    delta = (qp.unsqueeze(2) - kp.unsqueeze(1)).to(dtype=work_dtype)  # (B, Q, K)
    high_true = torch.zeros(batch, q.shape[1], q.shape[2], k.shape[2], device=device, dtype=work_dtype)
    low_true = torch.zeros_like(high_true)
    low_fixed = torch.zeros_like(high_true)
    fixed_distance = float(config.window_near)
    fixed_angles = freqs * fixed_distance
    fixed_cos = torch.cos(fixed_angles)
    fixed_sin = torch.sin(fixed_angles)

    for j in range(half):
        q1 = qw[..., j]
        q2 = qw[..., j + half]
        k1 = kw[..., j]
        k2 = kw[..., j + half]
        a = torch.einsum("bhq,bhk->bhqk", q1, k1) + torch.einsum("bhq,bhk->bhqk", q2, k2)
        b = torch.einsum("bhq,bhk->bhqk", q2, k1) - torch.einsum("bhq,bhk->bhqk", q1, k2)
        theta_j = freqs[j]
        angle = (delta * theta_j).unsqueeze(1)  # (B, 1, Q, K)
        band_true = a * torch.cos(angle) - b * torch.sin(angle)
        if j < config.first_low_band:
            high_true = high_true + band_true
        else:
            low_true = low_true + band_true
            low_fixed = low_fixed + (a * fixed_cos[j] - b * fixed_sin[j])

    full_logits = high_true + low_true
    sink_logits = high_true + low_fixed

    near_mask = (qp.unsqueeze(2) - kp.unsqueeze(1)) <= config.window_near  # (B, Q, K)
    sink_keys = kp < config.num_sinks  # (B, K)
    near_b = near_mask.unsqueeze(1)  # (B, 1, Q, K)
    sink_k_b = sink_keys[:, None, None, :]  # (B, 1, 1, K)

    # Sink reference b(m): maximum logit over causal, unmasked sink keys,
    # using the sink's own scoring rule (near field full RoPE; far sink special).
    sink_scores = torch.where(near_b, full_logits, sink_logits)
    causal_sink = sink_keys.unsqueeze(1) & (kp.unsqueeze(1) <= qp.unsqueeze(2))  # (B, Q, K)
    sink_visible = causal_sink.unsqueeze(1)  # (B, 1, Q, K)
    if mask is not None:
        mask_b = mask.to(device=device)
        if mask_b.ndim == 2:
            mask_b = mask_b.unsqueeze(0).unsqueeze(0)  # (1, 1, Q, K)
        elif mask_b.ndim == 3:
            # PyTorch adds a 3-D (H, Q, K) mask to (B, H, Q, K) logits by
            # broadcasting it across the batch dimension.
            mask_b = mask_b.unsqueeze(0)  # (1, H, Q, K)
        elif mask_b.ndim != 4:
            raise ValueError("mask must be 2-D, 3-D, or 4-D")
        sink_visible = sink_visible & torch.isfinite(mask_b)
    masked_sink = torch.where(
        sink_visible,
        sink_scores,
        torch.full_like(sink_scores, float("-inf")),
    )
    b_ref = masked_sink.max(dim=-1).values  # (B, H, Q)
    b_ref = torch.where(torch.isfinite(b_ref), b_ref, torch.zeros_like(b_ref))

    lambda_m = lofar_length_scale(
        qp, strength_c=config.strength_c, training_length=config.training_length
    ).to(device=device, dtype=work_dtype)  # (B, Q)
    lambda_view = lambda_m.unsqueeze(1).unsqueeze(-1)  # (B, 1, Q, 1)
    pivot = b_ref.unsqueeze(-1) - float(config.offset_delta) * math.sqrt(float(dim))
    far_scaled = pivot + lambda_view * (low_fixed - pivot)

    far_choice = torch.where(sink_k_b, sink_logits, far_scaled)
    combined = torch.where(near_b, full_logits, far_choice)
    # Keep low-precision (e.g. float16/bfloat16) inputs in float32 so large
    # amplified logits are not cast to a narrow dtype before attention scaling.
    return combined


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
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return lofar_attention_logits(
            q, k, query_positions, key_positions, self.config, theta=self.theta, mask=mask
        )


# ENDANCHOR: LoFARPositionalEncoding
# ─── ENDSECTION: LoFaR Low-Frequency Far-field RoPE ──────
