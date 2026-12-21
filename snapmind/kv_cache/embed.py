# ─── SECTION: EmbedKV Embedded Transform KV Cache Codec ──
"""Pure-PyTorch implementation of the EmbedKV embedded KV-cache transform codec.

Reference: Zhao, Zhou & Lucani, "EmbedKV: Scalable KV Cache Compression via
Embedded Transform Coding", arXiv:2612.30841 (2026).

Implemented: de-rotated cross-layer Karhunen-Loeve transform (KLT) calibrated
from caches, token-axis DCT pages, sensitivity/recency distortion weights,
dead-zone bit-plane quantization with a Laplacian probability model, and
PCRD-opt slope-ordered segments so that any stream prefix decodes a lower-rate
cache.  The paper's GPU binary rANS coder is intentionally replaced by
Laplacian-model rate accounting plus stored magnitude indices (see notes in
``docs/experiments/embed-kv/``); this is an experimental codec, not a
production entropy coder.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from snapmind.core.config import EmbedKVConfig
from snapmind.core.registry import KV_CODEC
from snapmind.kv_cache.base import KVCodecABC


# ─── SECTION: Transform Helpers ───────────────────────────
def dct_matrix(n: int, device: torch.device | None = None, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return the orthonormal DCT-II matrix of size ``n x n`` (rows = frequencies)."""
    if n <= 0:
        raise ValueError("n must be positive")
    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    i = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)
    mat = torch.cos(math.pi / n * (i + 0.5) * k) * math.sqrt(2.0 / n)
    mat[0, :] = math.sqrt(1.0 / n)
    return mat


def _band_for_frequency(k: int, page_len: int, full_page: int) -> int:
    """Dyadic frequency band j(k) used by EmbedKV (paper Sec. III-B)."""
    if page_len == full_page:
        idx = k
    else:
        idx = (k * full_page) // page_len
    return int(idx).bit_length()  # ceil(log2(idx + 1)); 0.bit_length() == 0


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _derotate_keys(keys: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Undo rotate-half RoPE on keys shaped ``(..., S, d)`` with cos/sin ``(S, d)``.

    Rounded (e.g. BF16) cos/sin tables need not satisfy ``cos^2 + sin^2 = 1``,
    so the adjoined rotation is divided by that squared norm to be an exact
    inverse of :func:`_rerotate_keys` for the same table.
    """
    norm2 = (cos * cos + sin * sin).clamp_min(1e-12)
    return (keys * cos - _rotate_half(keys) * sin) / norm2


def _rerotate_keys(keys: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotate-half RoPE on keys shaped ``(..., S, d)`` with cos/sin ``(S, d)``."""
    return keys * cos + _rotate_half(keys) * sin


# ─── SECTION: Stream Data Model ───────────────────────────
@dataclass
class EmbedKVUnit:
    """One coding unit ``(tensor_type, kind, pseudo-head g, band)``."""

    tensor_type: str  # "k" or "v"
    kind: str  # "body" or "recency"
    g: int
    band: int
    recency_weight: float
    magnitude: torch.Tensor  # int64, shape (n_rows, d)
    signs: torch.Tensor  # float work dtype, +1/-1, shape (n_rows, d)
    sigma: torch.Tensor  # quantized Laplacian mean-abs scale, shape (d,)
    bmax: int
    n_planes_total: int
    cum_rates: list[float]  # length n_planes_total + 1, R(0)=0
    distortions: list[float]  # length n_planes_total + 1, D(0)=sum z^2
    plane_rates: list[float]  # incremental entropy-estimated bits per plane


@dataclass
class EmbedKVSegment:
    """A consecutive-plane segment of one unit on its lower convex RD hull."""

    unit_idx: int
    start_plane: int
    end_plane: int
    rate_bits: float
    distortion_reduction: float
    slope: float


@dataclass
class _Layout:
    sink_count: int
    coded_start: int
    body_end: int
    n_body: int
    n_rec: int
    page_lengths: list[int]
    body_rows_by_band: dict[int, list[int]]
    rec_rows_by_band: dict[int, list[int]]


class EmbedKVStream:
    """Encoded embedded stream; decode a prefix via :meth:`EmbedKVCodec.decode`."""

    HEADER_BITS = 18.0

    def __init__(
        self,
        *,
        config: EmbedKVConfig,
        layer_keys: list[int],
        H: int,
        d: int,
        S: int,
        L: int,
        G: int,
        work_dtype: torch.dtype,
        device: torch.device,
        means: dict[str, torch.Tensor],
        bases: dict[str, torch.Tensor],
        tensor_weights: dict[tuple[int, str], float],
        layout: _Layout,
        units: list[EmbedKVUnit],
        segments: list[EmbedKVSegment],
        base_bits: float,
        n_elements: int,
        sink_k: dict[int, torch.Tensor],
        sink_v: dict[int, torch.Tensor],
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        had_batch: bool,
        original_dtypes: dict[tuple[int, str], torch.dtype],
    ) -> None:
        # Snapshot the configuration so later edits to the caller's config object
        # cannot change decode-time parameters of an existing stream.
        self.config = copy.deepcopy(config)
        self.layer_keys = layer_keys
        self.H = H
        self.d = d
        self.S = S
        self.L = L
        self.G = G
        self.work_dtype = work_dtype
        self.device = device
        self.means = means
        self.bases = bases
        self.tensor_weights = tensor_weights
        self.layout = layout
        self.units = units
        self.segments = segments
        self.base_bits = float(base_bits)
        # Shared cumulative payload+header bit costs so prefix queries and
        # budget selection use the exact same floating-point accumulation.
        self._cum_bits: list[float] = [self.base_bits]
        for seg in self.segments:
            self._cum_bits.append(self._cum_bits[-1] + seg.rate_bits + self.HEADER_BITS)
        self.n_elements = int(n_elements)
        self.sink_k = sink_k
        self.sink_v = sink_v
        self.rope_cos = rope_cos
        self.rope_sin = rope_sin
        self.had_batch = had_batch
        self.original_dtypes = original_dtypes

    def prefix_bits(self, n_segments: int) -> float:
        """Total stream bits for the first *n_segments* segments (incl. side info/headers)."""
        k = max(0, min(int(n_segments), len(self.segments)))
        return self._cum_bits[k]

    def max_segments_for_bits(self, budget_bits: float) -> int:
        """Longest segment prefix whose cumulative bit cost fits *budget_bits*."""
        tol = 1e-9 * max(1.0, abs(budget_bits))
        limit = float(budget_bits) + tol
        k = 0
        max_k = len(self._cum_bits) - 1
        while k < max_k and self._cum_bits[k + 1] <= limit:
            k += 1
        return k

    def prefix_rate_bpe(self, n_segments: int) -> float:
        """Rate in bits per KV element for the first *n_segments* segments."""
        return self.prefix_bits(n_segments) / float(self.n_elements)

    def total_bits(self) -> float:
        return self.prefix_bits(len(self.segments))

    def total_rate_bpe(self) -> float:
        return self.prefix_rate_bpe(len(self.segments))

    def received_planes(self, n_segments: int) -> list[int]:
        k = max(0, min(int(n_segments), len(self.segments)))
        counts = [0] * len(self.units)
        for seg in self.segments[:k]:
            if seg.end_plane > counts[seg.unit_idx]:
                counts[seg.unit_idx] = seg.end_plane
        return counts

    def total_distortion(self, n_segments: int) -> float:
        """Sum of unit weighted squared distortions at a segment prefix."""
        k = max(0, min(int(n_segments), len(self.segments)))
        per_unit = [0] * len(self.units)
        for seg in self.segments[:k]:
            if seg.end_plane > per_unit[seg.unit_idx]:
                per_unit[seg.unit_idx] = seg.end_plane
        total = 0.0
        for i, unit in enumerate(self.units):
            n = min(per_unit[i], unit.n_planes_total)
            total += unit.distortions[n]
        return total


# ─── SECTION: Codec ───────────────────────────────────────
@KV_CODEC.register("embed_kv")
class EmbedKVCodec(KVCodecABC):
    """EmbedKV embedded transform codec for multi-layer KV caches.

    Caches are dicts ``{layer_idx: {"k": tensor, "v": tensor}}`` with tensors
    shaped ``(H, S, d)`` or ``(1, H, S, d)``.  Call :meth:`fit` on calibration
    caches before :meth:`encode`.
    """

    def __init__(self, config: EmbedKVConfig | None = None) -> None:
        self.config = config if config is not None else EmbedKVConfig()
        self._validate_config(self.config)
        self._fitted = False
        self._layer_keys: list[int] = []
        self._H = 0
        self._d = 0
        self._means: dict[str, torch.Tensor] = {}
        self._bases: dict[str, torch.Tensor] = {}
        self._tensor_weights: dict[tuple[int, str], float] = {}
        self._work_dtype = torch.float64
        self._device = torch.device("cpu")

    @staticmethod
    def _validate_config(cfg: EmbedKVConfig) -> None:
        if cfg.sink_tokens < 0:
            raise ValueError("sink_tokens must be >= 0")
        if cfg.token_page_size <= 0:
            raise ValueError("token_page_size must be positive")
        if cfg.base_step <= 0:
            raise ValueError("base_step must be positive")
        if cfg.max_planes < 1:
            raise ValueError("max_planes must be >= 1")
        if cfg.sensitivity_gamma <= 0:
            raise ValueError("sensitivity_gamma must be positive")
        if len(cfg.recency_band_weights) < len(cfg.recency_band_sizes):
            raise ValueError("recency_band_weights must cover every recency band")
        for w in cfg.recency_band_weights:
            if w <= 0:
                raise ValueError("recency_band_weights must be positive")
        for layer in cfg.sensitivity_weights:
            if layer.endswith(":k") or layer.endswith(":v"):
                if cfg.sensitivity_weights[layer] <= 0:
                    raise ValueError("sensitivity weights must be positive")
            elif layer in ("k", "v"):
                if cfg.sensitivity_weights[layer] <= 0:
                    raise ValueError("sensitivity weights must be positive")

    @staticmethod
    def _work_dtype_for(device: torch.device) -> torch.dtype:
        return torch.float32 if device.type == "mps" else torch.float64

    # ─── cache extraction / validation ───
    @staticmethod
    def _extract_cache(
        kv_cache: dict[int, dict[str, torch.Tensor]],
    ) -> tuple[
        list[int],
        dict[str, list[torch.Tensor]],
        bool,
        dict[tuple[int, str], torch.dtype],
    ]:
        if not kv_cache:
            raise ValueError("kv_cache must contain at least one layer")
        layer_keys = sorted(kv_cache.keys())
        had_batch: bool | None = None
        dtypes: dict[tuple[int, str], torch.dtype] = {}
        out: dict[str, list[torch.Tensor]] = {"k": [], "v": []}
        for layer in layer_keys:
            entry = kv_cache[layer]
            if "k" not in entry or "v" not in entry:
                raise ValueError(f"layer {layer} must contain 'k' and 'v'")
            for c in ("k", "v"):
                t = entry[c]
                if t.dim() == 4:
                    if t.shape[0] != 1:
                        raise ValueError("EmbedKV supports a single sequence (batch size 1)")
                    is_batched = True
                    t = t[0]
                elif t.dim() == 3:
                    is_batched = False
                else:
                    raise ValueError(f"expected tensor shape (H,S,d) or (1,H,S,d), got {tuple(t.shape)}")
                if had_batch is None:
                    had_batch = is_batched
                elif had_batch != is_batched:
                    raise ValueError("mixed batched/unbatched cache tensors are not supported")
                dtypes[(layer, c)] = t.dtype
                out[c].append(t)
        return layer_keys, out, bool(had_batch), dtypes

    @staticmethod
    def _validate_shapes(
        layer_keys: list[int],
        tensors: dict[str, list[torch.Tensor]],
    ) -> tuple[int, int, int]:
        H, S, d = tensors["k"][0].shape
        if tensors["v"][0].shape != (H, S, d):
            raise ValueError("key and value shapes must match")
        for c in ("k", "v"):
            for idx, t in enumerate(tensors[c]):
                if t.shape != (H, S, d):
                    raise ValueError(
                        f"layer {layer_keys[idx]} {c} shape {tuple(t.shape)} differs from {(H, S, d)}"
                    )
        return H, S, d

    def _effective_tensor_weights(self, layer_keys: list[int]) -> dict[tuple[int, str], float]:
        raw_spec = self.config.sensitivity_weights
        raw: dict[tuple[int, str], float] = {}
        if raw_spec:
            for layer in layer_keys:
                for c in ("k", "v"):
                    key = f"{layer}:{c}"
                    if key in raw_spec:
                        val = float(raw_spec[key])
                    elif c in raw_spec:
                        val = float(raw_spec[c])
                    else:
                        val = 1.0
                    raw[(layer, c)] = max(val, 1e-12)
            if self.config.normalize_sensitivity:
                mean = sum(raw.values()) / len(raw)
                if mean > 0:
                    raw = {k: v / mean for k, v in raw.items()}
        else:
            raw = {(layer, c): 1.0 for layer in layer_keys for c in ("k", "v")}
        gamma = self.config.sensitivity_gamma
        return {k: max(v, 1e-12) ** gamma for k, v in raw.items()}

    def _channel_scale(
        self,
        layer_keys: list[int],
        tensor_type: str,
        weights: dict[tuple[int, str], float],
        H: int,
        d: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        blocks = []
        for layer in layer_keys:
            w = max(weights.get((layer, tensor_type), 1.0), 1e-12)
            blocks.append(torch.full((H * d,), math.sqrt(w), device=device, dtype=dtype))
        return torch.cat(blocks, dim=0)

    def _stack_layers(
        self,
        tensors: list[torch.Tensor],
        *,
        S: int,
        p: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        parts = []
        for t in tensors:
            tt = t.to(device=device, dtype=dtype)
            parts.append(tt.permute(1, 0, 2).reshape(S, -1))
        out = torch.cat(parts, dim=-1)
        if out.shape[-1] != p:
            raise ValueError(f"channel width {out.shape[-1]} != expected {p}")
        return out

    # ─── calibration ───
    def fit(
        self,
        calibration_caches: Sequence[dict[int, dict[str, torch.Tensor]]],
        *,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> None:
        """Estimate KLT means/covariances from calibration caches (offline)."""
        if not calibration_caches:
            raise ValueError("at least one calibration cache is required")
        if (rope_cos is None) != (rope_sin is None):
            raise ValueError("rope_cos and rope_sin must be provided together")
        first_keys, first_tensors, _, _ = self._extract_cache(calibration_caches[0])
        H, first_S, d = self._validate_shapes(first_keys, first_tensors)
        L = len(first_keys)
        p = L * H * d
        device = first_tensors["k"][0].device
        for c in ("k", "v"):
            if first_tensors[c][0].device != device:
                raise ValueError("all cache tensors must be on the same device")
        work_dtype = self._work_dtype_for(device)
        weights = self._effective_tensor_weights(first_keys)

        all_x: dict[str, list[torch.Tensor]] = {"k": [], "v": []}
        for cache in calibration_caches:
            keys, tensors, _, _ = self._extract_cache(cache)
            if keys != first_keys:
                raise ValueError("all calibration caches must have the same layer indices")
            H_i, S_i, d_i = self._validate_shapes(keys, tensors)
            if (H_i, d_i) != (H, d):
                raise ValueError("all calibration caches must have the same H and d")
            cos: torch.Tensor | None = None
            sin: torch.Tensor | None = None
            if rope_cos is not None and rope_sin is not None:
                cos = rope_cos.to(device=device, dtype=work_dtype)
                sin = rope_sin.to(device=device, dtype=work_dtype)
                if cos.shape != (S_i, d) or sin.shape != (S_i, d):
                    raise ValueError(f"rope_cos/rope_sin must have shape {(S_i, d)}")
            for c in ("k", "v"):
                layer_list = tensors[c]
                if c == "k" and cos is not None and sin is not None:
                    layer_list = [_derotate_keys(t.to(device=device, dtype=work_dtype), cos, sin) for t in layer_list]
                x = self._stack_layers(layer_list, S=S_i, p=p, device=device, dtype=work_dtype)
                scale = self._channel_scale(first_keys, c, weights, H, d, device, work_dtype)
                all_x[c].append(x * scale)

        means: dict[str, torch.Tensor] = {}
        bases: dict[str, torch.Tensor] = {}
        for c in ("k", "v"):
            stacked = torch.cat(all_x[c], dim=0)
            mean = stacked.mean(dim=0)
            centered = stacked - mean
            cov = centered.transpose(0, 1) @ centered / float(max(1, centered.shape[0]))
            # MPS lacks linalg.eigh; run the eigensolve on CPU and move the basis back.
            eig_device = torch.device("cpu") if device.type == "mps" else device
            cov_eig = cov.to(device=eig_device)
            vals, vecs = torch.linalg.eigh(cov_eig)
            order = torch.argsort(vals, descending=True)
            basis = vecs[:, order]
            # Deterministic eigenvector sign: largest-magnitude entry positive.
            cols = torch.arange(p, device=eig_device)
            max_idx = basis.abs().argmax(dim=0)
            signs = torch.sign(basis[max_idx, cols])
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            basis = (basis * signs.unsqueeze(0)).to(device=device)
            means[c] = mean.detach().clone()
            bases[c] = basis.detach().clone()
        self._layer_keys = list(first_keys)
        self._H = H
        self._d = d
        self._means = means
        self._bases = bases
        self._tensor_weights = weights
        self._work_dtype = work_dtype
        self._device = device
        self._fitted = True

    # ─── layout ───
    def _build_layout(self, S: int, H: int, d: int) -> _Layout:
        cfg = self.config
        s0 = min(max(cfg.sink_tokens, 0), S)
        coded_start = s0
        rem_end = S
        rec_ranges: list[tuple[int, int, int]] = []
        for beta, size in enumerate(cfg.recency_band_sizes):
            if size <= 0:
                continue
            avail = rem_end - coded_start
            if avail <= 0:
                break
            take = min(int(size), avail)
            start = rem_end - take
            rec_ranges.append((beta, start, rem_end))
            rem_end = start
        body_end = rem_end

        page_lengths: list[int] = []
        body_rows_by_band: dict[int, list[int]] = {}
        row_offset = 0
        pos = coded_start
        P = cfg.token_page_size
        while pos < body_end:
            r = min(P, body_end - pos)
            page_lengths.append(r)
            for k in range(r):
                band = _band_for_frequency(k, r, P)
                body_rows_by_band.setdefault(band, []).append(row_offset + k)
            row_offset += r
            pos += r

        rec_rows_by_band: dict[int, list[int]] = {}
        for beta, start, end in rec_ranges:
            rec_rows_by_band[beta] = list(range(start - body_end, end - body_end))

        return _Layout(
            sink_count=s0,
            coded_start=coded_start,
            body_end=body_end,
            n_body=body_end - coded_start,
            n_rec=S - body_end,
            page_lengths=page_lengths,
            body_rows_by_band=body_rows_by_band,
            rec_rows_by_band=rec_rows_by_band,
        )

    # ─── unit encoding / reconstruction ───
    def _encode_unit(
        self,
        z: torch.Tensor,
        *,
        tensor_type: str,
        kind: str,
        g: int,
        band: int,
        recency_weight: float,
    ) -> EmbedKVUnit:
        cfg = self.config
        delta0 = float(cfg.base_step)
        # Offline encoding must not retain the source forward graph in the
        # stored unit tensors (e.g. the quantized scale).
        z = z.detach()
        abs_z = z.abs()
        m = torch.floor(abs_z / delta0).to(torch.int64)
        signs = torch.where(z < 0, torch.full_like(z, -1.0), torch.ones_like(z))
        mean_abs = abs_z.mean(dim=0)
        sigma_safe = torch.clamp(mean_abs, min=1e-12)
        expo = torch.round(2.0 * torch.log2(sigma_safe))
        expo = torch.clamp(expo, -31.0, 32.0)
        sigma_q = torch.pow(torch.tensor(2.0, device=z.device, dtype=z.dtype), expo / 2.0)

        max_m = int(m.max().item()) if m.numel() > 0 else 0
        d0 = float((z * z).sum().item())
        if max_m == 0:
            return EmbedKVUnit(
                tensor_type=tensor_type,
                kind=kind,
                g=g,
                band=band,
                recency_weight=recency_weight,
                magnitude=m,
                signs=signs,
                sigma=sigma_q,
                bmax=0,
                n_planes_total=0,
                cum_rates=[0.0],
                distortions=[d0],
                plane_rates=[],
            )

        bmax = max_m.bit_length() - 1
        n_planes_total = min(bmax + 1, cfg.max_planes)
        plane_rates: list[float] = []
        cum_rates = [0.0]
        distortions = [d0]
        one = torch.tensor(1.0, device=z.device, dtype=z.dtype)
        tiny = 1e-12
        for idx in range(n_planes_total):
            b = bmax - idx
            T = float(2.0**b) * delta0
            alpha = torch.clamp(torch.exp(-T / sigma_q), min=tiny, max=1.0 - tiny)
            already = (m >> (b + 1)) > 0
            bit = ((m >> b) & 1).bool()

            # alpha*(1-alpha)/(1-alpha^2) == alpha/(1+alpha); the latter avoids
            # 0/0 when a float32 alpha rounds to 1.
            p_sig = alpha / (1.0 + alpha)
            p_sig = torch.clamp(p_sig, min=tiny, max=1.0 - tiny)
            rate_not = torch.where(bit, -torch.log2(p_sig), -torch.log2(1.0 - p_sig))
            rate_not = rate_not + bit.to(z.dtype)  # sign costs 1 bit when significant

            p_zero = torch.clamp(1.0 / (1.0 + alpha), min=tiny, max=1.0 - tiny)
            p_one = torch.clamp(alpha / (1.0 + alpha), min=tiny, max=1.0 - tiny)
            rate_already = torch.where(bit, -torch.log2(p_one), -torch.log2(p_zero))
            rate_coeff = torch.where(already, rate_already, rate_not)
            rate_plane = float(rate_coeff.sum().item())
            plane_rates.append(rate_plane)
            cum_rates.append(cum_rates[-1] + rate_plane)

            q = m >> b
            qf = q.to(z.dtype)
            u = T / sigma_q
            delta = sigma_q * (one - u / torch.expm1(u))
            delta = torch.clamp(delta, min=0.0, max=T / 2.0)
            mag = qf * T + delta.unsqueeze(0)
            mag = torch.where(q > 0, mag, torch.zeros_like(mag))
            z_hat = signs * mag
            distortions.append(float(((z - z_hat) ** 2).sum().item()))

        return EmbedKVUnit(
            tensor_type=tensor_type,
            kind=kind,
            g=g,
            band=band,
            recency_weight=recency_weight,
            magnitude=m,
            signs=signs,
            sigma=sigma_q,
            bmax=bmax,
            n_planes_total=n_planes_total,
            cum_rates=cum_rates,
            distortions=distortions,
            plane_rates=plane_rates,
        )

    @staticmethod
    def _reconstruct_unit(unit: EmbedKVUnit, n_received: int, delta0: float) -> torch.Tensor:
        n = max(0, min(int(n_received), unit.n_planes_total))
        if n == 0:
            return torch.zeros_like(unit.signs)
        b = unit.bmax - n + 1
        q = unit.magnitude >> b
        T = float(2.0**b) * delta0
        u = T / unit.sigma
        one = torch.tensor(1.0, device=unit.signs.device, dtype=unit.signs.dtype)
        delta = unit.sigma * (one - u / torch.expm1(u))
        delta = torch.clamp(delta, min=0.0, max=T / 2.0)
        qf = q.to(unit.signs.dtype)
        mag = qf * T + delta.unsqueeze(0)
        mag = torch.where(q > 0, mag, torch.zeros_like(mag))
        return unit.signs * mag

    def _build_segments(self, units: list[EmbedKVUnit]) -> list[EmbedKVSegment]:
        segments: list[EmbedKVSegment] = []
        for ui, unit in enumerate(units):
            N = unit.n_planes_total
            if N <= 0:
                continue
            points: list[tuple[int, float, float]] = [(0, 0.0, unit.distortions[0])]
            best_d = unit.distortions[0]
            for n in range(1, N + 1):
                d = unit.distortions[n]
                if d < best_d - 1e-18:
                    points.append((n, unit.cum_rates[n], d))
                    best_d = d
            hull: list[tuple[int, float, float]] = []
            for pt in points:
                while len(hull) >= 2:
                    n1, r1, d1 = hull[-2]
                    n2, r2, d2 = hull[-1]
                    n3, r3, d3 = pt
                    if r2 <= r1 or r3 <= r2:
                        hull.pop()
                        continue
                    s12 = (d2 - d1) / (r2 - r1)
                    s23 = (d3 - d2) / (r3 - r2)
                    if s12 >= s23:
                        hull.pop()
                    else:
                        break
                hull.append(pt)
            for j in range(1, len(hull)):
                n0, r0, d0 = hull[j - 1]
                n1, r1, d1 = hull[j]
                dr = r1 - r0
                dd = d0 - d1
                if dr <= 0 or dd <= 0:
                    continue
                segments.append(
                    EmbedKVSegment(
                        unit_idx=ui,
                        start_plane=n0,
                        end_plane=n1,
                        rate_bits=dr,
                        distortion_reduction=dd,
                        slope=dd / dr,
                    )
                )
        segments.sort(key=lambda seg: (-seg.slope, seg.unit_idx, seg.end_plane))
        return segments

    # ─── encode ───
    def encode(
        self,
        kv_cache: dict[int, dict[str, torch.Tensor]],
        *,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> EmbedKVStream:
        if not self._fitted:
            raise RuntimeError("EmbedKVCodec.fit() must be called before encode()")
        if (rope_cos is None) != (rope_sin is None):
            raise ValueError("rope_cos and rope_sin must be provided together")
        layer_keys, tensors, had_batch, dtypes = self._extract_cache(kv_cache)
        if layer_keys != self._layer_keys:
            raise ValueError("cache layer indices differ from calibration")
        H, S, d = self._validate_shapes(layer_keys, tensors)
        if (H, d) != (self._H, self._d):
            raise ValueError("cache H/d differ from calibration")
        L = len(layer_keys)
        p = L * H * d
        G = L * H
        device = tensors["k"][0].device
        work_dtype = self._work_dtype_for(device)
        weights = self._effective_tensor_weights(layer_keys)
        layout = self._build_layout(S, H, d)

        cos_w: torch.Tensor | None = None
        sin_w: torch.Tensor | None = None
        if rope_cos is not None and rope_sin is not None:
            cos_w = rope_cos.to(device=device, dtype=work_dtype).detach().clone()
            sin_w = rope_sin.to(device=device, dtype=work_dtype).detach().clone()
            if cos_w.shape != (S, d) or sin_w.shape != (S, d):
                raise ValueError(f"rope_cos/rope_sin must have shape {(S, d)}")

        # Raw sink tokens are stored losslessly and accounted at BF16 rate.
        sink_k: dict[int, torch.Tensor] = {}
        sink_v: dict[int, torch.Tensor] = {}
        if layout.sink_count > 0:
            for idx, layer in enumerate(layer_keys):
                sink_k[layer] = tensors["k"][idx][:, : layout.sink_count, :].detach().clone()
                sink_v[layer] = tensors["v"][idx][:, : layout.sink_count, :].detach().clone()

        means: dict[str, torch.Tensor] = {}
        bases: dict[str, torch.Tensor] = {}
        for c in ("k", "v"):
            means[c] = self._means[c].to(device=device, dtype=work_dtype)
            bases[c] = self._bases[c].to(device=device, dtype=work_dtype)

        units: list[EmbedKVUnit] = []
        for c in ("k", "v"):
            layer_list = tensors[c]
            if c == "k" and cos_w is not None and sin_w is not None:
                layer_list = [
                    _derotate_keys(t.to(device=device, dtype=work_dtype), cos_w, sin_w) for t in layer_list
                ]
            x = self._stack_layers(layer_list, S=S, p=p, device=device, dtype=work_dtype)
            scale = self._channel_scale(layer_keys, c, weights, H, d, device, work_dtype)
            y = (x * scale - means[c]) @ bases[c]
            y_reshaped = y.reshape(S, G, d)

            body_coeffs: torch.Tensor | None = None
            if layout.n_body > 0:
                body_flat = y_reshaped[layout.coded_start : layout.body_end].reshape(layout.n_body, p)
                dct_cache: dict[int, torch.Tensor] = {}
                offset = 0
                out_flat = torch.empty_like(body_flat)
                for r in layout.page_lengths:
                    if r not in dct_cache:
                        dct_cache[r] = dct_matrix(r, device=device, dtype=work_dtype)
                    out_flat[offset : offset + r] = dct_cache[r] @ body_flat[offset : offset + r]
                    offset += r
                body_coeffs = out_flat.reshape(layout.n_body, G, d)

            if body_coeffs is not None:
                for band in sorted(layout.body_rows_by_band):
                    rows = torch.tensor(layout.body_rows_by_band[band], device=device, dtype=torch.long)
                    band_coeffs = body_coeffs[rows]  # (n_rows, G, d)
                    for g in range(G):
                        z = band_coeffs[:, g, :]
                        units.append(
                            self._encode_unit(
                                z,
                                tensor_type=c,
                                kind="body",
                                g=g,
                                band=band,
                                recency_weight=1.0,
                            )
                        )

            if layout.n_rec > 0:
                y_rec = y_reshaped[layout.body_end : S]  # (n_rec, G, d)
                for beta in sorted(layout.rec_rows_by_band):
                    w_beta = float(self.config.recency_band_weights[beta])
                    sqrt_w = math.sqrt(w_beta)
                    rows = torch.tensor(layout.rec_rows_by_band[beta], device=device, dtype=torch.long)
                    band_coeffs = y_rec[rows] * sqrt_w
                    for g in range(G):
                        z = band_coeffs[:, g, :]
                        units.append(
                            self._encode_unit(
                                z,
                                tensor_type=c,
                                kind="recency",
                                g=g,
                                band=beta,
                                recency_weight=w_beta,
                            )
                        )

        segments = self._build_segments(units)
        sink_bits = float(layout.sink_count * L * 2 * H * d * 16)
        unit_side_bits = float(len(units) * (6 + 6 * d))
        base_bits = sink_bits + unit_side_bits
        n_elements = 2 * L * H * S * d

        return EmbedKVStream(
            config=self.config,
            layer_keys=layer_keys,
            H=H,
            d=d,
            S=S,
            L=L,
            G=G,
            work_dtype=work_dtype,
            device=device,
            means=means,
            bases=bases,
            tensor_weights=weights,
            layout=layout,
            units=units,
            segments=segments,
            base_bits=base_bits,
            n_elements=n_elements,
            sink_k=sink_k,
            sink_v=sink_v,
            rope_cos=cos_w,
            rope_sin=sin_w,
            had_batch=had_batch,
            original_dtypes=dtypes,
        )

    # ─── decode ───
    def decode(
        self,
        stream: EmbedKVStream,
        *,
        rate_bpe: float | None = None,
        n_segments: int | None = None,
    ) -> dict[int, dict[str, torch.Tensor]]:
        if rate_bpe is not None and n_segments is not None:
            raise ValueError("specify at most one of rate_bpe or n_segments")
        if rate_bpe is not None and rate_bpe < 0:
            raise ValueError("rate_bpe must be non-negative")
        if n_segments is not None and n_segments < 0:
            raise ValueError("n_segments must be non-negative")

        if n_segments is not None:
            k = min(int(n_segments), len(stream.segments))
        elif rate_bpe is not None:
            budget = float(rate_bpe) * stream.n_elements
            k = stream.max_segments_for_bits(budget)
        else:
            k = len(stream.segments)

        received = stream.received_planes(k)
        layout = stream.layout
        H, d, S, L, G = stream.H, stream.d, stream.S, stream.L, stream.G
        p = L * H * d
        device = stream.device
        work_dtype = stream.work_dtype
        cfg = stream.config

        # Reconstruct units back into KLT coefficient arrays.
        body_coeffs: dict[str, torch.Tensor] = {}
        rec_coeffs: dict[str, torch.Tensor] = {}
        for c in ("k", "v"):
            body_coeffs[c] = torch.zeros(layout.n_body, G, d, device=device, dtype=work_dtype)
            rec_coeffs[c] = torch.zeros(layout.n_rec, G, d, device=device, dtype=work_dtype)

        for ui, unit in enumerate(stream.units):
            z_hat = self._reconstruct_unit(unit, received[ui], float(cfg.base_step))
            y_hat = z_hat / math.sqrt(unit.recency_weight)
            if unit.kind == "body":
                rows_list = layout.body_rows_by_band.get(unit.band, [])
                if not rows_list:
                    continue
                rows = torch.tensor(rows_list, device=device, dtype=torch.long)
                body_coeffs[unit.tensor_type][rows, unit.g, :] = y_hat
            else:
                rows_list = layout.rec_rows_by_band.get(unit.band, [])
                if not rows_list:
                    continue
                rows = torch.tensor(rows_list, device=device, dtype=torch.long)
                rec_coeffs[unit.tensor_type][rows, unit.g, :] = y_hat

        # Inverse transforms per tensor type.
        canonical_out: dict[str, dict[int, torch.Tensor]] = {"k": {}, "v": {}}
        for c in ("k", "v"):
            y_full = torch.zeros(S, p, device=device, dtype=work_dtype)
            if layout.n_body > 0:
                body_flat = body_coeffs[c].reshape(layout.n_body, p)
                dct_cache: dict[int, torch.Tensor] = {}
                offset = 0
                out_flat = torch.empty_like(body_flat)
                for r in layout.page_lengths:
                    if r not in dct_cache:
                        dct_cache[r] = dct_matrix(r, device=device, dtype=work_dtype)
                    out_flat[offset : offset + r] = dct_cache[r].transpose(0, 1) @ body_flat[offset : offset + r]
                    offset += r
                y_full[layout.coded_start : layout.body_end] = out_flat
            if layout.n_rec > 0:
                y_full[layout.body_end : S] = rec_coeffs[c].reshape(layout.n_rec, p)

            x_scaled = y_full @ stream.bases[c].transpose(0, 1) + stream.means[c]
            scale = self._channel_scale(stream.layer_keys, c, stream.tensor_weights, H, d, device, work_dtype)
            x = x_scaled / scale.unsqueeze(0)

            for idx, layer in enumerate(stream.layer_keys):
                block = x[:, idx * H * d : (idx + 1) * H * d].reshape(S, H, d).permute(1, 0, 2)
                if c == "k" and stream.rope_cos is not None and stream.rope_sin is not None:
                    block = _rerotate_keys(block, stream.rope_cos, stream.rope_sin)
                if layout.sink_count > 0:
                    sink_src = stream.sink_k[layer] if c == "k" else stream.sink_v[layer]
                    out_dtype = stream.original_dtypes[(layer, c)]
                    block_out = block.to(out_dtype)
                    block_out[:, : layout.sink_count, :] = sink_src.to(dtype=out_dtype, device=device)
                else:
                    block_out = block.to(stream.original_dtypes[(layer, c)])
                canonical_out[c][layer] = block_out

        result: dict[int, dict[str, torch.Tensor]] = {}
        for layer in stream.layer_keys:
            k_t = canonical_out["k"][layer]
            v_t = canonical_out["v"][layer]
            if stream.had_batch:
                k_t = k_t.unsqueeze(0)
                v_t = v_t.unsqueeze(0)
            result[layer] = {"k": k_t, "v": v_t}
        return result


# ENDANCHOR: EmbedKVCodec
# ─── ENDSECTION: EmbedKV Embedded Transform KV Cache Codec ──
