# ─── SECTION: Memory Planning ───────────────────────────
"""Config-only memory-fit estimates (no weights loaded, no device allocation)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from snapmind.core.architecture import SupportedArchitecture
from snapmind.core.config import ModelConfig

DTYPE_BYTES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
}


def dtype_size(dtype: str) -> int:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported dtype '{dtype}'; expected one of {sorted(DTYPE_BYTES)}")
    return DTYPE_BYTES[dtype]


def kv_cache_bytes(cfg: ModelConfig, seq_len: int, dtype: str = "bfloat16") -> int:
    """Bytes for a standard per-head KV cache: 2 × layers × kv_heads × head_dim × seq × elem."""
    if seq_len < 0:
        raise ValueError("seq_len must be >= 0")
    elem = dtype_size(dtype)
    n_kv_heads = cfg.n_kv_heads if cfg.n_kv_heads is not None else cfg.n_heads
    head_dim = cfg.head_dim if cfg.head_dim is not None else cfg.d_model // cfg.n_heads
    return 2 * cfg.n_layers * n_kv_heads * head_dim * seq_len * elem


def estimate_weight_bytes(arch: SupportedArchitecture, cfg: ModelConfig, dtype: str = "bfloat16") -> int:
    """Parameter bytes for *cfg*, counted on a meta device (no allocation)."""
    import torch

    elem = dtype_size(dtype)
    with torch.device("meta"):
        model = arch.model_cls(cfg)
    numel = sum(p.numel() for p in model.parameters())
    return int(numel) * elem


@dataclass(frozen=True)
class MemoryPlan:
    model: str
    seq_len: int
    dtype: str
    weights_bytes: int
    kv_cache_bytes: int
    total_bytes: int
    budget_bytes: int | None
    fits: bool | None
    notes: tuple[str, ...] = ()


def plan_memory(
    arch: SupportedArchitecture,
    *,
    seq_len: int | None = None,
    dtype: str = "bfloat16",
    budget_bytes: int | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> MemoryPlan:
    """Estimate weights + KV cache bytes for *arch* without loading weight payloads."""
    cfg_dict = dict(arch.default_config)
    if config_overrides:
        cfg_dict.update(config_overrides)
    cfg = ModelConfig(**cfg_dict)
    resolved_seq = cfg.max_seq_len if seq_len is None else seq_len

    weights = estimate_weight_bytes(arch, cfg, dtype)
    kv = kv_cache_bytes(cfg, resolved_seq, dtype)
    total = weights + kv
    fits = None if budget_bytes is None else total <= budget_bytes

    notes: list[str] = []
    if cfg.attention_type == "mla":
        notes.append("MLA attention uses a compressed latent KV cache; standard per-head estimate may overstate KV bytes.")
    if cfg.pe_type == "rope" and cfg.max_seq_len < resolved_seq:
        notes.append("seq_len exceeds cfg.max_seq_len; positional encoding bounds are not modeled.")
    if budget_bytes is None:
        notes.append("no budget given; fit is unknown.")

    return MemoryPlan(
        model=arch.name,
        seq_len=resolved_seq,
        dtype=dtype,
        weights_bytes=weights,
        kv_cache_bytes=kv,
        total_bytes=total,
        budget_bytes=budget_bytes,
        fits=fits,
        notes=tuple(notes),
    )


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


# ─── ENDSECTION: Memory Planning ────────────────────────
