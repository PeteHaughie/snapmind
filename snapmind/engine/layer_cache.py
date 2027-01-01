# ─── SECTION: Layer Cache Initialization ─────────────────
"""Initialize per-layer cache entries for hybrid / stateful / looped models."""

from __future__ import annotations

from typing import Any

import torch

from snapmind.core.config import resolved_layer_types


# ANCHOR: init_layer_cache_entries
def init_layer_cache_entries(model, kv: dict[int, Any], batch_size: int = 1) -> dict[int, Any]:
    """Fill state and no-attention entries in *kv* from the model's layer specs.

    KV attention entries are left as supplied by the cache object (normally
    ``{"k": None, "v": None}``).  Fixed-state layers receive
    ``{"state": model.init_layer_state(...)}`` and no-attention layers become
    ``None``.
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        return kv
    specs = resolved_layer_types(cfg)
    try:
        param = next(model.parameters())
        device, dtype = param.device, param.dtype
    except StopIteration:
        device, dtype = torch.device("cpu"), torch.float32
    init_fn = getattr(model, "init_layer_state", None)
    for i, spec in enumerate(specs):
        if spec.attention == "none":
            kv[i] = None
        elif spec.attention == "linear_attention":
            initial = init_fn(i, batch_size, device, dtype) if callable(init_fn) else None
            kv[i] = {"state": initial}
    return kv


# ENDANCHOR: init_layer_cache_entries
# ─── ENDSECTION: Layer Cache Initialization ─────────────
