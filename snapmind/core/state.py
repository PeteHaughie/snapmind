# ─── SECTION: Layer State Helpers ───────────────────────
"""Helpers for opaque per-layer state (fixed-state mixers, checkpoints)."""

from __future__ import annotations

import copy
from typing import Any

import torch


# ANCHOR: clone_state_value
def clone_state_value(value: Any) -> Any:
    """Recursively clone tensors, dicts, lists, and tuples in a state payload."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: clone_state_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_state_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_state_value(v) for v in value)
    return copy.deepcopy(value)


# ENDANCHOR: clone_state_value


# ANCHOR: state_nbytes
def state_nbytes(value: Any) -> int:
    """Byte size of tensor leaves inside a state payload."""
    if value is None:
        return 0
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, dict):
        return sum(state_nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(state_nbytes(v) for v in value)
    return 0


# ENDANCHOR: state_nbytes
# ─── ENDSECTION: Layer State Helpers ────────────────────
