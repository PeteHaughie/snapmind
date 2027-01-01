# ─── SECTION: Stateful Layer Base ───────────────────────
import abc
from typing import Any

import torch
import torch.nn as nn

from snapmind.core.state import clone_state_value


# ANCHOR: StatefulLayerABC
class StatefulLayerABC(nn.Module, abc.ABC):
    """Base class for fixed-state layers (linear attention, SSM, recurrent mixers).

    Unlike attention layers, these layers do not keep a growing KV cache.  They
    own a fixed-shape per-request state stored in the layer's cache entry under
    ``{"state": <tensor or dict of tensors>}``.  ``forward`` receives that entry
    as *layer_state* and updates ``layer_state["state"]`` in place; callers pass
    ``layer_state=None`` for a stateless one-shot call.
    """

    @abc.abstractmethod
    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Any:
        """Return the initial state payload for *batch_size* on *device*."""

    @abc.abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        layer_state: dict | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the layer, updating ``layer_state["state"]`` when provided."""

    def snapshot_state(self, layer_state: dict) -> Any:
        """Return an independent checkpoint of ``layer_state["state"]``."""
        return clone_state_value(layer_state.get("state"))

    def restore_state(self, layer_state: dict, handle: Any) -> None:
        """Restore ``layer_state["state"]`` from a :meth:`snapshot_state` handle."""
        layer_state["state"] = clone_state_value(handle)


# ENDANCHOR: StatefulLayerABC
# ─── ENDSECTION: Stateful Layer Base ────────────────────
