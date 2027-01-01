# ─── SECTION: MoE Route Recording ───────────────────────
"""Record and replay per-layer expert routing on ``SparseMoE`` modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from snapmind.layers.moe.sparse_moe import SparseMoE


# ANCHOR: RouteRecord
@dataclass
class RouteRecord:
    module: str
    indices: torch.Tensor
    weights: torch.Tensor
    expert_counts: torch.Tensor
    tokens: int


# ENDANCHOR: RouteRecord


# ANCHOR: RouteRecorder
class RouteRecorder:
    """Context manager that captures routing decisions for every ``SparseMoE`` call.

    Temporarily turns on ``record_routing`` on all ``SparseMoE`` modules in the
    model and restores their previous flags on exit.  Records are appended in
    call order so a single forward yields one record per MoE layer (looped
    models can yield several per layer).
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.records: list[RouteRecord] = []
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._prev_flags: dict[SparseMoE, bool] = {}

    def __enter__(self) -> RouteRecorder:
        names = {
            id(module): name
            for name, module in self.model.named_modules()
            if isinstance(module, SparseMoE)
        }
        for module in self.model.modules():
            if not isinstance(module, SparseMoE):
                continue
            self._prev_flags[module] = module.record_routing
            module.record_routing = True
            name = names[id(module)]

            def hook(mod, _inputs, _output, module_name=name):
                record = mod.last_routing
                if record is not None and "indices" in record:
                    self.records.append(
                        RouteRecord(
                            module=module_name,
                            indices=record["indices"],
                            weights=record["weights"],
                            expert_counts=record["expert_counts"],
                            tokens=int(record["tokens"]),
                        )
                    )

            self._handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self, exc_type, exc, tb) -> Literal[False]:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module, flag in self._prev_flags.items():
            module.record_routing = flag
        self._prev_flags.clear()
        return False

    def per_layer(self) -> dict[str, list[RouteRecord]]:
        grouped: dict[str, list[RouteRecord]] = {}
        for record in self.records:
            grouped.setdefault(record.module, []).append(record)
        return grouped

    def last_forward(self) -> dict[str, RouteRecord]:
        """Most recent record per module (convenient for a single forward pass)."""
        return {name: group[-1] for name, group in self.per_layer().items()}

    def reset(self) -> None:
        self.records.clear()


# ENDANCHOR: RouteRecorder


# ANCHOR: replay_forward
def replay_forward(
    model: torch.nn.Module,
    routes: dict[str, RouteRecord | dict],
    *args,
    **kwargs,
):
    """Run ``model(*args, **kwargs)`` once with recorded routes forced.

    *routes* maps module names (as returned by ``model.named_modules()``) to a
    :class:`RouteRecord` or a dict with ``indices``/``weights``.  Pending forced
    routes are cleared afterwards whether or not the forward succeeds.
    """
    modules = dict(model.named_modules())
    applied: list[SparseMoE] = []
    for name, rec in routes.items():
        module = modules.get(name)
        if not isinstance(module, SparseMoE):
            raise TypeError(f"module '{name}' is not a SparseMoE layer")
        indices = rec.indices if isinstance(rec, RouteRecord) else rec["indices"]
        weights = rec.weights if isinstance(rec, RouteRecord) else rec["weights"]
        module.set_forced_routing(indices, weights)
        applied.append(module)
    try:
        return model(*args, **kwargs)
    finally:
        for module in applied:
            module.clear_forced_routing()


# ENDANCHOR: replay_forward
# ─── ENDSECTION: MoE Route Recording ────────────────────
