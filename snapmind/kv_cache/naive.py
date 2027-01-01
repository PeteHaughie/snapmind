# ─── SECTION: Naive KV Cache ────────────────────────────
from typing import Any

import torch

from snapmind.core.registry import KV_CACHE
from snapmind.core.state import clone_state_value, state_nbytes
from snapmind.kv_cache.base import CheckpointableKVCacheABC


# ANCHOR: NaiveKVCache
@KV_CACHE.register("naive")
class NaiveKVCache(CheckpointableKVCacheABC):
    supports_layer_state = True

    def __init__(self, max_seq_len: int, n_layers: int, n_heads: int, head_dim: int):
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self._caches: dict[int, dict[str, Any] | None] = {
            i: {"k": None, "v": None} for i in range(n_layers)
        }

    def store(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor, seq_pos: int) -> None:
        cache = self._caches.get(layer_idx)
        if cache is None or "k" not in cache:
            raise RuntimeError(f"NaiveKVCache: layer {layer_idx} has no KV storage")
        cached_k = cache["k"]
        if cached_k is None:
            cache["k"] = key
            cache["v"] = value
        else:
            cache["k"] = torch.cat([cached_k, key], dim=-2)
            cache["v"] = torch.cat([cached_k, value], dim=-2)

    def fetch(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self._caches.get(layer_idx)
        k = None if cache is None else cache.get("k")
        v = None if cache is None else cache.get("v")
        if k is None or v is None:
            return (
                torch.empty(0, dtype=torch.float32),
                torch.empty(0, dtype=torch.float32),
            )
        return k, v

    def evict(self, tokens_to_keep: int) -> None:
        for i in range(self.n_layers):
            cache = self._caches.get(i)
            if cache is None or "k" not in cache:
                continue
            k = cache["k"]
            v = cache["v"]
            if k is not None and v is not None:
                cache["k"] = k[..., -tokens_to_keep:, :]
                cache["v"] = v[..., -tokens_to_keep:, :]

    def reset(self) -> None:
        for i in range(self.n_layers):
            self._caches[i] = {"k": None, "v": None}

    def memory_usage(self) -> dict:
        total_bytes = 0
        num_tokens = 0
        for cache in self._caches.values():
            if not cache:
                continue
            k = cache.get("k")
            if k is not None:
                total_bytes += k.element_size() * k.numel()
                v = cache.get("v")
                if v is not None:
                    total_bytes += v.element_size() * v.numel()
                num_tokens += k.shape[-2]
            if "state" in cache:
                total_bytes += state_nbytes(cache["state"])
        return {"num_tokens": num_tokens, "total_bytes": total_bytes}

    def layer_dicts(self) -> dict[int, dict[str, Any] | None]:
        return self._caches

    @staticmethod
    def _clone_state(
        state: dict[int, dict[str, Any] | None],
    ) -> dict[int, dict[str, Any] | None]:
        return {i: clone_state_value(layer) for i, layer in state.items()}

    def snapshot(self) -> dict[int, dict[str, Any] | None]:
        if getattr(self, "_advance_active", False):
            raise RuntimeError("cannot snapshot an unresolved tentative advance")
        return self._clone_state(self._caches)

    def restore(self, handle: dict[int, dict[str, Any] | None]) -> None:
        self._caches = self._clone_state(handle)

    def fork(self, handle: dict[int, dict[str, Any] | None]) -> dict[int, dict[str, Any] | None]:
        return self._clone_state(handle)


# ENDANCHOR: NaiveKVCache
# ─── ENDSECTION: Naive KV Cache ─────────────────────────
