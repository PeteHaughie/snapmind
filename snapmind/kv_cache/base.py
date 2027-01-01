# ─── SECTION: KV Cache ABC ──────────────────────────────
import abc
from typing import Any, Literal

import torch


# ANCHOR: KVCacheABC
class KVCacheABC(abc.ABC):
    """Base class for KV cache strategies (naive, sliding window, paged, …).

    Subclasses manage per-layer key/value storage and expose standard lifecycle
    operations: :meth:`store`, :meth:`fetch`, :meth:`evict`, :meth:`reset`,
    and :meth:`layer_dicts`.

    ``supports_layer_state`` reports whether opaque fixed-state entries
    (``{"state": ...}`` and ``None`` for no-state layers) can live in
    :meth:`layer_dicts` and be preserved by checkpoint snapshots.
    """

    supports_layer_state: bool = False

    @abc.abstractmethod
    def store(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor, seq_pos: int) -> None:
        """Store *key* and *value* tensors for the given layer at *seq_pos*."""

    @abc.abstractmethod
    def fetch(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(keys, values)`` for the given layer, concatenated along the sequence dim."""

    @abc.abstractmethod
    def evict(self, tokens_to_keep: int) -> None:
        """Drop all but the *tokens_to_keep* most recent entries."""

    @abc.abstractmethod
    def reset(self) -> None:
        """Clear all cached data."""

    @abc.abstractmethod
    def memory_usage(self) -> dict:
        """Return a dict with memory/block statistics (keys vary by strategy)."""

    @abc.abstractmethod
    def layer_dicts(self) -> dict[int, Any]:
        """Return the per-layer ``{layer_idx: {"k": tensor, "v": tensor}}`` dict.

        The returned dicts are live references — mutations by attention layers
        (in-place tensor updates) propagate back to the cache.
        """


# ENDANCHOR: KVCacheABC


# ANCHOR: KVCodecABC
class KVCodecABC(abc.ABC):
    """Base class for KV-cache codecs (offline compression/streaming codecs).

    Unlike :class:`KVCacheABC`, which manages a live per-layer cache during
    generation, a KV codec encodes a completed multi-layer cache into a stream
    and reconstructs a cache from a (possibly truncated) stream.
    """

    @abc.abstractmethod
    def encode(self, kv_cache: dict[int, dict[str, torch.Tensor]]) -> Any:
        """Encode *kv_cache* and return an opaque stream object."""

    @abc.abstractmethod
    def decode(self, stream: Any) -> dict[int, dict[str, torch.Tensor]]:
        """Decode *stream* (optionally truncated to a rate/prefix) to a cache."""


# ENDANCHOR: KVCodecABC


# ANCHOR: CheckpointableKVCacheABC
class CheckpointableKVCacheABC(KVCacheABC):
    """Optional KV cache contract supporting checkpoints, forks, and tentative advances.

    Subclasses implement :meth:`snapshot`, :meth:`restore`, and :meth:`fork`.
    Use :meth:`advance` to guard tentative mutations: on exception (or an
    explicit ``abort()``) the cache returns to the snapshot; a clean exit (or
    ``commit()``) keeps the mutation.
    """

    @abc.abstractmethod
    def snapshot(self) -> Any:
        """Return an immutable checkpoint handle of the current cache state."""

    @abc.abstractmethod
    def restore(self, handle: Any) -> None:
        """Restore the cache to a handle produced by :meth:`snapshot` or :meth:`fork`."""

    @abc.abstractmethod
    def fork(self, handle: Any) -> Any:
        """Return an independent copy of *handle* that can be restored later."""

    def advance(self) -> "TentativeAdvance":
        """Start a tentative advance that can be committed or aborted."""
        if getattr(self, "_advance_active", False):
            raise RuntimeError("cannot start an advance while another advance is unresolved")
        return TentativeAdvance(self)


class TentativeAdvance:
    """Context manager for a tentative cache mutation.

    Exiting cleanly commits; exiting with an exception aborts (restores the
    snapshot).  ``abort()`` / ``commit()`` can also be called explicitly.
    """

    def __init__(self, cache: CheckpointableKVCacheABC):
        self._cache = cache
        self._snapshot = cache.snapshot()
        self._settled = False
        cache._advance_active = True  # type: ignore[attr-defined]

    @property
    def settled(self) -> bool:
        return self._settled

    def commit(self) -> None:
        if self._settled:
            return
        self._settled = True
        self._snapshot = None
        self._cache._advance_active = False  # type: ignore[attr-defined]

    def abort(self) -> None:
        if self._settled:
            return
        snapshot = self._snapshot
        self._snapshot = None
        self._cache.restore(snapshot)
        self._settled = True
        self._cache._advance_active = False  # type: ignore[attr-defined]

    def __enter__(self) -> "TentativeAdvance":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        if not self._settled:
            if exc_type is not None:
                self.abort()
            else:
                self.commit()
        return False


# ENDANCHOR: CheckpointableKVCacheABC
# ─── ENDSECTION: KV Cache ABC ───────────────────────────
