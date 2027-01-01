# ─── SECTION: Expert Cache Policy Prototype ─────────────
"""Pure-Python expert-cache policy prototype (no disk streaming).

Inspired by Colibri's expert-store policy seam
(``docs/research/ssd-streaming-moe-engines.md`` idea 1): demand-frequency
admission with epoch aging, prefetch excluded from demand accounting, leased
entries protected from eviction, and hit/miss/byte stats.  The store is an
in-memory fake tier for policy experiments and tests.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


# ANCHOR: DemandFrequencyPolicy
@dataclass
class _History:
    epoch: int = 0
    frequency: int = 0
    pending: int = 0


class DemandFrequencyPolicy:
    """Demand-frequency retention scores with epoch halving.

    A key's pending demand is folded into its frequency at epoch boundaries
    (every *age_interval* demand touches): ``new = (old >> 1) + pending``.
    Scores for other epochs shift by age (halved per epoch, zero after 32
    epochs).  Non-demand touches (prefetch) never change demand or advance the
    clock.  During the initial epoch all scores are zero so empty cache slots
    fill and equal-score ties bypass admission.
    """

    def __init__(self, age_interval: int = 64):
        if age_interval <= 0:
            raise ValueError("age_interval must be > 0")
        self.age_interval = age_interval
        self.epoch = 0
        self.references = 0
        self._history: dict[Any, _History] = {}

    def _score_entry(self, history: _History) -> int:
        age = self.epoch - history.epoch
        if age == 0:
            return history.frequency
        completed = (history.frequency >> 1) + history.pending
        if age > 32:
            return 0
        return completed >> (age - 1)

    def score(self, key: Any) -> int:
        history = self._history.get(key)
        if history is None:
            return 0
        return self._score_entry(history)

    def _materialize(self, key: Any) -> _History:
        history = self._history.get(key)
        if history is None:
            history = _History(epoch=self.epoch, frequency=0, pending=0)
            self._history[key] = history
        elif history.epoch != self.epoch:
            history.frequency = self._score_entry(history)
            history.pending = 0
            history.epoch = self.epoch
        return history

    def touch(self, key: Any, demand: bool = True) -> int:
        """Record a request for *key* and return its completed-epoch score."""
        if not demand:
            return self.score(key)
        history = self._materialize(key)
        history.pending += 1
        self.references += 1
        if self.references >= self.age_interval:
            self.references = 0
            self.epoch += 1
        return self.score(key)


# ENDANCHOR: DemandFrequencyPolicy


@dataclass
class _CacheEntry:
    key: Any
    payload: Any
    size_bytes: int


# ANCHOR: LeasedExpertCache
class LeasedExpertCache:
    """Capacity-bounded in-memory expert cache using :class:`DemandFrequencyPolicy`.

    ``request(key, loader, size_bytes)`` counts demand, returns the payload
    (from cache on a hit or via *loader* on a miss), admits the payload when
    the policy allows, and leases the entry so eviction cannot touch it until
    ``release(key)``.  ``prefetch`` is advisory, only fills free space, and
    never counts as demand.
    """

    def __init__(self, capacity_bytes: int, age_interval: int = 64):
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be > 0")
        self.capacity_bytes = capacity_bytes
        self.policy = DemandFrequencyPolicy(age_interval)
        self._entries: dict[Any, _CacheEntry] = {}
        self._leases: dict[Any, int] = {}
        self._requests = 0
        self._hits = 0
        self._misses = 0
        self._prefetches = 0
        self._prefetch_hits = 0
        self._evictions = 0
        self._bytes_read = 0

    def is_resident(self, key: Any) -> bool:
        return key in self._entries

    def is_leased(self, key: Any) -> bool:
        return self._leases.get(key, 0) > 0

    def _resident_bytes(self) -> int:
        return sum(entry.size_bytes for entry in self._entries.values())

    def _try_admit(self, key: Any, payload: Any, size_bytes: int) -> bool:
        if size_bytes > self.capacity_bytes:
            return False
        if key in self._entries:
            return True
        free = self.capacity_bytes - self._resident_bytes()
        if free >= size_bytes:
            self._entries[key] = _CacheEntry(key, payload, size_bytes)
            return True
        new_score = self.policy.score(key)
        while free < size_bytes:
            candidates = [
                (self.policy.score(k), order, k)
                for order, k in enumerate(self._entries)
                if k != key and not self.is_leased(k)
            ]
            if not candidates:
                return False
            victim_score, _, victim = min(candidates)
            if new_score <= victim_score:
                return False
            del self._entries[victim]
            self._evictions += 1
            free = self.capacity_bytes - self._resident_bytes()
        self._entries[key] = _CacheEntry(key, payload, size_bytes)
        return True

    def request(
        self,
        key: Any,
        loader: Callable[[Any], Any] | None = None,
        size_bytes: int = 0,
    ) -> Any:
        self._requests += 1
        if key in self._entries:
            self.policy.touch(key, demand=True)
            self._hits += 1
            self._leases[key] = self._leases.get(key, 0) + 1
            return self._entries[key].payload
        self._misses += 1
        self.policy.touch(key, demand=True)
        if loader is None:
            return None
        payload = loader(key)
        self._bytes_read += size_bytes
        if self._try_admit(key, payload, size_bytes):
            self._leases[key] = self._leases.get(key, 0) + 1
        return payload

    def prefetch(
        self,
        key: Any,
        loader: Callable[[Any], Any] | None = None,
        size_bytes: int = 0,
    ) -> bool:
        self._prefetches += 1
        if key in self._entries:
            self.policy.touch(key, demand=False)
            self._prefetch_hits += 1
            return True
        self.policy.touch(key, demand=False)
        free = self.capacity_bytes - self._resident_bytes()
        if loader is None or free < size_bytes or size_bytes > self.capacity_bytes:
            return False
        payload = loader(key)
        self._bytes_read += size_bytes
        self._entries[key] = _CacheEntry(key, payload, size_bytes)
        return True

    def release(self, key: Any) -> None:
        count = self._leases.get(key, 0)
        if count <= 1:
            self._leases.pop(key, None)
        else:
            self._leases[key] = count - 1

    def stats(self) -> dict[str, int]:
        return {
            "requests": self._requests,
            "hits": self._hits,
            "misses": self._misses,
            "prefetches": self._prefetches,
            "prefetch_hits": self._prefetch_hits,
            "evictions": self._evictions,
            "bytes_read": self._bytes_read,
            "resident_bytes": self._resident_bytes(),
            "capacity_bytes": self.capacity_bytes,
        }


# ENDANCHOR: LeasedExpertCache
# ─── ENDSECTION: Expert Cache Policy Prototype ──────────
