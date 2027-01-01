# ─── SECTION: Prefix Cache ──────────────────────────────
"""Shared, path-keyed prefix cache for KV tensors.

A :class:`PrefixCache` stores KV blocks keyed by the exact token path that
produced them.  Blocks are shared by reference between requests (``refcount``
tracks active users) and only complete blocks are ever matched, so a hit always
lands on a token boundary of the request's own prefix.  Eviction is worth-based:
the least ``saved_prefill_tokens * hit_probability / bytes`` leaf is dropped
first, and blocks held by an active request are never evicted.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch


class PrefixCacheUnsupportedError(ValueError):
    """Raised when PrefixCache is used with layers it cannot cache (non-full attention)."""


def _chain_hash(parent_key: str, block: tuple[int, ...]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(parent_key.encode("ascii"))
    h.update(struct.pack(f">{len(block)}q", *block))
    return h.hexdigest()


# ANCHOR: PrefixBlock
@dataclass
class PrefixBlock:
    """One stored block of a token prefix plus its per-layer KV tensors."""

    block_id: str
    tokens: tuple[int, ...]
    parent: PrefixBlock | None
    children: dict[str, PrefixBlock] = field(default_factory=dict)
    kv: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    nbytes: int = 0
    hits: int = 0
    refcount: int = 0
    created: int = 0


# ENDANCHOR: PrefixBlock


@dataclass
class PrefixHandle:
    """An acquired (pinned) prefix match.  Call :meth:`PrefixCache.release` when done."""

    blocks: list[PrefixBlock]
    matched_tokens: int
    released: bool = False


class PrefixCache:
    """Path-keyed, reference-counted cache of complete KV blocks."""

    def __init__(self, block_size: int = 16, max_blocks: int = 128):
        if block_size <= 0:
            raise ValueError("block_size must be > 0")
        if max_blocks < 0:
            raise ValueError("max_blocks must be >= 0")
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._root = PrefixBlock(block_id="", tokens=(), parent=None)
        self._count = 0
        self._next_created = 0
        self.lookups = 0
        self.hits = 0
        self.saved_tokens = 0
        self.evictions = 0

    # ── helpers ───────────────────────────────────────────
    def _iter_blocks(self) -> list[PrefixBlock]:
        out: list[PrefixBlock] = []
        stack = list(self._root.children.values())
        while stack:
            node = stack.pop()
            out.append(node)
            stack.extend(node.children.values())
        return out

    def _block_bytes(self, kv: Mapping[int, Mapping[str, torch.Tensor]]) -> int:
        total = 0
        for layer_kv in kv.values():
            for tensor in layer_kv.values():
                if tensor is not None:
                    total += tensor.numel() * tensor.element_size()
        return total

    def _worth_per_byte(self, node: PrefixBlock) -> float:
        # Probability a lookup adopts this block, Laplace-smoothed.
        hit_prob = (node.hits + 1) / (self.lookups + 2)
        worth = len(node.tokens) * hit_prob
        return worth / max(1, node.nbytes)

    def _enforce_capacity(self) -> None:
        while self._count > self.max_blocks:
            leaves = [b for b in self._iter_blocks() if not b.children and b.refcount == 0]
            if not leaves:
                return  # every remaining block is in active use
            victim = min(leaves, key=lambda b: (self._worth_per_byte(b), b.created))
            assert victim.parent is not None
            victim.parent.children.pop(victim.block_id, None)
            self._count -= 1
            self.evictions += 1

    # ── public API ────────────────────────────────────────
    def acquire(self, token_ids: Sequence[int], max_tokens: int | None = None) -> PrefixHandle:
        """Find and pin the longest complete-block prefix of *token_ids*.

        If *max_tokens* is given, only complete blocks wholly inside that limit
        are considered.  The returned handle must be released with
        :meth:`release`.
        """
        tokens = [int(t) for t in token_ids]
        limit = len(tokens) if max_tokens is None else min(len(tokens), max_tokens)
        max_blocks = limit // self.block_size
        self.lookups += 1

        node = self._root
        matched: list[PrefixBlock] = []
        for bi in range(max_blocks):
            block = tuple(tokens[bi * self.block_size : (bi + 1) * self.block_size])
            block_id = _chain_hash(node.block_id, block)
            child = node.children.get(block_id)
            if child is None:
                break
            node = child
            matched.append(node)

        if matched:
            self.hits += 1
            for b in matched:
                b.hits += 1
                b.refcount += 1
        matched_tokens = len(matched) * self.block_size
        self.saved_tokens += matched_tokens
        return PrefixHandle(blocks=matched, matched_tokens=matched_tokens)

    def release(self, handle: PrefixHandle) -> None:
        """Unpin the blocks held by *handle* (idempotent)."""
        if handle.released:
            return
        for b in handle.blocks:
            b.refcount = max(0, b.refcount - 1)
        handle.released = True

    def gather(self, handle: PrefixHandle) -> dict[int, dict[str, torch.Tensor]]:
        """Assemble the matched prefix into dense per-layer KV tensors."""
        if not handle.blocks:
            return {}
        layers: set[int] = set()
        for b in handle.blocks:
            layers.update(b.kv.keys())
        out: dict[int, dict[str, torch.Tensor]] = {}
        for layer_idx in sorted(layers):
            k = torch.cat([b.kv[layer_idx]["k"] for b in handle.blocks], dim=-2)
            v = torch.cat([b.kv[layer_idx]["v"] for b in handle.blocks], dim=-2)
            out[layer_idx] = {"k": k, "v": v}
        return out

    def commit(self, token_ids: Sequence[int], kv_cache: Mapping[int, Mapping[str, Any]]) -> int:
        """Store complete blocks of *token_ids* from *kv_cache*.

        *kv_cache* maps layer index to ``{"k": tensor, "v": tensor}`` where the
        sequence dimension is ``-2``.  Existing blocks are shared untouched;
        only new blocks are sliced and cloned.  Returns the number of new blocks.
        """
        tokens = [int(t) for t in token_ids]
        if not tokens or not kv_cache:
            return 0
        first_layer = next(iter(kv_cache.values()))
        k0 = first_layer.get("k")
        if k0 is None:
            return 0
        available = int(k0.shape[-2])
        n_blocks = min(len(tokens), available) // self.block_size
        if n_blocks == 0:
            return 0

        node = self._root
        created = 0
        for bi in range(n_blocks):
            start = bi * self.block_size
            end = start + self.block_size
            block = tuple(tokens[start:end])
            block_id = _chain_hash(node.block_id, block)
            child = node.children.get(block_id)
            if child is not None:
                node = child
                continue
            kv: dict[int, dict[str, torch.Tensor]] = {}
            for layer_idx, layer in kv_cache.items():
                k = layer.get("k")
                v = layer.get("v")
                if k is None or v is None or k.shape[-2] < end or v.shape[-2] < end:
                    continue
                kv[int(layer_idx)] = {
                    "k": k[..., start:end, :].clone(),
                    "v": v[..., start:end, :].clone(),
                }
            if not kv:
                continue
            child = PrefixBlock(
                block_id=block_id,
                tokens=block,
                parent=node,
                kv=kv,
                nbytes=self._block_bytes(kv),
                created=self._next_created,
            )
            self._next_created += 1
            node.children[block_id] = child
            node = child
            self._count += 1
            created += 1

        if created:
            self._enforce_capacity()
        return created

    def evict(self) -> int:
        """Force one worth-based eviction pass.  Returns blocks evicted."""
        before = self.evictions
        self._enforce_capacity()
        # Also drop unpinned leaves below the bound?  Capacity is a hard upper
        # bound; eviction only happens when over capacity.
        return self.evictions - before

    def block_count(self) -> int:
        return self._count

    def total_bytes(self) -> int:
        return sum(b.nbytes for b in self._iter_blocks())

    def stats(self) -> dict[str, float | int]:
        blocks = self._iter_blocks()
        return {
            "blocks": self._count,
            "bytes": sum(b.nbytes for b in blocks),
            "pinned_blocks": sum(1 for b in blocks if b.refcount > 0),
            "lookups": self.lookups,
            "hits": self.hits,
            "hit_rate": (self.hits / self.lookups) if self.lookups else 0.0,
            "saved_tokens": self.saved_tokens,
            "evictions": self.evictions,
            "max_blocks": self.max_blocks,
        }


# ─── ENDSECTION: Prefix Cache ───────────────────────────
