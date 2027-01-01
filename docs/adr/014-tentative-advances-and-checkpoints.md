# ADR 014: Tentative Advances and Checkpointable KV Caches

## Status

Accepted (optional ABC, naive + paged implemented)

## Context

`decode_step` and `GenerateEngine` mutate KV caches in place and those mutations are never
rolled back. There is no way to branch two generations from a prefix, checkpoint a conversation, or
reject a drafted token in speculative decoding. Magnitude separates logical history from physical
storage and models an advance as tentative until committed
(`inference/docs/engine/state.md`, `inference/engine/state/src/advance.rs`).

Adding rollback methods to `KVCacheABC` would break every existing plugin and contract test, so
the capability must be optional.

## Decision

- Add `CheckpointableKVCacheABC(KVCacheABC)` in `snapmind/kv_cache/base.py` with three abstract
  methods: `snapshot() -> handle`, `restore(handle)`, `fork(handle) -> handle`.
- Add `advance()` on the ABC returning a `TentativeAdvance` context manager:
  - snapshot on entry, mark the cache as having an unresolved advance;
  - clean exit or `commit()` keeps the mutation; exception or `abort()` restores the snapshot;
  - nested advances and `snapshot()` during an unresolved advance raise `RuntimeError`.
- `NaiveKVCache` and `PagedKVCache` inherit from the new ABC and implement snapshot/restore/fork
  by cloning their state (handles are insulated from later mutations).
- `KVCacheABC` itself is unchanged; plugins that do not need rollback stay untouched.

## Invariants

- After `abort()` (or an exception inside `advance()`), visible history and length are identical
  to the snapshot.
- A checkpoint handle is immutable with respect to later cache mutations, and `fork(handle)`
  returns an independent handle.
- No snapshot can capture a partially-applied advance; the unresolved-advance guard rejects it.
- A cache remains usable after commit/abort; the advance flag is always cleared.

## Consequences

- Enables speculative decoding, beam search, prefix branching, and conversation checkpoints.
- Snapshot/restore currently clone full buffers (O(used state), not copy-on-write); acceptable
  for experimental use and small/medium contexts. Copy-on-write is future work.
- `PagedKVCache.layer_dicts()` still returns dense tensors and does not sync mutations back to
  block buffers; checkpointing its internal state is correct for its own store/fetch API.

## References

- Magnitude: `inference/docs/engine/state.md`, `inference/engine/state/src/advance.rs`,
  `inference/docs/engine/generation.md`
- `docs/research/magnitude.md` — Idea 2
