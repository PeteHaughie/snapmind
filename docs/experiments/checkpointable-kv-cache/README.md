# Checkpointable KV Cache

## Reference

- Magnitude engine state docs: `inference/docs/engine/state.md`,
  `inference/engine/state/src/advance.rs`
- Research note: [`docs/research/magnitude.md`](../../research/magnitude.md) — Idea 2
- ADR: [`docs/adr/014-tentative-advances-and-checkpoints.md`](../../adr/014-tentative-advances-and-checkpoints.md)

## Goal

Allow KV caches to be snapshotted, restored, forked, and mutated tentatively (commit on success,
rollback on rejection) without changing `KVCacheABC` for existing plugins.

## Implementation

- `CheckpointableKVCacheABC` + `TentativeAdvance` in `snapmind/kv_cache/base.py`.
- `NaiveKVCache` and `PagedKVCache` inherit from it and clone state for `snapshot`/`restore`/`fork`.
- Guard rails: `snapshot()` during an unresolved advance raises `RuntimeError`; nested advances
  are rejected; abort restores length and values exactly.
- Tests: `snapmind/tests/kv_cache/test_checkpoint.py`.

## Results

| Experiment | Before | After |
|---|---|---|
| Rollback after rejected advance | not supported | passes for naive + paged (unit tests) |
| Fork isolation | not supported | passes for naive + paged |
| Snapshot capturing partial advance | n/a | rejected with `RuntimeError` |

## What this does not show

- Snapshot/restore clone full buffers; no copy-on-write memory or latency measurement yet.
- No speculative-decoding or beam-search integration yet; this is the enabling contract only.
- `PagedKVCache.layer_dicts()` still returns dense copies; checkpointing its internal storage
  does not change attention's existing dictionary-based integration.

## Status

experimental
