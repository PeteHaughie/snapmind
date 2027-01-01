# Checkpointable KV Cache — Notes

- 2026-12-23: Added optional `CheckpointableKVCacheABC` (snapshot/restore/fork) and
  `advance()`/`TentativeAdvance` context manager. Implemented for `NaiveKVCache` (dict cloning)
  and `PagedKVCache` (buffer + block table + free set cloning). `KVCacheABC` unchanged.
- Guard: an unresolved advance sets `_advance_active`; `snapshot()` and nested `advance()` raise
  until commit/abort clears it.
- Next step: speculative decoding experiment on top of this contract (draft tokens, verify,
  accept prefix or abort), with a copy-on-write snapshot path for larger caches.
