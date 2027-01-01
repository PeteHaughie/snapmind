# Expert Cache Policy Prototype (demand-frequency admission + leases)

## Reference

- Research note: [`docs/research/ssd-streaming-moe-engines.md`](../../research/ssd-streaming-moe-engines.md)
  idea 1 (Colibri's `expert_store` lease contract and `qwen36_cache_policy`
  demand-frequency admission with epoch aging; inspected at Colibri `250de8c`,
  Apache-2.0).
- Plan: [`docs/plans/non-dense-models.md`](../../plans/non-dense-models.md) Phase 6
  (optional research extension; no disk streaming).

## Goal

Prototype the transferable policy parts of SSD-streaming expert engines in pure
Python without disk/NVMe I/O: a fixed-key-space demand-frequency retention
policy with epoch halving, retained history independent of resident slots,
prefetch excluded from demand accounting, lease-pinned eviction, and hit/miss/byte
stats. The "tier" is an in-memory capacity-bounded store.

## Implementation

- `snapmind/layers/moe/cache_policy.py`:
  - `DemandFrequencyPolicy`: per-key `(epoch, frequency, pending)` history;
    demand touches accumulate in `pending` and fold at epoch boundaries
    (`new = (old >> 1) + pending`); scores for other epochs shift by age (halved
    per epoch, zero after 32); non-demand touches (prefetch) only read scores;
    initial-epoch scores are zero so empty slots fill and ties bypass admission.
  - `LeasedExpertCache(capacity_bytes, age_interval)`:
    - `request(key, loader, size_bytes)` counts demand, serves hits from cache,
      loads on miss (`bytes_read += size_bytes`), admits when free space exists
      or the key's retention score strictly beats the lowest-scored unleased
      resident, and leases the entry until `release(key)`.
    - Leased entries are never evicted; prefetch is advisory, fills only free
      space, and never changes demand accounting.
    - `stats()` returns requests, hits, misses, prefetches, prefetch_hits,
      evictions, bytes_read, resident_bytes, capacity_bytes.
- Tests: `snapmind/tests/layers/moe/test_cache_policy.py`.

## Results

Deterministic in-memory workload (8 keys, 100 B each, capacity 400 B,
`age_interval=4`), skewed request sequence of 66 requests with release after
each:

| Experiment | Before | After |
|---|---|---|
| hits / requests | n/a | 47 / 66 (hit rate 0.7121) |
| misses = bytes_read / 100 | n/a | 19 (1,900 B) |
| evictions | n/a | 6 |
| resident bytes / capacity | n/a | 400 / 400 |

Unit-level properties also verified: prefetch does not advance the demand clock
or add pending demand; epoch completion halves old scores; leased entries are
never evicted; prefetch on a full cache does not evict.

## What this does not show

- No disk/NVMe, mmap, or GPU tier is involved; the store is an in-memory fake tier.
- No comparison against LRU/other policies and no performance claim; this is a
  policy prototype and a testbed for future expert caching.
- Not wired into `SparseMoE` execution; it does not offload or stream real expert
  weights.
- The epoch/aging constants are inspired by Colibri's policy but not claimed to
  reproduce its C implementation bit-for-bit.
