# Expert Cache Policy — implementation notes

- 2027-01-02: Phase 6 subset implemented.
  - History is keyed by arbitrary Python objects (expert keys can be
    `(layer, expert)` tuples); per-key history is independent of resident slots.
  - Demand touch materializes age-shifted history, increments `pending`, and
    advances the global epoch every `age_interval` demand touches.  Initial
    epoch returns frequency 0 so new keys cannot evict on ties.
  - `LeasedExpertCache.request` loads on miss via a caller loader; admission
    uses free space first, else requires `new_score > victim_score` against
    unleased residents.  `release` decrements lease; leased entries are skipped
    as eviction candidates.
  - Prefetch only touches policy with `demand=False` and admits into free space
    only (no eviction), matching the "prefetch must not evict leased slots" rule.
  - Measured deterministic workload (8 keys x 100 B, capacity 400 B,
    age_interval=4, 66 requests): 47 hits, 19 misses, 6 evictions, 1900 B read,
    hit rate 0.7121.
- Follow-ups: compare with LRU/LFU on routing traces from `RouteRecorder`,
  optional real tensor payloads, expert-store integration in a future offload
  experiment.
