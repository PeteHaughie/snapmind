# Prefix Cache

## Reference

- Magnitude engine: `inference/engine/scheduler/src/prefix_cache.rs`,
  `inference/docs/engine/scheduling.md` (inspected at commit `d80e275`, 2026-12-22)
- Research note: [`docs/research/magnitude.md`](../../research/magnitude.md) — Idea 1
- ADR: [`docs/adr/013-prefix-cache-shared-state.md`](../../adr/013-prefix-cache-shared-state.md)

## Goal

Avoid recomputing KV for prompt prefixes that a previous request already processed (shared system
prompts, repeated prompts, multi-turn chats), using a shared, path-keyed block store that does not
change the existing `KVCacheABC` contract.

## Implementation

- `snapmind/kv_cache/prefix.py`: `PrefixCache` with `acquire`/`release`/`gather`/`commit`/`evict`.
  Blocks are chain-hashed over the exact token path; only complete blocks match; blocks are shared
  by reference and reference-counted; eviction drops the lowest-worth unpinned leaf first
  (`saved_tokens × hit_probability / bytes`), never a pinned block.
- `snapmind/engine/generate.py`: optional `prefix_cache=` on `GenerateEngine`. Adopts the matched
  prefix KV, prefills the remaining suffix in one masked pass (`create_suffix_causal_mask`), commits
  complete prompt blocks, then generates as before. At least one suffix token is always kept so the
  model produces next-token logits.
- Tests: `snapmind/tests/kv_cache/test_prefix.py` (boundaries, sharing, eviction, Hypothesis
  properties) and `snapmind/tests/engine/test_generate_prefix.py` (greedy equivalence).

## Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Integration point | Optional `PrefixCache` layer, not a new `KVCacheABC` plugin | Works with existing dense caches without breaking plugins |
| Match granularity | Complete `block_size` blocks only | A hit always lands on an exact token boundary |
| Sharing | Reference-shared `PrefixBlock` objects with `refcount` | No per-request copies; pinned blocks immune to eviction |
| Eviction | Leaf-only, min worth-per-byte, skip pinned | Avoids orphans; memory savings priced by expected prefill saved |
| Suffix prefill | Single masked multi-token pass (`create_suffix_causal_mask`) | Cached prefix visible, causal within suffix; avoids per-token decode cost |
| Exact-repeat handling | Cap match to leave ≥ 1 suffix token | Need logits at the last prompt position to sample |

## Results

Measured on GPT-2 124M random bf16 weights, CPU, `HFTokenizer(model_name="gpt2")`, base prompt
204 tokens, `block_size=16`, `max_blocks=64`, `max_tokens=0` (prefill + first-token sample only),
median of 5 runs after 2 warmups (suffix-mask batching update).

| Experiment | Before | After |
|---|---|---|
| Repeated prompt prefill latency (ms) | 360.5 (uncached) | 34.4 (192-token prefix reused; 12-token suffix batched) |
| Near-exact repeated prompt prefill latency (ms) | 360.5 (uncached) | 17.0 (208-token prefix reused; 2-token suffix; median; first run 44.0 adds block 13) |
| Prompt tokens prefilled (repeated 204-token prompt) | 204 | 12 |
| Greedy token mismatches vs uncached (tiny GPT-2, test suite) | 0 | 0 |

See [`results.tsv`](results.tsv) for conditions per row.

## What this does not show

- Only greedy equivalence was checked in tests; sampling with temperature uses the same KV state
  but was not statistically compared.
- `PagedKVCache` block tables are not yet shared with the prefix cache; measurements used the
  default dense `NaiveKVCache` path.
- No eviction benchmark yet: eviction correctness is unit-tested, but hit-rate/throughput under
  memory pressure was not measured.

## Status

experimental
