# ADR 013: Prefix Cache as Shared, Path-Keyed State

## Status

Accepted (experimental, opt-in)

## Context

`GenerateEngine._make_kv_cache()` resets the cache at the start of every `generate()` call, and
`PagedKVCache` allocates private blocks per instance. Repeated prompts, shared system prompts, and
multi-turn chats therefore recompute the same prompt prefix on every request. `PLAN.md` listed
prefix caching for `PagedKVCache`, but no sharing mechanism existed.

Magnitude's engine (`inference/engine/scheduler/src/prefix_cache.rs`) treats cached prefixes as
shared state keyed by the input path, with exact-boundary hits, reference-shared rows, and
worth-based eviction. We adopt the idea as a small, optional layer that works with any existing
`KVCacheABC` dense cache and does not change the `store/fetch/evict/reset` contract.

## Decision

- Add `PrefixCache` in `snapmind/kv_cache/prefix.py` (not a `KVCacheABC` plugin):
  - blocks are keyed by a chain hash of the exact token path; only complete blocks
    (`block_size` tokens) are ever stored or matched;
  - `acquire(token_ids, max_tokens=None)` pins the longest matching block prefix and returns a
    `PrefixHandle`; `release(handle)` unpins (idempotent);
  - `gather(handle)` assembles dense per-layer KV tensors from shared block references;
  - `commit(token_ids, kv_cache)` stores complete blocks, cloning only newly created slices;
  - eviction removes the unpinned leaf with the lowest
    `saved_tokens * hit_probability / bytes` until at most `max_blocks` blocks remain; pinned
    blocks are never evicted;
  - `stats()` reports lookups, hits, saved tokens, blocks, bytes, and evictions.
- `GenerateEngine` accepts an optional `prefix_cache: PrefixCache`. When provided it caps the
  match so at least one suffix token remains (needed for next-token logits), adopts the matched
  prefix KV, prefills only the suffix, then commits the prompt.
- Suffix tokens are prefilled in one masked pass: blocks compute a suffix causal mask
  (cached prefix visible, causal triangle within the new suffix) via
  `create_suffix_causal_mask`, so attention remains equivalent to token-by-token decode.

## Invariants

- A prefix hit length is always a multiple of `block_size` and never exceeds the request length.
- Shared blocks are never copied per request; two handles for the same path reference the same
  `PrefixBlock` objects.
- Tokens/KV from one path can never be visible to a sequence that diverges before that block.
- A block with `refcount > 0` is never evicted; eviction removes leaves first so descendants are
  never orphaned behind a missing ancestor.
- With the same model and greedy sampling, generation with and without a prefix cache yields the
  same tokens.

## Consequences

- Prefix reuse is opt-in and works today with dense caches (`naive`, etc.).
- Evicting/committing is O(blocks); snapshots of blocks are stored per layer.
- `PagedKVCache` block tables are not yet shared with `PrefixCache`; a future change can teach
  `PagedKVCache` itself to adopt shared blocks.
- See `docs/experiments/prefix-cache/` for measurements and limitations.

## References

- Magnitude: `inference/engine/scheduler/src/prefix_cache.rs`, `inference/docs/engine/scheduling.md`
- `docs/research/magnitude.md` — Idea 1
- `snapmind/kv_cache/prefix.py`, `snapmind/engine/generate.py`
