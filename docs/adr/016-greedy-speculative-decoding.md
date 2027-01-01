# ADR 016: Greedy Speculative Decoding Seam

## Status

Accepted (experimental, greedy + `NaiveKVCache` only)

## Context

SnapMind had no speculative decoding. The plugin seams (`SamplerABC`, `BaseModelABC`,
`KVCacheABC`) and the new checkpoint contract (`CheckpointableKVCacheABC`, ADR 014) are enough to
add a speculative method, provided multi-token verification is causally correct over an existing
KV cache. Model attention blocks previously used no mask whenever the cache was non-empty, which
made multi-token verification incorrect.

## Decision

- `snapmind/engine/speculative.py`:
  - `SpeculatorABC.propose(context_ids, count)` is the draft contract, registered via
    `SPECULATOR`; `ModelSpeculator` (`"model"`) drafts greedily with a fresh dense cache per call.
  - One acceptance rule `accept_prefix(proposal, target_ids, stop_token_ids)` accepts the leading
    proposal prefix that equals target greedy tokens and never accepts a stop token.
- Attention blocks (`transformer_block`, `llama`, `mistral`) use `create_suffix_causal_mask` /
  `create_sliding_window_suffix_mask`: cached prefix keys are visible and new suffix tokens use a
  causal triangle. This also enables one-pass suffix prefill for the prefix cache (ADR 013).
- `GenerateEngine` accepts `speculator` and `speculative_tokens` (default 4). The speculative loop
  is enabled only for `GreedySampler` on `NaiveKVCache` (live layer dicts; `PagedKVCache.layer_dicts`
  returns copies and cannot roll back model mutations). Unsupported combinations raise `ValueError`.
- Verification runs a batch of draft tokens inside `cache.advance()`. If every draft is accepted,
  the advance commits and the bonus target token is queued. Otherwise the advance aborts and the
  accepted prefix tokens are replayed to rebuild the cache before the replacement target token is
  queued. Stop tokens are never accepted; empty proposals fall back to normal target sampling.

## Invariants

- Greedy output tokens with a speculator (perfect, wrong, mixed, or empty proposals) equal the
  non-speculative baseline for the same model/tokenizer/sampler.
- A stop token is never accepted as a draft token.
- An aborted verification restores the cache to the committed prefix, and accepted tokens are
  replayed so the next step sees the exact accepted history.
- Non-greedy samplers and caches without live layer-dict rollback are rejected at construction.

## Consequences

- Correctness and abstraction are in place; pure Python has no speed guarantee. Replaying accepted
  tokens on partial rejection and recomputing draft context in `ModelSpeculator` can cost more than
  target-only decoding; benchmark only after measuring (`docs/experiments/speculative-decoding/`).
- Standard stochastic speculative sampling, batched/proper-copy-on-write draft caches, and
  `PagedKVCache` support are future work.

## References

- Magnitude: `inference/docs/engine/generation.md`, `inference/engine/generation/src/{method,acceptance}.rs`,
  `inference/docs/kernels/drafting-and-verification.md`
- `docs/research/magnitude.md` — Idea 3
- `docs/experiments/speculative-decoding/`
