# Speculative Decoding

## Reference

- Magnitude engine: `inference/docs/engine/generation.md`,
  `inference/engine/generation/src/method.rs`, `acceptance.rs` (inspected at commit `d80e275`)
- Research note: [`docs/research/magnitude.md`](../../research/magnitude.md) — Idea 3
- ADR: [`docs/adr/016-greedy-speculative-decoding.md`](../../adr/016-greedy-speculative-decoding.md)

## Goal

Add a speculative decoding seam — draft provider plugin, one acceptance rule, tentative
verification over a checkpointable KV cache — while guaranteeing greedy equivalence with standard
decoding first and measuring speed only after correctness.

## Implementation

- `SpeculatorABC` + `SPECULATOR` registry; `ModelSpeculator` (`"model"`) drafts greedily with a
  fresh dense cache per call.
- `accept_prefix(proposal, target_ids, stop_token_ids)` is the single acceptance rule and rejects
  stop tokens.
- `GenerateEngine(..., speculator=..., speculative_tokens=k)` runs greedy-only speculative
  decoding on `NaiveKVCache`; verification is a single causally masked forward batch inside
  `cache.advance()`. All-accepted commits; partial rejection aborts, replays accepted tokens, and
  emits the target replacement.
- Attention blocks gained suffix causal masks so cached-prefix multi-token forwards (verification
  and prefix-cache suffix prefill) are causally correct.

## Results

| Experiment | Before | After | Conditions |
|---|---|---|---|
| Greedy token mismatches vs baseline (perfect/wrong/mixed/empty draft, prefix cache) | 0 | 0 | tiny GPT-2 tests |
| Acceptance rule invariants | n/a | pass | Hypothesis, 50 examples |
| Model forward calls for 8 tokens (same model as drafter, k=3) | 9 | 11 | tiny GPT-2, includes 6 draft-model calls; no speed claim |

## What this does not show

- No throughput or latency speedup was measured or claimed. In pure Python the verification pass,
  replay on partial rejection, and `ModelSpeculator` recomputing the draft context can cost more
  than plain decoding; a smaller/real draft model and benchmark are required before any speed
  claim.
- Stochastic speculative sampling (rejection sampling preserving target distribution) is not
  implemented; only greedy exact-match acceptance.
- `PagedKVCache` and tiered caches are not supported because their `layer_dicts()` are dense
  copies, not live rollback-capable state.

## Status

experimental
