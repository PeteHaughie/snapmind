# Speculative Decoding — Notes

- 2026-12-23: Implemented `SpeculatorABC`, `ModelSpeculator`, and `accept_prefix`; wired optional
  `speculator`/`speculative_tokens` into `GenerateEngine` with `CheckpointableKVCacheABC.advance`.
- Found and fixed a correctness prerequisite during testing: with a non-empty KV cache, attention
  blocks applied no mask, so a multi-token verification batch attended bidirectionally. Added
  `create_suffix_causal_mask` (and sliding-window variant) and used it in GPT-2, Llama, and
  Mistral blocks. This also enabled one-pass prefix-cache suffix prefill (see prefix-cache notes).
- Design choices: greedy only; `NaiveKVCache` live dicts only; abort + replay accepted tokens on
  partial rejection; stop tokens never accepted; empty proposal fallback.
- Correctness tests cover perfect draft (same model), always-wrong draft, mixed draft (partial
  acceptance), empty draft, and combination with prefix cache; all match baseline greedy output.
- Next: standard speculative sampling for stochastic acceptance; separate smaller draft model
  benchmark with TTFT/decode A/B; efficient copy-on-write/rollback for `PagedKVCache`.
