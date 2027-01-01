# Prefix Cache — Notes

- 2026-12-23: Implemented `PrefixCache` with chain-hashed complete blocks, refcounted sharing,
  leaf-first worth-based eviction, and stats.
- Engine integration: `GenerateEngine(..., prefix_cache=PrefixCache(...))`. Match is capped at
  `floor((len(prompt)-1)/block_size)*block_size` so one suffix token always runs and produces
  logits. Matched KV is loaded into the request's layer dicts; suffix is forwarded token-by-token
  with absolute position ids; complete prompt blocks are committed after prefill and the handle is
  released in a `finally`.
- Correctness tests compare greedy output of cached vs uncached engine on shared-prefix prompts;
  all matched. Hypothesis properties check block alignment, no token leakage, and reference
  sharing.
- Measurement notes (first pass, token-by-token suffix): cold repeat 361.8 ms vs warm 160.6 ms
  (192/204 tokens reused, 12-token suffix at ~13 ms/token). Once a 208-token prefix was cached
  (13th block), the next run with 2 suffix tokens took 28.4 ms.
- Follow-up 2026-12-23: added `create_suffix_causal_mask` to model attention blocks so cached
  prefixes and multi-token suffixes are causally correct in one forward pass. `_prefill_suffix`
  now batches the suffix. Re-measured: cold repeat 360.5 ms vs warm 34.4 ms (12-token suffix
  batched); near-exact longer prompt median 17.0 ms (first run 44.0 ms as it adds the 13th block).
  The same mask also makes speculative verification a single causal batch.
- Next ideas: block-sharing directly inside `PagedKVCache`; benchmark hit-rate under eviction
  pressure and with the OpenAI server's repeated system prompts.
