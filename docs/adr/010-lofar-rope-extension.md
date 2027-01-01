# ADR 010: LoFaR Band-Aware Attention Scoring Extension

## Status

Proposed

## Context

snapmind's `Pe` registry supports RoPE through `apply_to_qk`, which rotates Q/K
once and then relies on a plain dot product. LoFaR (arXiv:2612.50938) cannot be
expressed as a single Q/K rotation: near-field pairs use all RoPE bands at
their true distance, while far-field pairs use only low-frequency bands held
at a fixed distance, sink keys keep high/mid bands at true distance, and far
non-sink logits are rescaled around a per-query sink pivot. The encoding is
therefore pair-dependent and requires attention-layer participation.

## Decision

Add `LoFARPositionalEncoding` (`PE` key `"lofar"`) in
`snapmind/layers/positional/lofar.py` with:

- `uses_custom_attention_scores = True`
- `compute_attention_scores(q, k, query_positions, key_positions) -> logits`

`GroupedQueryAttention` checks this flag: it keeps Q/K unrotated, stores raw
keys in the KV cache, derives query/key positions (including appended cache
positions), and calls the custom scorer instead of `apply_to_qk` + dot
product. `ModelConfig` gains a nested `lofar_config: LoFARConfig` (with
`from_dict` conversion), and Llama/Mistral select `LoFARPositionalEncoding`
when `pe_type="lofar"`.

## Consequences

- LoFaR is selectable via `ModelConfig(pe_type="lofar", lofar_config=...)`
  and via `PE.create("lofar", ...)`.
- The custom path caches unrotated keys and assumes contiguous cached
  positions starting at 0; sliding-window eviction/prefix-cache offsets are
  not handled by this experimental integration.
- Dedicated FlashAttention-style split near/far kernels and reduced-band key
  storage are not implemented; this is a pure-PyTorch reference scorer.

## References

- `docs/experiments/lofar-rope-extension/README.md`
- Paper: https://arxiv.org/abs/2612.50938
- ADR 001: Registry Pattern
- ADR 003: PyTorch-Only Backend
