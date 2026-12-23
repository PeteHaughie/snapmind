# ADR 009: Speculative Drafter Extension Point

## Status

Proposed

## Context

snapmind has pluggable samplers but no abstraction for speculative decoding
drafters.  A speculative drafter is not a sampler: it proposes candidate
continuations (or features used by the target output head) that the target
model verifies in one forward pass.  Online drafters such as Just-in-Time (JIT)
speculative decoding (arXiv:2612.35758) also need calibration/update hooks
driven by target verification transitions, and online training-free drafters
do not fit the `SamplerABC` or `KVCacheABC` contracts.

## Decision

Add a `DRAFTER` registry and `DrafterABC` in `snapmind/speculative/base.py`:

- `predict_features(parent_features, token_id) -> next_features`
- `update(accepted_pairs, rejected_pairs)`
- `reset()`

Drafters register by string key and are dispatched via `DRAFTER.create(...)`.
The first implementation is `JITDrafter` (`"jit_kernel"`, in
`snapmind/speculative/kernel_ridge.py`) with `JITDrafterConfig` in
`snapmind/core/config.py`.  Model-facing chain drafting/verification helpers
live in `snapmind/speculative/engine.py` and use forward pre-hooks on
`model.lm_head` to capture target hidden features; no model classes are
imported by the speculative package.

Multi-token suffix verification also adds `create_suffix_causal_mask` in
`snapmind/layers/attention/sdpa.py` and uses it in GPT-2, Llama, and Mistral
blocks when a multi-token suffix is evaluated against a non-empty KV cache.

## Consequences

- Online, offline, and training-free drafters share one registry key space.
- `GenerateEngine` remains unchanged; speculative generation is presently an
  experimental helper (`speculative_generate_tokens`), not the default path.
- JIT stores the target embedding table for token scaling; this is an
  intentional memory trade-off documented in the experiment notes.

## References

- `docs/experiments/just-in-time-speculative/README.md`
- Paper: https://arxiv.org/abs/2612.35758
- ADR 001: Registry Pattern
- ADR 003: PyTorch-Only Backend
