# ADR 010: Speculative Verifier Extension Point

## Status

Proposed

## Context

snapmind has a `DRAFTER` extension point (ADR 009) for speculative drafters,
but strict verification is a plain function (`speculative_verify`) and has no
registry abstraction. Relaxed/continuation-based verifiers such as PEND
(arXiv:2612.46503) implement a distinct policy over cached target outputs from
one verification pass; they need configuration, deterministic tests, and
optional engine wiring without changing strict speculative decoding.

## Decision

Add a `VERIFIER` registry and `VerifierABC` in `snapmind/speculative/base.py`:

- `verify(target_logits, draft_tokens, draft_probs=None, *, temperature, generator) -> VerificationResult`

`VerificationResult` carries `accepted` and `corrected_token`, compatible with
the existing strict engine loop. The first registered implementation is
`PendVerifier` (`"pend"`, `snapmind/speculative/pend.py`) configured by
`PendConfig` in `snapmind/core/config.py`. `speculative_generate_tokens` adds
optional `verifier` / `verifier_config` keyword arguments; when omitted it
keeps the existing strict verification path unchanged.

## Consequences

- Verification policies become plugin-swappable and independently testable.
- PEND is greedy-only (as in the paper); passing a positive temperature raises.
- PEND is a relaxed verifier and does not preserve the exact target sampling
  distribution; it is experimental and not the default engine verifier.

## References

- `docs/experiments/pend-concurrent-verifier/README.md`
- Paper: https://arxiv.org/abs/2612.46503
- ADR 009: Speculative Drafter Extension Point
- ADR 001: Registry Pattern
