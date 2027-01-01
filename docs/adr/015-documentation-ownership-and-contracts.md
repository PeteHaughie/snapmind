# ADR 015: Documentation Ownership and Module Contracts

## Status

Accepted

## Context

snapmind is designed for AI-assisted engineering: `docs/adr/` records decisions,
`docs/experiments/` logs experiments, and agent instructions live in `.agents/`. However:

- ADRs record decisions but not the invariants a change must preserve;
- experiment `results.tsv` files record before/after metrics without conditions or limits;
- external-project research had no home or citation convention;
- instructions are spread across `.agents/AGENTS.md` and `MEMORY.md` files without shared working
  principles or a check ladder.

Magnitude's inference docs (`inference/docs/overview.md`) pair ownership tables with boundary
invariants and its `AGENTS.md` prescribes the cheapest check that answers a question.

## Decision

- `docs/research/<project>.md` holds primary-source research notes on external projects, each
  ranked into concrete borrowables and a "do not copy" list; indexed in `docs/research/README.md`.
- Every new ADR includes an `## Invariants` section listing what must remain true.
- `docs/experiments/` READMEs state conditions and "what this does not show"; `results.tsv`
  gains a `conditions` column for new experiments.
- `.agents/AGENTS.md` states working principles and a cheapest-check ladder
  (read/reason → unit test → targeted test → full suite → benchmark; correctness before timing).
- Root `README.md` links to `docs/research/` and the new features.

## Invariants

- Every research claim cites a primary source (repo path, commit, or first-party URL).
- Every ADR template includes Context, Decision, Invariants, Consequences, References.
- Benchmark result files carry provenance (git SHA, dtype, device, torch version, warmup, samples,
  decode steps, timestamp) for runs created after this decision; legacy files are annotated.
- A check is only run to answer a question; no pruning or tuning without stated reason and evidence.

## Consequences

- Slightly more documentation per ADR/experiment, but decisions stay verifiable across sessions.
- No runtime or test behavior change; existing experiments are left as historical records.

## References

- `docs/research/magnitude.md` — Ideas 5 and 8
- Magnitude: `inference/docs/overview.md`, `AGENTS.md`, `inference/AGENTS.md`
