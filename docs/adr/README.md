# Architecture Decision Records

This directory documents every significant architectural decision for snapmind.

## Index

| # | Title | Status |
|---|---|---|---|
| 001 | [Registry Pattern for Component Dispatch](001-use-registry-pattern.md) | Accepted |
| 002 | [Per-File Model Architecture Definitions](002-per-file-model-architectures.md) | Accepted |
| 003 | [PyTorch-Only Backend](003-pytorch-only-backend.md) | Accepted |
| 004 | [AI-Friendly Source Annotations](004-ai-friendly-annotations.md) | Accepted |
| 005 | [Engine Pipeline Design](005-engine-pipeline.md) | Accepted |
| 006 | [Llama Model Implementation](006-llama-model-implementation.md) | Accepted |
| 007 | [Registry-Native OpenAI API Server](007-openai-api-server.md) | Proposed |
| 008 | [KV Codec Extension Point](008-kv-codec-extension-point.md) | Proposed |
| 009 | [Speculative Drafter Extension Point](009-speculative-drafter-extension.md) | Proposed |
| 010 | [Speculative Verifier Extension Point](010-speculative-verifier-extension.md) | Proposed |
| 011 | [Sparse KV-Index Extension Point](011-sieve-kv-index-extension.md) | Proposed |
| 012 | [LoFaR Band-Aware Attention Scoring Extension](012-lofar-rope-extension.md) | Proposed |

## Template

New ADRs follow the MADR format:

```markdown
# ADR NNN: Title

## Status

Proposed | Accepted | Deprecated | Superseded by ADR NNN

## Context

Why this decision is needed, what constraints apply, alternatives considered.

## Decision

What was decided and why.

## Consequences

What this means for the codebase — trade-offs, follow-up work, migration needs.

## References

Links to relevant discussions, PRs, papers, or other ADRs.
```
