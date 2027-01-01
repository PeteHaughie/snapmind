# Research Notes

One file per external project, written from primary sources only (source tree, docs, manifests),
ending in ranked, concrete things SnapMind could borrow and explicit things not to copy.

## Convention

- Cite the inspected commit and the primary files/URLs for every claim.
- Record the observed licence (SPDX id, or "none observed") and how it was checked; do not
  adapt code from a repo with no licence file — public without a licence is all rights reserved.
- State what was checked and turned out not to exist; mark uncertainty explicitly.
- Tie each idea to actual SnapMind files/features, with an adaptation sketch and risks.
- Keep the note concise; follow up with an ADR or experiment when an idea is adopted.

## Index

| Project | Note | Snapshot | Top takeaway |
|---|---|---|---|
| [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude) | [magnitude.md](magnitude.md) | `d80e275` (2026-12-22) | Rust local inference engine: path-keyed prefix cache, tentative state advances, speculative decoding seam, measurement discipline |
| [NVIDIA Nemotron Labs Dory2.0 4B](https://research.nvidia.com/labs/nemotron/dory2.0/) | [dory2.md](dory2.md) | `d6a003a` / `f022d0a` / `a08b6fd` (2026-12-22); arXiv `2610.12582v1` (2026-10-08) | Looped hybrid GDP + attention 4B: per-request loop count 1–4, loop conditioning, last-loop KV caching, same-checkpoint self-speculative decoding |
| [antirez/ds4](https://github.com/antirez/ds4) | [ds4.md](ds4.md) | `18495dc` (2026-12-30) | C/Metal/CUDA engine for few large MoE models: byte-prefix-keyed disk KV checkpoints, speculation backoff policy, runtime directional steering |
| SSD-streaming MoE engine field (8 repos) | [ssd-streaming-moe-engines.md](ssd-streaming-moe-engines.md) | GitHub API 2027-01-01; Colibri `250de8c` | Low direct fit (dense-only, pure Python); borrow Colibri's demand-frequency cache policy seam, thread count + quality fixture in benchmark provenance, licence-at-snapshot research convention |
