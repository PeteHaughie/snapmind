# SSD-streaming MoE engine field (8 projects) — findings for SnapMind

> **Convention.** One Markdown file per external project or field, written from primary sources
> only, ending in ranked, concrete things SnapMind could borrow and explicit things not to copy.
>
> Inspected 2027-01-01. Primary sources: GitHub REST API metadata and latest-commit endpoints
> for the eight repos below; Colibri `README.md`, `c/expert_store.h`,
> `c/qwen36_cache_policy.h`, `c/qwen36_tier.h` at `250de8c`; Pulsar `LICENSE` at `18f9900`;
> Rabbit `license` endpoint at `5cd932a`. The InsiderLLM survey
> (<https://insiderllm.com/guides/ssd-streaming-moe-engines/>, 2026-08-01, updated 2026-08-25)
> was used only to find the projects and claims to verify — all numbers and states below were
> re-checked against the repos. Nothing was built or benchmarked. Only Colibri's headers were
> read in depth; Flash-MoE, TurboFieldfare, hypura and neutronstar sources were not inspected.
>
> **What was not available:** no Python inference API in any of the eight projects (all are
> C / Rust / Swift native apps with CUDA, Metal, Vulkan or AMX kernels); no plugin or registry
> extension mechanism; no MoE layer or expert code in SnapMind (`grep -ri moe|expert snapmind/`
> finds nothing; SnapMind is dense-only, ADR 003).

## TL;DR

- **Direct fit today: low.** SnapMind has no MoE model and is pure Python/PyTorch by ADR 003.
  None of these engines is usable as a dependency, and none of their compiled streaming stacks
  is worth importing.
- **Worth examining, ranked:**
  1. **Colibri's cache-policy seam** (Apache-2.0): demand-frequency admission with epoch aging,
     prefetch excluded from demand accounting, lease-protected eviction, and hit/miss/byte stats
     (`c/expert_store.h`, `c/qwen36_cache_policy.h`). A pure-Python policy experiment against
     SnapMind's `PrefixCache` / `TieredPagedKVCache` eviction is the only idea here that maps to
     an existing SnapMind component.
  2. **Benchmark provenance and quality gating:** record CPU thread count alongside the existing
     provenance columns (the survey's own measurement shows thread oversubscription halved
     throughput on bandwidth-bound work), and pair any speed row with a small output-quality
     fixture — the survey's cautionary case (Flash-MoE's headline 5.74 tok/s was a 2-bit config
     that broke JSON tool calling) is exactly "bare numbers travel, caveats do not".
  3. **Research hygiene — record the licence at the snapshot.** Three of eight repos shipped no
     licence file at the article's snapshot (a fourth, Rabbit, added Apache-2.0 since; same
     folder's `rabbit` note in the article is already stale). SnapMind's research convention
     requires commit + sources but not licence.
  4. **Memory-hierarchy rule for `snapmind plan` if MoE/offload ever arrives:** experts in RAM
     are bandwidth-bound (more RAM capacity buys ~nothing; 2× RAM ≠ 2× throughput), experts
     streamed from disk are capacity-bound (RAM is the cache in front of the disk). Not actionable
     until SnapMind has MoE weight offload.
  5. **Confirming reference, no change:** Colibri ships a separate C engine per model
     (e.g. `qwen36`, `kimi_k3`, `olmoe`, `glm52`) for contributor parallelism; SnapMind's
     per-file model registry (ADR 002) makes the opposite trade for a research framework.

## 1. State of the field, re-verified 2027-01-01

The survey's table was checked 2026-08-01. GitHub API re-check on 2027-01-01 shows several
differences, so treat the article's licensing/state table as stale:

| Project | Licence (observed) | Last push | Stars | State / note |
|---|---|---|---|---|
| [JustVugg/colibri](https://github.com/JustVugg/colibri) | Apache-2.0 | 2027-01-01 | 58.2k | Live. GitHub description now states explicit tiers: hot experts on GPU (CUDA/Vulkan), warm in RAM, cold streamed from NVMe. Tree at `250de8c` has per-model engines plus shared `expert_store` / tier / cache-policy headers. |
| [antirez/ds4](https://github.com/antirez/ds4) | MIT | 2026-12-30 | 25.5k | Live; already covered in [ds4.md](ds4.md) (`18495dc`, same commit). |
| [danveloper/flash-moe](https://github.com/danveloper/flash-moe) | **none** | 2026-03-19 | 4.6k | Abandoned, unlicensed (as the article says; unchanged). |
| [drumih/turbo-fieldfare](https://github.com/drumih/turbo-fieldfare) | Apache-2.0 | 2026-12-27 | 7.5k | Live, solo author; Gemma 4 26B-A4B. Not source-inspected. |
| [t8/hypura](https://github.com/t8/hypura) | **none** | 2026-10-03 | 673 | **Not stale** — commits resumed after the article (last was April). Still unlicensed and no licence block added. |
| [ferrumox/rabbit](https://github.com/ferrumox/rabbit) | **Apache-2.0** | 2026-08-14 | 195 | **Licence added after the article** (API `license` = Apache-2.0 at `5cd932a`). |
| [giannisanni/pulsar](https://github.com/giannisanni/pulsar) | MIT | 2026-09-01 | 246 | Live. API reports `NOASSERTION` only because `LICENSE` carries third-party MIT notices for kernels derived from ds4/ggml (`LICENSE` at `18f9900` is MIT). |
| [giannisanni/neutronstar](https://github.com/giannisanni/neutronstar) | MIT | 2026-07-12 | 39 | Superseded by pulsar (unchanged). |

## 2. Ideas worth examining (ranked)

### 1. Colibri's cache-policy seam — **Medium value, the only idea touching an existing SnapMind component**

**What Colibri does** (headers at `250de8c`):

- `c/expert_store.h` — a tiny vtable: `lookup` / `release` / `prefetch` / `stats` / `destroy`.
  Key is `(layer, expert)`. Contract details worth stealing: `lookup` returns a *lease*
  (`release` exactly once, view is non-shareable, `release` on a cleared view is a no-op);
  `prefetch` is advisory, holds no lease, and **must not evict a slot with an active lease**;
  `destroy` requires zero active leases. `ColiExpertStoreStats` reports `requests`, `hits`,
  `misses`, `prefetched`, `prefetch_hits`, `bytes_read`, `resident_bytes`, `capacity_bytes`.
- `c/qwen36_cache_policy.h` — admission/eviction policy decoupled from storage and lease
  lifetimes. Per-key history is fixed at model key count and independent of resident slots.
  Demand references accumulate in `pending`; at epoch completion old evidence halves and the
  epoch's demands are added (`completed = (frequency >> 1) + pending`); age > 32 epochs scores 0;
  the score returned is the *completed-epoch* retention score (the current reference is not
  counted, so a scan miss cannot win a boundary tie). **Prefetch touches never increment
  demand or advance the demand clock.** In the initial epoch all scores are zero: empty slots
  fill, ties bypass admission.
- `c/qwen36_tier.h` — optional VRAM tier on top: hot experts promoted by routing heat with
  LFRU + hysteresis, warm-start ordering from a persisted heat table, background uploads that
  never block decode, CPU fallback on a VRAM miss.

**Why SnapMind.** `snapmind/kv_cache/prefix.py` evicts by `saved_prefill_tokens * hit_probability
/ bytes` where `hit_probability = (hits+1)/(lookups+2)` — global, undecayed, and there is no
notion of speculative touches that shouldn't buy admission. `snapmind/kv_cache/tiered.py` picks
hot chunks by recency of chunk id with sink + tail pinning — pinning is the same protection as
Colibri's lease, but there is no per-entry demand history, decay, or hysteresis. Both expose
stats (`PrefixCache.stats()`, `TieredPagedKVCache.stats()`), so a policy swap would be
measurable with the existing hash-locked corpus.

**Adaptation sketch.** Add an opt-in eviction/admission policy experiment on `PrefixCache`
(policy object injected into the cache, default unchanged): per-block demand count with epoch
halving decay, prefetch/lookahead-style touches excluded from demand, in-use blocks pinned
(already the case with active requests). Measure hit rate and saved prefill tokens with
`scripts/benchmark.py ab` on repeated prompt mixes. Keep it `docs/experiments/` first; no core
change unless it beats the worth-based rule on the corpus.

**Risks.** SnapMind has no prefetch path today, and benchmarks use synthetic corpus entries on
random-weight models where locality is artificial; the policy only pays off with skewed,
repeated prefix traffic. Colibri's implementation is model-specific and fast-moving (tree had
3,256 files) — borrow the policy shape, not the code or its stats plumbing.

### 2. Benchmark provenance: CPU thread count and a speed/quality pairing — **Low cost, concrete**

**What the survey reports.** On a bandwidth-bound CPU-offload run (llama.cpp `--n-cpu-moe`),
`-t 12` vs `-t 8` dropped throughput from 32.62 to 16.46 tok/s — using every SMT sibling on a
bandwidth-bound job halves it. Separately, Flash-MoE's widely quoted 5.74 tok/s was the 2-bit
config, which the author's results file flags as emitting `\\name\\` instead of `"name"` in
JSON and breaking tool calling; production 4-bit was 4.36.

**Why SnapMind.** `scripts/benchmark.py` provenance records `dtype`, `device`,
`torch_version`, `git_sha`, `warmup`, `samples`, `decode_steps`, `timestamp` — not
`torch.get_num_threads()` / `torch.get_num_interop_threads()`, and the A/B harness compares
runs across refs on one host with the same omission. A CPU row at different thread counts is
not comparable, exactly as the article warns about different rigs. And SnapMind's speed rows
carry no output-quality row; a sampler/KV/attention change could report a faster number while
degrading JSON/tool-call-style output.

**Adaptation sketch.** (a) Add thread counts to the `provenance` dict in `scripts/benchmark.py`
and surface them in the README provenance list (legacy TSVs keep historical columns). (b) Add a
small quality fixture alongside the speed corpus (e.g. a prompt whose greedy continuation is
checked, including a simple structured-JSON case that exercises grammar-constrained sampling),
reported in the same row or a sibling column; state in `docs/benchmarks/README.md` that speed
rows are only comparable when the quality fixture passes. This matches the existing
correctness-before-timing rule in `.agents/AGENTS.md` and Magnitude's "alternating A/B +
bit-identical guards" finding.

**Risks.** Thread count is irrelevant on MPS/CUDA rows — record it, don't gate on it. A quality
fixture on random weights is not meaningful; it needs a real small checkpoint (Llama/GPT-2
tiny) and must not become a leaderboard.

### 3. Record the licence at snapshot — **Tiny, process-level**

The survey's most concrete finding: public on GitHub without a `LICENSE` is all rights reserved,
and the licensing status of this field changed within five months of the article (Rabbit added
Apache-2.0; Pulsar's third-party kernel notices make GitHub's detector report `NOASSERTION` on
an MIT file). SnapMind's `docs/research/README.md` convention asks for commits and sources, not
licence. Add a convention line: record the observed licence (SPDX id or "none observed") and
how it was checked (repo `LICENSE` file or API) in the note header; never adapt code from a
repo with no licence observed.

### 4. Memory-hierarchy rule for the memory-fit planner (deferred) — **Not actionable yet**

The survey's two-regime point is worth keeping for the day SnapMind models weight offload:
with routed experts in system RAM, throughput tracks memory *bandwidth* (their measurement:
2× RAM capacity gave 1.285× throughput against a 1.22× measured bandwidth ratio; upgrade RAM
channels, not capacity); with experts on SSD, throughput tracks *RAM capacity* because RAM is
the cache (Colibri pull-request report: 16 / 64 / 108 GiB → 0.087 / 0.240 / 0.868 tok/s, an
uncontrolled single-machine sample — shape only). `snapmind/core/planning.py` (`plan_memory`)
computes weight + KV bytes from `ModelConfig`; if an expert/weight offload tier is ever added,
the plan output should name which regime the placement implies and which resource to raise.
Do not add fields now — SnapMind has no MoE layers and no weight streaming.

### 5. Confirming reference, no change — **Low**

Colibri ships one C engine per model (`qwen36`, `kimi_k3`, `olmoe`, `glm52`, …) instead of a
config-driven registry, which parallelises contributors but duplicates engines; the survey
notes a ~21k-line PR for one new model. SnapMind's per-file model + registry design (ADR 002)
is the opposite trade and remains right for a pluggable research framework. Similarly the
survey's "every number came from a different rig; a league table would be fiction" agrees with
SnapMind's provenance/ABBA benchmark discipline; no change beyond idea 2.

## 3. Explicit non-copies

- **All eight engines' code** (C/Rust/Swift + CUDA/Metal/Vulkan/AMX kernels, ~tens of thousands
  of lines each) and any as a dependency — model- and hardware-specific, opposite of ADR 002/003.
- **SSD/streaming stacks**: NVMe read loops, io_uring, prefetch rings, expert upload threads
  (`c/qwen36_prefetch_ring.h`, `qwen36_expert_upload.h`, `cu_tier.*`), GPU placement heuristics,
  persisted heat tables. Pure-Python research framework; no hardware path.
- **GGUF/int4/quant formats and expert packing** (`qwen36_expert_convert.h`, `.spv` shaders) —
  SnapMind loads safetensors/PyTorch state dicts.
- **Routing/route-trace research** (the survey's companion Qwen routing article) — only
  relevant once an MoE model exists in SnapMind.
- **Desktop/server/agent stacks** (installers, Discord, gateway, OpenAI/Anthropic endpoints).
- **Cross-project max tok/s comparisons from the article's table** — different models, active
  parameter counts, quantizations, rigs, and definitions of decode; not a benchmark.
- **`rabbit`'s 50–70 s/token "honest numbers"** as a target — it is a correctness-first floor,
  useful as a reporting reminder (publish the slow correct floor), not a performance datum.

## 4. Open questions and uncertainty

- Only Colibri headers and GitHub metadata were inspected; its internal cache manager
  (victim choice, hysteresis thresholds, how heat is persisted) is in `.c` files not read here.
  Pulsar, TurboFieldfare, hypura, Flash-MoE and neutronstar internals are unreviewed.
- The article's self-published speed numbers (pulsar 2.7–51.8 tok/s, ds4 25.9 tok/s, etc.) were
  not independently verified and are not comparable; they are cited here only as reported.
- `docs/research/ds4.md` already classifies ds4's SSD streaming as a non-copy; this note does
  not revisit that decision.
- SnapMind state referenced: working tree at `0dd7c88` (prefix cache, tiered KV, planner,
  grammar, benchmark corpus present); re-check adaptation notes if `PrefixCache` or
  `TieredPagedKVCache` policies change.
