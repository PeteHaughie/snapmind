# Magnitude (`magnitudedev/magnitude`) — findings for SnapMind

> **New convention.** This is the first file in `docs/research/`. Purpose: one Markdown file per
> external project, written from primary sources only (source tree, docs, manifests), ending in
> ranked, concrete things SnapMind could borrow and explicit things not to copy.
>
> Inspected at commit `d80e275a63909a2616c5dc43ef97e5fa721bfbe9` (2026-12-22) from a shallow clone.
> All Magnitude paths below are relative to that repo's root; all SnapMind paths are relative to
> this repo's root. The live docs site <https://docs.magnitude.dev> matches the repo's `docs/`.

## TL;DR

- **Magnitude is no longer an AI-agent / browser-automation framework.** At this commit it is a
  Rust local inference engine: a kernel/language/compiler layer (**Seismic**), an engine owning
  model execution, logical state, generation, grammar and scheduling, an HTTP service with a
  model catalog/assessment/planner, and a Python evaluation harness (**`mrig`**). The "brain LLM,
  vision grounding, UI driver, workflows, MCP tools" framing in the brief **was not found** in
  the current tree (no matches for browser/Playwright/Stagehand-style code; see
  "What Magnitude is").
- That makes it *directly* relevant to SnapMind, not just conceptually: it is a second
  implementation of an inference stack that solved problems SnapMind hasn't reached yet
  (prefix caching, tentative/committed state, speculative decoding, constrained decoding,
  provenance-stamped measurement).
- **Top borrowables, ranked:** (1) prefix cache as path-keyed shared state with worth-based
  eviction; (2) logical state split from physical storage, with tentative advance →
  commit/abort, checkpoints and forks; (3) speculative decoding as a swappable method with one
  acceptance rule; (4) a "one prepared chat request owns prompt + grammar + parser" contract;
  (5) measurement discipline: provenance-stamped runs, alternating A/B rounds, hash-locked
  fixtures, a cheapest-check ladder.
- **Do not copy** Seismic, the combinatorial solver, the multi-host rig, Rust workspace layout,
  native tuning, MoE expert streaming, or the event-sourced TS agent stack. They are orders of
  magnitude larger than SnapMind's ~3.3K-line non-test Python core and several need compiled
  backends (ADR 003: PyTorch-only).


## 1. What Magnitude actually is (and what turned out not to exist)

| Area | Evidence |
|---|---|
| Position | "Open source inference engine that spreads models across your GPU, RAM, and SSD" (`README.md`; `docs/introduction.mdx`; GitHub description). GGUF/MLX/Safetensors, MoE expert streaming, per-chip kernel tuning, "flexing KV memory and shared prefix caches". |
| Layer split | `inference/docs/overview.md`: **Engine** owns inference meaning/policy; **Seismic** owns numerical compilation/execution (CPU/Metal/CUDA/Vulkan); **service** owns HTTP, catalog, assessment, residency, worker supervision. |
| Engine | `inference/engine/`: `state/` (logical history, tentative advances, checkpoints), `generation/` (sampling, grammar progress, drafting, acceptance), `scheduler/` (admission, batching, fairness, `prefix_cache.rs`), `executor/` (residency, expert bank, assessment), `grammar/` (GBNF → llguidance), `serving/` (OpenAI + Anthropic + Responses APIs), `cost-model/`. |
| Seismic | `inference/seismic/`: checked kernel language, IR, compiler, estimators, backends, memory/threads/runtime. `docs/seismic/overview.md` states an "optimality equation" for kernel selection. |
| Solver / service | `inference/solver/` — generic exact/neighborhood combinatorial solver for compiler/schedule choices. `inference/service/` — API, server, catalog/download, `kernel-formation`. Catalog: `inference/catalog/models.json` + content-addressed header bundle. |
| Evaluation | `inference/evaluation/`: `rig/` = `mrig` (hosts, instruments, `ab`, `gate`), `fixtures/` (hash-locked sessions), `bench/`, `references/`, `gates.json`. |
| App / agent | `desktop/`, `web/`, `cli/`, `packages/acn` + `icn` (local daemons), `packages/agent/` (first-party Effect-based, event-sourced coding agent with `skill.ts`, `shell.ts`, `edit.ts`), `integrations/*` (Pi, OpenCode, Codex, …). |
| Old browser-agent concepts | **Not present at HEAD.** No `brain`, vision grounding, UI action space, workflow DSL, or MCP layer. `grep` for `browser\|playwright\|stagehand\|grounding` only hits unrelated web/desktop UI text. `docs/api/endpoints.mdx`: the client keeps conversation history and executes tools. Treat "Magnitude the browser agent" as historical, unverifiable from this tree. |
| Not applicable | No Python/PyTorch path in the engine (only `evaluation/` and `conversion/` tooling are Python); no MCP server; no training. |


## 2. Ideas SnapMind could pull from, ranked

### 1. Prefix cache as first-class shared state, priced by what it saves — **High value, direct**

**What Magnitude does.** `inference/engine/scheduler/src/prefix_cache.rs` is one cache per loaded
model keyed by the input path a sequence consumed ("resumable states keyed by the input path they
consumed"). A `PrefixHit` exists only at an exact boundary of a prefix of the request's path;
entries on one path share physical rows (references, not copies). An entry's worth is the prefill
its hits save × the chance a request hits it, estimated from the cache's own lookups; eviction
picks the least worth per byte, never an entry in submitted use. It bounds entry count and state
against the memory plan. `docs/engine/scheduling.md` lists "retained prefixes" as a
yieldable cache class in capacity negotiation and prices preemption by replay cost.

**Why SnapMind.** `PagedKVCache` (`snapmind/kv_cache/paged.py`) has a block table and free set per
instance but no sharing across sequences or calls, and `GenerateEngine._make_kv_cache()` calls
`self._kvcache.reset()` at the start of every `generate()` (`snapmind/engine/generate.py`), so no
prompt prefix survives a request. `TieredPagedKVCache` (`snapmind/kv_cache/tiered.py`) chunks are
likewise private to the instance. For an OpenAI-compatible server (`snapmind/serving/openai_api.py`)
with a system prompt and multi-turn chats, prefix reuse is the cheapest large win available.
`PLAN.md` already mentions "prefix caching" in the Phase 3 row for `PagedKVCache`, but it was never
implemented.

**Adaptation.**
- Add an optional `PrefixCache` layer or a `PrefixAwareKVCache` ABC alongside `KVCacheABC`
  (`snapmind/kv_cache/base.py`): `lookup(token_ids) -> (matched_len, handle)`,
  `commit(token_ids, handle)`, with block-level content hashing and refcounts/COW in
  `PagedKVCache`. Keep the existing `store/fetch/evict/reset` contract unchanged for plugins that
  don't support sharing.
- Eviction score: `saved_prefill_tokens × observed_hit_rate`, with pinned sink/window chunks
  exempted the way the tiered cache already pins them.
- Log `prefix_hit_tokens` in the benchmark runner (`scripts/benchmark.py`) and add a
  `docs/experiments/prefix-cache/` entry (README/notes/results.tsv). Property tests: shared blocks
  never leak tokens between sequences, a hit only lands on a token-boundary prefix, evicting one
  holder never changes another's visible history.
- Do not share across `Window`/`Block`/MLA-compressed caches until each declares what rows are
  prefix-independent (Magnitude names `Token`, `Window`, `Block`, `Shared` history domains in
  `inference/engine/state/src/domain.rs`).

**Cost / risks.** Requires refcounted blocks and an ownership rule for "in use" blocks; a naive
version silently corrupts a second sequence. Sliding-window and MLA have non-trivial sharing
rules. Start with `PagedKVCache` only, behind a config flag (`kv_cache_type` already routes this).


### 2. Logical state vs. physical storage: tentative advance → commit/abort, checkpoints, forks — **High value, enables #3**

**What Magnitude does.** `inference/docs/engine/state.md` and
`inference/engine/state/src/{domain.rs,advance.rs}` separate *logical* history (positions, visible
ranges, shared history claims, checkpoints) from *physical* storage. An advance is
reserved → submitted tentatively → on completion either accepted (commits a prefix of rows) or
rejected (tentative claims released); "Submission does not advance logical position." Checkpoints
retain reconciled state; forks copy ownership descriptions, not tensor bytes. Eviction keeps the
logical record (prompt + accepted tokens + grammar progress) and reconstructs numerical state by
replay. `docs/engine/generation.md` defines passes as `Rows`: one exact row that always commits,
then acceptable rows, then front rows that never commit.

**Why SnapMind.** `KVCacheABC` has only `store/fetch/evict/reset` and `decode_step`
(`snapmind/engine/decode.py`) mutates the cache in place; `GenerateEngine.generate()` yields a
token, then advances. There is no way to roll back a cache if a token is rejected, to branch two
generations from a prefix, or to checkpoint a conversation. SnapMind's lookahead indexer also
repages the tiered cache on a score threshold (`score_and_repage` in `generate.py`) — a
"what-if" hot-set change is the same tentative/commit shape.

**Adaptation.**
- Add an optional `CheckpointableKVCacheABC` (not methods on `KVCacheABC`, which would break all
  existing plugins and contract tests): `snapshot() -> handle`, `restore(handle)`,
  `fork(handle) -> handle`, and a small `advance()` context manager that calls `store` then
  `commit()` or `abort()`.
- Record the contract as an ADR ("Tentative advances and rollback") plus property tests: abort
  leaves accepted history and length unchanged; fork isolation; a checkpoint cannot capture an
  unresolved advance; eviction + replay yields the same logits as never-evicted (tolerance on
  floats).
- This is the prerequisite for speculative decoding, beam search, prefix-cache branch points and
  conversation checkpointing.

**Cost / risks.** Largest refactor of the list if forced into the engine now. Keep it optional and
only implement it for `PagedKVCache` first; `NaiveKVCache` can snapshot by cloning.


### 3. Speculative decoding as a swappable method with one acceptance rule — **High value, medium cost**

**What Magnitude does.** `inference/engine/generation/src/method.rs` defines
`MethodChoice { Plain, Mtp { proposals }, DFlash { proposals } }`; `acceptance.rs` has one
`accept_prefix(proposal, samples, stops)` rule (a stop token is never accepted as a draft).
`docs/engine/generation.md` fixes invariants: sampling addresses depend on request seed, position
and draw domain, not batch shape; dead drafts are never unsafe under eviction/replay; a wrong guess
"costs only the reads its front rows named, never a pass". `docs/kernels/drafting-and-verification.md`
states three engineering guarantees (prefill pays nothing, verification costs one decode step,
drafting costs only the drafter's reads) and keeps correctness separate from speed.

**Why SnapMind.** There is no speculative decoding anywhere in `snapmind/` (grep). SnapMind already
has every seam needed: `SamplerABC` + `SAMPLER`, `BaseModelABC`, `KVCacheABC`, `GenerateEngine`.
A drafter is just another registered plugin, and the acceptance rule is testable property-based
without needing native kernels.

**Adaptation.**
- `DraftModelABC` (or `SpeculatorABC`) + `SPECULATOR` registry key; `SpeculativeEngine` or a
  "speculative" mode in `GenerateEngine` that proposes `k` tokens, verifies them with the target
  model in one batched forward, accepts the matching prefix, and leaves the rest to existing
  sampling. Rejection must preserve the target distribution (standard speculative sampling, or
  greedy exact-match acceptance for the first version).
- Property tests (Hypothesis): accepted sequence distribution equals target-only sampling on a
  tiny model; stop tokens never accepted; seed + position + domain determine draws; aborted
  advances leave KV unchanged (ties to Idea 2).
- Experiment folder `docs/experiments/speculative-decoding/` with an honest results.tsv. In pure
  Python verify-the-k-tokens may cost more than k separate decodes; frame the experiment as
  correctness/abstraction first and measure speed rather than promise it.

**Cost / risks.** Magnitude's "verification costs one decode step" is a kernel-level property
(`kernels/drafting-and-verification.md`), not something a Python/PyTorch implementation gets for
free. Don't advertise a speedup before the benchmark says so.


### 4. A prepared chat request owns prompt + grammar + parser; streaming is a separate contract — **High value for serving**

**What Magnitude does.** `inference/docs/engine/chat.md`: "One prepared chat request determines
prompt, generation prefix, parser, and grammar." Grammar is GBNF compiled and bound to the exact
vocabulary before numerical admission (`inference/engine/grammar/src/lib.rs`: lexemes certified
exact, request-local matcher, bound to tokenizer + artifact + initial prefix). Streaming rules:
parsing is independent of chunk boundaries; tool IDs stable and argument deltas append-only;
truncation can never fabricate a completed tool call; natural completion, user stop, length,
cancellation and failure remain distinct; stop matching keeps bounded lookbehind; usage counts
accepted tokens, not decoded bytes. Wire adapters live in `inference/engine/serving/src/`
(`anthropic.rs`, `responses.rs`, `chat.rs`); `docs/api/endpoints.mdx` lists OpenAI Chat
Completions, OpenAI Responses, and Anthropic Messages (+ token counting).

**Why SnapMind.** `snapmind/serving/openai_api.py` currently exposes `/v1/models` and
`/v1/chat/completions` with a small `ChatRequest` (`extra="ignore"`) and token-by-token
`stream_chat`; no tools, `response_format`, logit bias, or grammar, and no Anthropic/Responses
routes. Local model users increasingly need structured outputs and tool calls.

**Adaptation.**
- Add `GrammarABC` + `GRAMMAR` registry producing a per-step logit mask consumed by samplers
  (or a `ConstrainedSampler` decorator over any `SamplerABC`). Start with a small subset (JSON
  object / regex / Lark grammar) and keep the interface independent of the engine
  (llguidance/llama.cpp's grammar bindings are optional dependencies, not prerequisites).
- Split the server into `prepare(request) -> PreparedChat` (prompt, stops, parser, grammar,
  usage limits) and `stream(PreparedChat) -> events`, and move stop-string matching out of token
  splitting (bounded lookbehind across chunks). Add contract tests for chunk-boundary invariance
  and usage = accepted tokens.
- Treat truncation as `finish_reason="length"` with an incomplete (never completed) tool call.

**Cost / risks.** A full GBNF compiler is a project; SnapMind's purity rule suggests a thin
optional adapter first. Adding wire APIs before the parser contract is solid multiplies bugs.


### 5. Measurement discipline: `mrig`-style evidence, alternating A/B, hash-locked fixtures, check ladder — **High value, low cost**

**What Magnitude does.** `inference/evaluation/rig/src/magnitude_rig/cli.py`: every hardware run
goes through `mrig` with `--purpose` (what it settles) and `--estimate` (expected duration) and
runs in the background. Instruments answer one question each and are grouped by kind
(`instruments/__init__.py`: correctness, fidelity, speed, memory, decision, hardware). `ab.py`:
both builds on one host, alternating rounds, median over rounds, noise = max(widest reported
interval, half spread); anything smaller is reported as *below what the instrument resolved*,
never as a difference. `gate.py` checks every recorded topology. `fixtures/README.md` defines
hash-locked, provenance-pinned sessions (`repeat`, `twist`, `retrieve` from RULER-derived data,
`code` from BigCodeBench at a pinned HF commit, `tools` from BFCL v4 at a pinned commit). Root
`AGENTS.md` and `inference/AGENTS.md` prescribe the cheapest check that answers the question:
`read/reason → compile → unit test → kernel bench → model step → whole model`, validate in
batches, correctness before timing, and record the source a run measured (`rig.json`).

**Why SnapMind.** `docs/benchmarks/README.md` + `scripts/benchmark.py` store TTFT, decode tok/s
and cache MB per prompt (`results/gpt2.tsv`), but the TSV columns (model, prompt, seq_len, timings,
cache_mb, geometry) carry **no provenance**: no git commit, torch/device/dtype, warmup/sample
counts or timestamp. `docs/experiments/*/results.tsv` is `experiment / metric_before /
metric_after / status`, with no conditions column. SnapMind already has strong tests (386,
49 Hypothesis); its weakest evidence layer is exactly the one Magnitude invested most in.

**Adaptation.**
- Extend the runner's output with provenance columns (git SHA, config hash, device, dtype, warmup,
  samples, timestamp) and record them in `results.tsv` or a sidecar JSON.
- Add `scripts/benchmark.py ab --base REF --candidate REF` with alternating rounds and median ±
  spread; report "below noise" instead of a delta. Keep it a single-host script — no host pools.
- Hash-lock `docs/benchmarks/corpus.json` entries (add `sha256` per passage) and add a small
  quality fixture (e.g. retrieve-a-fact, repeat-a-passage) so sampler/KV changes can gate both
  speed and output.
- Put the cheap-check ladder, "only run a check to decide", and "correctness before timing" in
  `.agents/AGENTS.md`; cite them from `docs/experiments/README.md`.

**Cost / risks.** Minimal. Do not import `mrig`'s multi-host scheduler, ledgers or dashboard.


### 6. Header/config-only assessment + one memory ledger before loading — **Medium-high**

**What Magnitude does.** `inference/engine/src/assessment.rs`: "Metadata-only model assessment
from a package path … opens only the GGUF headers … No device is opened, no weight payload is
read, nothing is decoded and nothing is measured." It reports weight encodings, family fit,
tokenizer/template checks, and plans each served tier's fit. `design/icn/performance-estimation.md`
computes advisory decode throughput from measured path rates ("Missing scoped evidence is an
error; no published table, device-name rule, reported peak or class constant supplies a rate";
estimates "never change capacity, authorize loading"). `inference/docs/engine/scheduling.md`:
each store has one memory ledger, the single authority on room, separating *committed* entries
from *cache*; `engine/cost-model/` is the single owner of prices (`lib.rs`), with a generic miss
model for expert locality.

**Why SnapMind.** `ModelConfig` (geometry + component keys) is enough to compute weight bytes and
KV-cache bytes for any `kv_cache_type`; caches already expose `memory_usage()`
(`KVCacheABC`). Today a user finds out about memory by loading the model (`build_model` in
`snapmind/serving/cli.py` casts everything to bf16 and then tries to `.to(device)`);
`docs/benchmarks` reports cache MB only after running. `KVCacheConfig` has `max_seq_len`, dtype,
device but no budget concept.

**Adaptation.**
- `snapmind plan --model llama --config ...` / `doctor`: pure arithmetic over `ModelConfig` and a
  device probe (available memory, dtype) returning estimated weights, KV bytes, and total vs
  budget — with an explicit "unknown" when the device can't be queried. No allocation, no weights.
- A `MemoryBudget`/`MemoryLedger` datum shared by caches and the planner so "what the plan saw is
  what the cache claims" (same formula function, as Magnitude does: claims are sized by the same
  functions the plan predicts with). Property test: predicted KV bytes == cache `memory_usage()`
  at several lengths.
- If throughput prediction is wanted later, fit it from `docs/benchmarks` with explicit device
  keys and mark it advisory; never let it gate loading.

**Cost / risks.** Estimator constants overfit quickly; SnapMind has one benchmark device row.
Keep it to memory fit (deterministic) and leave speed as "measured, not predicted".


### 7. One family registry, capability metadata on it — **Medium**

**What Magnitude does.** `inference/docs/engine/overview.md`: "Family registry
(`magnitude-family-registry`) — the one list of registered model families, read by recognition,
assessment and the catalog pins; a new family is registered there only." `inference/catalog/README.md`
keeps family status (`supported`/`comingSoon`), architectures and lab metadata in the catalog;
`inference/engine/src/fingerprint.rs` matches a model to a catalog target by geometry + tokenizer
digest from the header alone.

**Why SnapMind.** SnapMind already has `SupportedArchitecture` and `ARCHITECTURE` in
`snapmind/core/architecture.py`, but it only carries `model_cls`, `default_config`, and HF repo
fields. Capabilities that other code needs (which KV caches a family supports, whether it has a
sliding window, whether MLA applies, a weight-name map) live implicitly in model files and
weight maps; `ARCHITECTURE.md` already notes the `SupportedArchitecture` idea from Modular as
"worth adopting".

**Adaptation.** Extend `SupportedArchitecture` with optional declarative fields (no breaking
change): `supported_kv_caches: tuple[str, ...] | None`, `weight_map`, `required_config` keys,
`default_kv_cache`. Have `ModelConfig` validation and `plan` read that single record instead of
per-call conditionals; add a test that every model in `ARCHITECTURE` round-trips through its
declared weight map. This is a natural ADR (e.g. "Family capability metadata").

**Cost / risks.** Small, but resist turning it into a config framework; three fields are enough
to start.


### 8. Docs as contracts with named owners; explicit engineering principles — **Medium, low cost**

**What Magnitude does.** `inference/docs/overview.md` opens with a mermaid ownership diagram, an
"Owner / Responsibility" table, "Governing principles" (e.g. "Separate policy from mechanism",
"Treat lifetime as part of correctness", "Make performance explainable") and a "Documentation
ownership" table where each doc states its scope and distinguishes architecture contracts from
implementation specs and validation records. `inference/docs/engine/*.md` each carry an invariant
table per boundary (`overview.md`). Root `AGENTS.md` states four principles ("Widest first",
"Minimal entropy", "Correct by construction", "Strict upgrade") and `CLAUDE.md` is a symlink to
`AGENTS.md` so agents get one source. `inference/AGENTS.md` adds "defaults vs tuning: predictable
choices belong in defaults … pruning requires both reason and evidence."

**Why SnapMind.** SnapMind is explicitly built for AI-assisted engineering (`README.md` "AI
Collaboration", `docs/adr/`, `docs/experiments/`, `.agents/`), but instructions live in
`.agents/AGENTS.md`, `snapmind/.agents/AGENTS.md`, `snapmind/.agents/SYSTEM.md` and two
`MEMORY.md` files (`MEMORY.md`, `snapmind/.agents/MEMORY.md`), each with its own structure; ADRs capture decisions but not invariants or
owners per module. Experiment `results.tsv` records `metric_before/after` without evidence
conditions or rejection rationale columns.

**Adaptation.**
- Add one ADR, "Documentation ownership and contracts": each module doc (or `ARCHITECTURE.md`
  section) states scope, owner, and boundary invariants; experiments separate claim from evidence.
- Add an `Invariants` subsection to the ADR template in `docs/adr/README.md` (e.g. "what must
  never be true after this change").
- Add a short "Working principles" block to `.agents/AGENTS.md` (wide-first fixes; one owner per
  responsibility; defaults vs tuner; no pruning without reason + evidence) — phrased as review
  checks, not slogans.
- Single-source agent instructions and `MEMORY.md` paths (a symlink or pointer file, like
  Magnitude's `CLAUDE.md -> AGENTS.md`), and index `docs/research/` from `README.md`.
- Extend `docs/experiments/README.md` with a required "conditions" column or paragraph and a
  "what this does *not* show" field.

**Cost / risks.** None technical; the risk is prose bloat. Copy the tables/ownership discipline,
not Magnitude's dense spec vocabulary.


### 9. Precision admission policy (relevant only when SnapMind adds quantization) — **Low now, high later**

**What Magnitude does.** `inference/docs/precision.md` defines one caller policy `α` (currently
8): a candidate implementation is admitted iff its output moves the default's result by at most
α × the movement caused by storage-resolution noise at that point. It is careful that local
admission says nothing about model-level quality, which is established only by evaluation; it
lists four measured relations (small-error cost ~ c², independence, no masking by existing error,
equal-sized errors differ by direction).

**Why SnapMind.** SnapMind is bf16/fp32 only today (`core/device.py`, `build_model` casts to
bf16), so nothing to apply yet. If quantization or approximate KV (e.g. compressed MLA codecs)
arrives, it's easy to conflate per-op tolerance with quality.

**Adaptation.** When the first quantization PR appears, require an experiment README with two
separate claims: (a) local bound relative to a stated reference (e.g. stored-resolution noise),
(b) model-level evidence on the fixture corpus. Do not invent a global α now.


### 10. Skills-style progressive disclosure + single agently instruction surface — **Low-medium**

**What Magnitude does.** Its in-repo agent (`packages/agent/src/tools/skill.ts`) loads a skill
folder's `SKILL.md` on demand: frontmatter names/describes it, body is loaded only when offered
or invoked, supporting files are listed up to 60 files / depth 3, instructions truncated at 50 KiB
with an explicit truncation flag and "read the rest" note; `packages/agent/test/skills.test.ts`
covers it. Sessions are event-sourced (`engine.ts`, `EventEngine`), and conversation compaction
is anchored by immutable logical IDs validated for monotonicity
(`projections/window.ts`, `CompactionThrough`).

**Why SnapMind.** All SnapMind guidance is loaded up-front from a few monolithic agent files.
Recurring contributor workflows ("add a KV cache plugin", "add a model family", "run and log an
experiment", "write an ADR") could be short on-demand skills instead of growing `AGENTS.md`.

**Adaptation.** Add `skills/<name>/SKILL.md` (frontmatter + body) next to `.agents/`, with one
skill per procedure above, and point `.agents/AGENTS.md` at the index. For `MEMORY.md`, state a
compaction rule: append-only log with stable entry IDs; compaction may only cover closed entries
and never drop open questions.

**Cost / risks.** Low; don't build an agent runtime for this. It's a documentation-layout choice.


## 3. What NOT to copy

| Thing | Why not |
|---|---|
| **Seismic language / compiler / kernel backends** | A multi-crate compiler + four GPU backends. SnapMind is pure Python + PyTorch by ADR 003. Take the *seam* ("keep hardware below the model") as a design check, not the stack. |
| **Combinatorial solver (`inference/solver/`)** | Exact AND/OR branch-and-bound with proof certificates; useful for kernel/schedule selection, irrelevant to SnapMind's plugin modules. |
| **Native tuning, kernel formation, decode floors** | Requires compiled kernels and per-chip probes; "defaults vs tuner" discipline is the transferable part. |
| **MoE expert streaming / Zipf miss model** | SnapMind supports dense GPT-2/Llama/Mistral families only. |
| **Multi-host `mrig` infrastructure** | Host pools, holds, dashboards, ledgers, processes-per-estimate are built for a hardware lab. Borrow the measurement rules, not the scheduler. |
| **Rust/TypeScript monorepo, Effect/event-sourced agent, Electron app, packaging** | Not relevant to a Python library; would violate "core ~5K lines" and readability goals. |
| **Magnitude's prose style** | Dense, formal, sometimes neologistic ("the one authority on room", "front rows", "selved"). Borrow ownership/invariant tables; write plainly. |
| **Strict-upgrade / panic-on-invariant** | SnapMind favors Hypothesis property tests and explicit Python exceptions; don't import a "trade-offs are presumed avoidable" absolutism. |
| **Extra wire protocols before the core is right** | Anthropic/Responses endpoints and content-addressed header bundles are premature for SnapMind. |


## 4. Suggested next steps (small, sequenced)

| Step | Artifact | Effort |
|---|---|---|
| 1 | `docs/research/README.md` index + link from root `README.md` | Tiny |
| 2 | Benchmark provenance + `ab` subcommand + fixture hash-locks (Idea 5) | Small |
| 3 | ADR: Documentation ownership & invariant section in ADR template (Idea 8) | Small |
| 4 | `docs/experiments/prefix-cache/` + `PrefixAwareKVCache` for `PagedKVCache` (Idea 1) | Medium |
| 5 | ADR + optional `CheckpointableKVCacheABC` tentative advance (Idea 2); `snapmind plan` memory-fit command (Idea 6) | Medium |
| 6 | `docs/experiments/speculative-decoding/` on top of #5 (Idea 3); grammar mask plugin + chunk-invariant streaming parser (Idea 4) | Larger |


## Sources

**Magnitude (primary, inspected at commit `d80e275a63909a2616c5dc43ef97e5fa721bfbe9`, 2026-12-22)**

- Repository: <https://github.com/magnitudedev/magnitude> · docs site: <https://docs.magnitude.dev> (matches `docs/`). Top-level: `README.md`, `AGENTS.md` (`CLAUDE.md` symlink), `package.json`, `CONTRIBUTING.md`, `docs/introduction.mdx`, `docs/api/endpoints.mdx`, `docs/hardware.mdx`, `docs/models.mdx`.
- Inference docs (`inference/`): `README.md`, `AGENTS.md`, `docs/overview.md`, `docs/engine/{overview,models,inputs,state,generation,scheduling,chat}.md`, `docs/{precision,tuning,distribution,device-topology}.md`, `docs/seismic/overview.md`, `docs/kernels/{drafting-and-verification,decode-floors}.md`.
- Engine source: `engine/scheduler/src/prefix_cache.rs`, `engine/state/src/{domain,advance}.rs`, `engine/generation/src/{method,acceptance}.rs`, `engine/grammar/src/lib.rs`, `engine/src/{assessment,fingerprint}.rs`, `engine/cost-model/src/{lib,placement,miss_model}.rs`, `engine/serving/src/{chat,anthropic,responses}.rs`.
- Service, catalog, evaluation, design: `catalog/{models.json,README.md,planner_bundle.rs}`, `service/kernel-formation/src/main.rs`, `evaluation/rig/src/magnitude_rig/{cli,ab,gate}.py`, `evaluation/rig/src/magnitude_rig/instruments/{__init__,kl}.py`, `evaluation/fixtures/README.md`, `evaluation/gates.json`, `../design/icn/performance-estimation.md`.
- Agent package (not the browser agent): `packages/agent/src/{engine.ts,tools/skill.ts,tools/tool.ts,projections/window.ts}`, `packages/agent/test/skills.test.ts`.

**SnapMind (local files referenced)**

- `README.md`, `ARCHITECTURE.md`, `PLAN.md`, `docs/adr/README.md`, `docs/experiments/README.md`, `docs/benchmarks/README.md`, `docs/benchmarks/results/gpt2.tsv`, `.agents/AGENTS.md`.
- `snapmind/core/{architecture,config,registry,device}.py`, `snapmind/kv_cache/{base,paged,tiered}.py`, `snapmind/engine/{generate,decode}.py`, `snapmind/serving/{cli,openai_api}.py`.
