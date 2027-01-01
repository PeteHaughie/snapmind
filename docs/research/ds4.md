# DwarfStar (`antirez/ds4`) — findings for SnapMind

> **Convention.** One Markdown file per external project, written from primary sources only
> (source tree, docs, manifests), ending in ranked, concrete things SnapMind could borrow and
> explicit things not to copy.
>
> Inspected at commit `18495dccf94a1f15c5e3442437dcfc01f1649859` (2026-12-30) from a shallow
> clone. All DwarfStar paths below are relative to that repo's root; all SnapMind paths are
> relative to this repo's root. Nothing was built or benchmarked; speed numbers quoted from
> DwarfStar docs are unverified.
>
> **What was not available:** no Python inference API or installable package (Python appears
> only in offline tools, converters and tests), no plugin/registry extension mechanism, no
> training code, and no general-purpose GGUF runtime. This is an application suite, not a
> library SnapMind could depend on.

## TL;DR

- **DwarfStar is a narrow, hand-tuned native inference engine** for a short list of large MoE
  models (DeepSeek V4/V4.1 Flash, Mistral 5, GLM 5.x, Qwen4/Qwen3.8). It is C plus Metal,
  CUDA and ROCm kernels: `ds4.c` alone is 96,319 lines, `ds4_metal.m` 55,920, `ds4_server.c`
  23,812. Its README says it is "deliberately narrow, not a general GGUF runner" and that
  "model support is intentionally opportunistic". It does not link GGML.
- **Suitability for SnapMind: reference, not dependency.** Everything valuable here is
  idea-level (compiled code is model- and hardware-specific; ADR 003 is PyTorch-only).
- **Top borrowables, ranked:**
  1. **Disk KV checkpoints keyed by rendered byte prefix**, with exact token/graph payload,
     compatibility checks by model/quant/context, and an eviction score combining decayed
     hits with tokens-per-byte. SnapMind's engine keeps KV state only in memory and resets it
     per `generate()` call; a persistent tier would be a new opt-in component, not a change
     to `KVCacheABC`.
  2. **Speculation policy around the drafter** (bounded draft length, optional confidence
     pruning, scheduler backoff when acceptance is poor, warm-up after restored state, and
     comparing against plain decode). SnapMind has drafters and verifiers but no cost-aware
     policy layer.
  3. **Runtime directional activation steering** as an optional hook: subtract a per-layer
     unit direction after attention/FFN residuals with a scale and linear fade. SnapMind
     already registers forward hooks for its sparse indexer; steering would fit the same way.
- **Confirming reference:** measurement discipline (alternating A/B order, bit-identical-logit
  guards, recording commit/quantization/resident-vs-streamed/context) — good template for
  SnapMind's benchmark tooling.
- **Do not copy:** the monolith and per-model kernels, the trellis two-bit quantization and
  imatrix pipeline, SSD routed-expert streaming, Engram tables, distributed TP/pipeline/RDMA,
  and the server/agent/tool-call stack.

## 1. What DwarfStar is (and what turned out not to exist)

| Area | Evidence |
|---|---|
| Position | "[...] best way to run a few excellent large language models on consumer hardware"; self-contained, "deliberately narrow, not a general GGUF runner" (`README.md`). Beta quality, fast changing (`README.md`). AI-assisted development disclosed (`README.md`). |
| Shape | One C engine plus backend sources: `ds4.c` (model loading, CPU reference, Metal graph scheduling, sessions, disk-cache payload), `ds4_metal.m`, `ds4_cuda.cu`, `ds4_rocm.cu`, `metal/*.metal`, `cuda/mmq/`, `rocm/`, `ds4_server.c`, `ds4_agent.c`, `ds4_cli.c`, `ds4_distributed.c`, `ds4_tp.c`. `ds4.c` does not link GGML, though GGML-derived kernels/tables are retained under MIT notices (`README.md`, `LICENSE`). |
| Model support | Specific GGUFs produced and tested in-repo: DeepSeek V4 Flash, DeepSeek V4.1 Flash (incl. vision), Mistral 5 Nano/Flash, GLM 5.3/5.2, Qwen4-35B-A3B, Qwen3.8 Flash Next (`README.md`, `docs/MODELS.md`). Other files may not load. |
| Interfaces | CLI (`ds4`), local agent (`ds4-agent`), HTTP server (`ds4-server`) exposing OpenAI chat/responses/completions, Anthropic messages; benchmark and eval tools. **No Python inference API**, no shared library public API, no plugin registry. |
| Backends | Metal (primary), CUDA (single and multi-GPU), ROCm (Strix Halo), RDMA/network tensor and pipeline parallelism (`docs/DISTRIBUTED.md`). |
| Memory strategy | Resident weights where they fit; otherwise SSD streaming of routed experts from GGUF, optional disk-only Engram tables (`docs/SSD_STREAMING.md`, `ds4_engram.h`). |
| Persistence | Live KV reuse in the server; disk KV checkpoint files keyed by rendered prompt text (`ds4_kvstore.{c,h}`, `docs/SERVER.md`); explicit session save/load in the CLI/agent. |
| Testing / QA | Large C and Python test suites (`tests/`), release QA checklist (`QA_BEFORE_RELEASES.md`), speed benchmark harnesses with strict comparison guards (`speed-bench/`), quality-testing data (`gguf-tools/quality-testing/`). |
| Not found | General GGUF runner; plugin/extension API; any Python entry point for inference; training/fine-tuning; any packaged library interface. |

## 2. Ideas SnapMind could pull from, ranked

### 1. Persistent KV checkpoints keyed by rendered byte prefix — **High value, conceptually direct**

**What DwarfStar does.** `ds4_kvstore.c` / `ds4_kvstore.h` implement a disk store shared by
the server's automatic prefix cache and the agent's explicit sessions. Design points worth
noting (all in `ds4_kvstore.{c,h}` unless marked):

- **Key = rendered text bytes, not tokens.** The file name is the SHA-1 of the rendered
  prompt text prefix; the payload additionally stores the exact token history and model
  graph state. Rationale in the header: "does this checkpoint represent the bytes at the
  front of the incoming prompt?" Lookup handles retokenization at boundaries by rebuilding
  from the exact stored tokens and tokenizing only the text suffix (`ds4_kvstore.h`,
  `ds4_kvstore_try_load_text`, `docs/SERVER.md` "Disk KV cache").
- **Compatibility gates.** Hits require matching model id, stored text ≤ incoming text,
  stored context ≥ needed, optional strict quantization match (`find_text_prefix`,
  `--kv-cache-reject-different-quant` in `docs/SERVER.md`). Header carries model id, quant
  bits, reason code, tokens, hits, context, payload ABI, timestamps, payload size and a
  separate text length.
- **File format is a simple envelope.** 48-byte fixed header + u32 text length + rendered
  text + opaque payload (payload serialization lives in `ds4.c`). Extension/trailer flags
  cover tool maps, visible thinking/responses, session title and images.
- **Boundary policy avoids fragile saves.** Defaults: min 512 tokens to store, cold max
  30,000, continued-store interval 10,000 tokens, trim 32 boundary tokens, align trims to
  2,048 tokens "which also matches the backend prefill chunk schedule" (comments in
  `ds4_kvstore.c`, options in `ds4_kvstore.h`).
- **Eviction priced by density and recency of use.**
  `score = (effective_hits + 1) * tokens / file_size`, where `effective_hits` decays with a
  6-hour half-life and below 0.01 counts as zero; "anchor" reasons (cold, evict, shutdown)
  get a 2× prior; a continued checkpoint superseded by a strict prefix of an incoming store
  is discounted (`ds4_kvstore_entry_eviction_score`, constants at top of `ds4_kvstore.c`).
  Budget is a byte target; the store evicts before writing (`ds4_kvstore_evict`).
- **Privacy and disposability stated up front.** Cache files contain prompt text and model
  state; treat the directory as private, clear it while stopped (`docs/SERVER.md`).

**Why SnapMind.** SnapMind has an in-memory `PrefixCache` (`snapmind/kv_cache/prefix.py`)
wired into `GenerateEngine` via an optional `prefix_cache` (ADR 013), and
`CheckpointableKVCacheABC` with snapshot/restore/fork and tentative `advance()`
(`snapmind/kv_cache/base.py`, ADR 014). Both live only in process memory and vanish on exit;
the serialization seams are `KVCodecABC.encode/decode` for offline codecs and the checkpoint
methods, but there is no disk-backed store keyed by prompt prefix. DwarfStar's design is the
natural next tier below `PrefixCache`: restart-persistent, cross-process reuse of the same
byte-prefix idea, which is exactly the server/chat workload where it pays off. SnapMind is
not chasing throughput, but a disk checkpoint tier is also an interesting research object
(eviction policies, byte-vs-token keys, hit decay) and fits the plugin philosophy.

**Adaptation sketch.**
- Add an optional, opt-in persistence component (e.g. `snapmind/kv_cache/store.py`) used by
  the engine/serving layer; keep `KVCacheABC` unchanged so in-memory plugins don't grow disk
  responsibilities.
- Key on a hash of normalized rendered prompt bytes plus a **model fingerprint** (config
  fields such as layers/heads/head_dim/rope base/dtype, tokenizer id). Store token ids and
  per-layer tensors; use a safe tensor format (`safetensors` or `torch.save` with
  `weights_only`), never pickle arbitrary state. Include an ABI/version field.
- On lookup, verify stored text hash against the requested prefix, restore exact tokens, and
  prefill only the suffix. On any mismatch, miss cleanly.
- Copy the policy ideas: minimum token count, boundary alignment to a cache/prefill chunk
  (e.g. `PagedKVCache` block size or a fixed chunk), a continued-checkpoint interval, and
  the decayed-hit density score with anchor weights for eviction.
- Sit the disk tier below the existing `PrefixCache` / `CheckpointableKVCacheABC` semantics
  (ADR 013, ADR 014) rather than duplicating them: persistence adds cross-restart lookup and
  the eviction/hit accounting on top of the same exact-boundary rule.

**Risks.** Serialization ABI drift and silent wrong restores if any model config, dtype,
position scheme or tokenizer changes — fingerprint aggressively and reject on mismatch.
Disk footprint and privacy (prompt text on disk). Boundary retokenization is subtle even in
DwarfStar's implementation. This is a sizable feature for a research framework; keep it
opt-in and default off, and follow it with an ADR/experiment rather than smuggling it into
core.

### 2. Speculation policy: bound the draft, prune, back off, warm up — **Medium value**

**What DwarfStar does** (`docs/SPECULATIVE_DECODING.md`, `gguf-tools/deepseek41_dspark.py`,
`ds4_server.c`):

- Separate drafters by model: DSpark support GGUF proposes up to five tokens; GLM/Qwen use
  built-in MTP predictors; drafts can be confidence-pruned with a configurable threshold
  (`--dspark-confidence`, defaults differ by model and sampling mode), and the "scheduler
  can back off when drafting is unproductive".
- Two sampling semantics are distinguished: exact speculative sampling with full
  acceptance/correction versus an "opportunistic" fast path for temperature sampling.
- After restoring a session from disk, V4.1 DSpark "warms the draft window with 128 ordinary
  tokens before speculation resumes"; speculation also pauses while a steering fade is
  active (`dir-steering/README.md`).
- The docs repeatedly warn that acceptance varies by prompt/model/context and that a
  drafter can be slower than plain decode; measure it.

**Why SnapMind.** SnapMind has `SpeculatorABC` / `ModelSpeculator` and a greedy speculative
seam (`snapmind/engine/speculative.py`, `snapmind/engine/generate.py`, ADR 016), plus the
`DrafterABC` / `VerifierABC` extension points (`snapmind/speculative/base.py`), a JIT
kernel-ridge drafter (`snapmind/speculative/kernel_ridge.py`), chain rollback helpers
(`snapmind/speculative/engine.py`) and the PEND verifier
(`snapmind/speculative/pend.py`) — a rich set of mechanisms but no adaptive policy layer.
Research drafters are likely wrong more often than product drafters, so backoff and draft
caps matter more, not less.

**Adaptation sketch.** Add a small policy wrapper/experiment rather than a new drafter:
per-run counters (proposed, accepted, draft time, verify time), a draft-length cap reduced
after low acceptance, optional confidence threshold if a drafter can expose a score, a warm
window after cache restore, and an always-measured plain-decode baseline. Keep verifier
validation strict (`validate_decoding` already exists on `VerifierABC`).

**Risks.** On tiny test models or random weights, drafting hits are meaningless; this needs
a real small checkpoint and a harness. Confidence pruning may not map cleanly to
feature-space drafters (kernel ridge predicts hidden features, not token distributions).
Avoid copying DSpark's model-specific thresholds.

### 3. Runtime directional activation steering — **Medium-low value, optional feature**

**What DwarfStar does** (`dir-steering/README.md`, `dir-steering/tools/build_direction.py`,
`/steer` and flags in `README.md`):

- A flat f32 matrix holds one normalized direction per normal transformer layer. At
  inference time: `y = y - scale * direction[layer] * dot(direction[layer], y)` applied
  after attention outputs, FFN outputs, or both (FFN default).
- Scale can be changed mid-session without rebuilding the KV cache; the CLI can linearly
  fade the scale to zero over N generated tokens (`--dir-steering-fade`), and cached tokens
  keep the values they had.
- Directions are built offline from paired target/control prompt sets by averaging captured
  hidden activations per layer; a sweep tool runs scales through the public CLI
  (`build_direction.py`, `run_sweep.py`). A ready-made direction is published for V4.1.

**Why SnapMind.** There is no steering feature. `GenerateEngine` already registers forward
hooks on selected layers for the sparse indexer (`_register_hooks` in
`snapmind/engine/generate.py`), and `TransformerBlock` has clean residual points after
attention and feed-forward outputs (`snapmind/layers/transformer_block.py`).

**Adaptation sketch.** An optional steering config (or a small hook object passed to the
engine) that registers forward hooks at the attention/FFN output points, keyed by layer,
with a scale and optional per-token fade schedule. A companion offline script extracts
mean-difference directions from paired prompts on a real Hugging Face model. This is an
inference-time experiment, not a core feature: validate on a real small model and
benchmark before keeping.

**Risks.** Model-family differences (post-LN GPT-2 vs pre-LN Llama) change what "after
attention output" means; random-weight tests cannot validate behaviour; steering can
degrade quality and may interact with speculative decoding and caching. Keep it out of the
critical path.

### 4. Measurement discipline — **Confirming reference, low novelty**

**What DwarfStar does.** `docs/PERFORMANCE.md`: compare same checkpoint/quantization/context
with recorded commit and whether weights were resident or streamed; alternate run order;
one favorable run is not a result. `speed-bench/README.md`: the decode/prefill A/B harnesses
use ABBA/BAAB block ordering, warm both variants, poison host logit buffers before copying,
and abort unless full-vocabulary logits are bit-identical; `ds4-bench` does context sweeps
and distinguishes memory-snapshot restore from prefix replay.

**Why SnapMind.** SnapMind already has hash-locked corpus entries, provenance columns and an
alternating-round A/B comparison that reports sub-noise deltas as "below noise"
(`docs/benchmarks/README.md`, `scripts/benchmark.py`, `scripts/bench_ab.py`). DwarfStar
confirms this discipline and adds two concrete guards SnapMind's harnesses do not have yet:
(a) fixed ABBA/BAAB block alternation with variant-to-session assignment switched, and
(b) aborting unless the compared variants produce bit-identical logits/tokens (for
equivalence-preserving optimizations). Its context sweeps also distinguish cold vs warm
cache and memory-snapshot restore vs prefix replay, which matters for evaluating the prefix
cache and KV persistence work.

## 3. Explicit non-copies

- **The monolith and model graphs** (`ds4.c`, `ds4_metal.m`, per-model CUDA/ROCm headers,
  `metal/*.metal`). 200k+ lines of compiled, model-specific, hardware-specific code,
  opposite of SnapMind's per-file plugin layout (ADR 002, ADR 003).
- **Quantization and weight tooling** (`gguf-tools/`, trellis two-bit `ds41-fit/`,
  imatrix datasets, GGUF packing). Format research outside SnapMind's safetensors/PyTorch
  loader world; also has GGML-derived provenance.
- **SSD routed-expert streaming and auto cache budgets** (`ds4_ssd.c`,
  `docs/SSD_STREAMING.md`, `ds4_layer_pack.c`). MoE- and backend-specific; only the general
  reminder that a budget is a target, not a guarantee, is worth carrying over.
- **Engram tables** (`ds4_engram.{c,h}`). N-gram hash tables backed by disk only for
  DeepSeek V4.1; model-specific.
- **Distributed TP/pipeline/RDMA** (`ds4_distributed.c`, `ds4_tp.c`,
  `docs/DISTRIBUTED.md`). Out of scope; its network protocols document no authentication or
  encryption.
- **Server / agent / vision / tool-call stack** (tool-id replay, image embedding cache,
  Responses API nuances, `ds4-agent`). SnapMind's serving surface is an OpenAI-compatible
  plugin dispatch (ADR 007); importing this machinery is disproportionate.
- **Model downloads and published steering/support files** — weights and artifacts, not
  reusable code.

## 4. Open questions and uncertainty

- The exact KV payload serialization and restore path lives in `ds4.c`
  (`ds4_session_load_payload`, etc.), not in `ds4_kvstore.c`; not audited beyond the header
  and store policy. The note's claims about payload contents rely on `ds4_kvstore.h` comments
  and `docs/SERVER.md`.
- `ds4_server.c` hosts the live-prefix and disk-cache policy; the summary here follows
  `docs/SERVER.md` and helper functions in `ds4_kvstore.c`, not a line-by-line server read.
- The Engram read path was only read at header/comment level; its GPU integration was not
  reviewed.
- No builds, tests or benchmarks were run. Speed/acceptance figures are DwarfStar's own
  claims.
- SnapMind state referenced here is the working tree after the prefix-cache /
  checkpointable-cache work was restored (ADR 013–017 present); re-check the adaptation
  notes if those components change.
