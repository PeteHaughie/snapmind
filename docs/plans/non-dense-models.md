# Plan: non-dense model support (MoE, hybrid, fixed-state, looped)

Status: Phases 0–5 implemented (ADR 018–021); Phase 6 subset implemented (routing trace/replay, expert-cache policy prototype); Qwen/DeepSeek MoE variants and MTP drafter remain optional. Covers what must change in SnapMind to run model
families other than dense GPT-2 / Llama / Mistral stacks. Grounded in the current
working tree (`0dd7c88`) and the existing research notes:
[`docs/research/dory2.md`](../research/dory2.md),
[`docs/research/ssd-streaming-moe-engines.md`](../research/ssd-streaming-moe-engines.md),
[`docs/research/ds4.md`](../research/ds4.md).

## Scope

**In scope ("other than dense"):**

1. **MoE** — mixture-of-experts FFN with token-choice top-k routing, optional shared
   experts, per-layer dense/MoE mixes, expert weight loading and memory planning.
2. **Hybrid layer stacks** — per-layer attention type (full / sliding / none) instead of a
   single model-wide window; layers without a KV cache.
3. **Fixed-state / recurrent layers** — linear attention, GDN/GDP, SSM-style mixers with
   per-layer state instead of a growing KV cache (Dory2.0's GDP layers are the concrete
   in-repo target).
4. **Looped / weight-shared depth** — the same blocks run `k` times per request, per-request
   loop count, last-loop KV caching, loop conditioning (Dory2.0).

**Out of scope (explicit non-goals):**

- SSD/NVMe expert streaming, expert offload, quantization, compiled kernels — SnapMind is
  pure Python/PyTorch (ADR 003). The expert-cache policy idea in
  `docs/research/ssd-streaming-moe-engines.md` is a separate optional experiment (Phase 6).
- Multi-modal encoders/vision towers, vocab-parallel or distributed execution, training.
- MTP (multi-token-prediction) heads as an architecture feature — they belong on the existing
  `SpeculatorABC` / drafter seam if a checkpoint needs them, not in this plan.
- New performance claims: correctness and pluggability first, same as existing features.

## Current-state gaps (verified in code)

| Gap | Where |
|---|---|
| No MoE or per-layer config fields; `ModelConfig` is dense-only. | `snapmind/core/config.py` |
| Registries exist (`ATTENTION`, `NORM`, `PE`, `ACTIVATION`) but **no model/layer code calls `*.create()`**; model blocks construct concrete classes directly. "Everything is a plugin" is not true along the model path today. | `models/gpt2.py`, `models/llama.py`, `models/mistral.py`, `layers/transformer_block.py`, `layers/attention/*`, `layers/gated_feed_forward.py` |
| No FFN/MLP ABC or registry; dense `FeedForward` and `GatedFeedForward` are plain `nn.Module`s with different bias/activation defaults. | `snapmind/layers/feed_forward.py`, `gated_feed_forward.py` |
| No router ABC/registry, no MoE layer, no sparse dispatch. | — |
| Weight loader is a per-family `_REMAP_FN` of exact key names; no expert keys, no stacked/fused expert tensors, no `config.json` ingestion for per-checkpoint geometries. | `snapmind/loaders/safetensors.py` |
| Every layer assumes a `{"k", "v"}` cache entry. Default cache build hardcodes `n_layers=cfg.n_layers` and `head_dim=d_model//n_heads`. | `engine/generate.py:40-51`, `kv_cache/naive.py`, `kv_cache/base.py` |
| Block mask logic derives `cached_len` from `kv_cache.get("k")`; a no-KV layer has no way to signal "no cache". | `models/llama.py:42-50`, `models/mistral.py:55-66`, `layers/transformer_block.py:34-43` |
| `PrefixCache` stores/gathers only `{"k","v"}` per layer. | `kv_cache/prefix.py:152-204` |
| `kv_cache_bytes()` assumes standard per-head KV for every layer. | `core/planning.py:25-32` |
| Model forward is a flat `for i, layer in enumerate(self.layers)` with `kv_cache[i]`; no seam for shared weights, repeated blocks, or per-request loop count. | `models/llama.py:86-95`, `mistral.py:119-128`, `gpt2.py:25-34` |
| `GenerateEngine` has no per-request model options; indexer hooks assume `model.layers` is the execution order. | `engine/generate.py:67-103`, `215-291` |
| Speculative `advance()` / checkpointing only covers KV tensors; non-KV state (recurrent state, loop state) has no snapshot contract. | `kv_cache/base.py:70-141`, `engine/generate.py:166-206` |

Existing helpers worth keeping: `estimate_weight_bytes()` on a meta device already counts any
parameters a model constructs (so MoE weights are counted automatically once the config builds);
the four test categories (ABC contract, property, conformance, principle) fit the new components.

## Decisions to make first (ADRs)

1. **ADR 018 — Component dispatch for model internals.** Decide whether model blocks move fully
   onto `ATTENTION`/`NORM`/`PE`/`FFN` registries or stay per-file composed. Recommendation:
   add an `FFN` registry and route FFN construction through it now (dense, gated, moe); defer
   attention/norm dispatch to the hybrid refactor in Phase 3 so Phase 0/1 touches fewer files.
2. **ADR 019 — MoE layer contract.** `RouterABC`/registry, expert weight layout and local
   naming, routing semantics (inference-only, no aux load-balancing loss), dtype/accumulation
   rule, optional shared experts, per-layer sparse/dense selection, router stats surface.
3. **ADR 020 — Layer state contract and per-layer layer types.** `layer_types` config,
   per-layer cache entries that may be attention KV (`k`,`v`), opaque fixed state (`state`),
   or absent; how `KVCacheABC`/checkpointing/prefix cache/planner treat each.
4. **ADR 021 — Looped model seam.** Per-request loop count plumbing, last-loop KV caching
   semantics, loop conditioning, and how self-speculation (draft at `k=1`, verify at `k`) uses
   the existing `SpeculatorABC` seam.

Each ADR must carry an `## Invariants` section and should land before its phase starts.

## Phased plan

### Phase 0 — Foundations (small; no new architecture)

Goal: make FFN swap and layer-aware cache allocation possible without changing any existing
model's behaviour.

- **FFN registry.** Add `FFN` to `core/registry.py`; register `FeedForward` as `"dense"` and
  `GatedFeedForward` as `"gated"`; add `ModelConfig.feed_forward_type` (defaults per
  architecture in `ARCHITECTURE.register(...)`, not a global default that would change GPT-2
  or Llama). Route `LlamaTransformerBlock`/`MistralTransformerBlock`/`TransformerBlock` FFN
  construction through `FFN.create(...)` (keep constructor kwargs/behavior identical).
- **Config groundwork.** Add `MoEConfig` dataclass (nested conversion in `from_dict`) and
  `layer_types: tuple[str, ...] = ()` (empty = default dense for every layer) to
  `ModelConfig`; add `resolved_layer_types(cfg)` helper so cache/planner code has one owner
  for per-layer kind.
- **Layer-aware cache allocation.** `GenerateEngine._make_kv_cache()` should build cache
  entries from the resolved layer types (only attention layers get KV slots), and use
  `cfg.head_dim` when present instead of `d_model // n_heads`. Dense path must produce
  identical dicts/tensors to today.
- **Planner.** `kv_cache_bytes()` counts KV only for attention layers via the same helper.
- **Docs truthfulness.** Update `ARCHITECTURE.md` / README component ownership text to match
  what the registries actually dispatch.
- **Tests / exit criteria.** All existing tests pass; tiny dense logits bit-identical before
  and after; `plan` output unchanged for current architectures; ADR 018 accepted.

Effort: 1–2 days.

### Phase 1 — MoE core layer (pure PyTorch, dense-equivalent)

New files under `snapmind/layers/moe/` (or `layers/moe.py` + `router.py`):

- **`RouterABC(nn.Module)`** + `ROUTER` registry. First implementation `"topk_softmax"`:
  router linear (`d_model → n_experts`), softmax over experts, top-k selection, optional
  `norm_topk_prob` and `routed_scaling_factor`. Seed the ABC for later `"sigmoid_topk"` /
  grouped top-k (DeepSeek) without implementing them yet.
- **Expert MLP + sparse dispatch.** Per-expert gated/ungated MLP with `d_expert`; stack
  weights as `(n_experts, in, out)` tensors (compact, easy to index later for an expert
  cache) or per-expert modules — pick one in ADR 019 and document it. Dispatch only selected
  tokens per expert (gather by expert, compute, weighted scatter-add) — do **not**
  materialize the dense `tokens × experts` FFN output. Handle empty experts and row counts
  of any size (seq=1 decode and long prefill).
- **`SparseMoE` layer.** Router + experts + optional shared experts (`shared_experts`,
  `shared_expert_gate`) with output = routed output + shared output (gated if configured);
  returns hidden states; records optional route counts (`last_routing` / stats dict) for
  experiments, off the hot path by default.
- **`MoEConfig` fields (Phase 1 minimal set):** `n_experts`, `top_k`, `d_expert`,
  `router_type`, `norm_topk_prob`, `routed_scaling_factor`, `shared_experts=0`; per-layer
  selection via `layer_types` entries `"dense"` / `"moe"`.
- **Tests (all four categories):**
  - ABC contract for `RouterABC` / MoE layer.
  - Property: indices in range and unique per token; weights sum to 1 when normalized;
    permuting expert weights and router rows permutes outputs identically; `top_k ==
    n_experts` equals a dense concatenated-expert reference; `top_k=1` matches an explicit
    per-token Python reference; empty experts and batch/seq shapes; bf16 and fp32.
  - Conformance: tiny random-weight MoE model forward deterministic, logits finite, output
    shape; router load distribution sums to `tokens × top_k`.
  - Principle: sparse output equals dense reference within tolerance, and no full
    `(seq, n_experts, d_expert)` intermediate is allocated (guard with a small tracked
    allocation or simply assert equivalence on configs where materializing would OOM).
- **Exit criteria.** Tests pass; `tiny_moe_config` / `tiny_moe_model` fixtures exist.

Effort: 2–3 days.

### Phase 2 — First MoE model family, loader, planning, CLI

- **Model family file.** Add one MoE architecture reusing the existing Llama stack
  (GQA + RoPE + RMSNorm + gated experts). Candidate: **OLMoE-1B-7B** (Apache-2.0, 64 experts,
  top-8, no shared expert — simplest real checkpoint; see Open decisions). Register it via
  `ARCHITECTURE.register` with `model_type`, `hf_repo`, `hf_filename`, and default config.
  Also register a tiny synthetic MoE architecture (no HF repo) for tests/benchmarks so
  random-weight runs exercise routing.
- **Loader.** Extend `loaders/safetensors.py` with a remap for the new family:
  - `model.layers.{i}.mlp.gate.weight` → router gate weight;
  - per-expert `model.layers.{i}.mlp.experts.{j}.{gate,up,down}_proj.weight` → stacked
    `layers.{i}.mlp.experts.{gate,up,down}_proj` tensors (also accept HF fused layouts if
    the target repo uses them — verify against the actual checkpoint file list before
    implementing);
  - shared expert keys for later families (`mlp.shared_expert.*`, `mlp.shared_expert_gate.weight`);
  - tests: synthetic state dict round-trip through remap, exact missing/unexpected checks
    (loader CLI warning is not enough), sharded index path unchanged.
  - Optional but recommended: a tiny `config.json` reader (`huggingface_hub.hf_hub_download`
    → `ModelConfig` conversion per family) because MoE geometries vary per checkpoint; no
    `transformers` dependency.
- **Planning / CLI.** `estimate_weight_bytes` works via meta device — add tests proving
  router + expert params are counted; `kv_cache_bytes` counts attention layers only; `plan`
  notes MoE total vs active-style parameter split if cheap; `cli list` prints kind
  (`dense` / `moe`) and expert count.
- **Experiment log.** `docs/experiments/moe-ffn/` (README with paper/model ref, status,
  results.tsv with conditions, what the result does not show) and a tiny MoE benchmark row
  in `docs/benchmarks/` only after measuring; do not publish unsupported tok/s.
- **Exit criteria.** A tiny MoE model prefills and decodes end-to-end through
  `GenerateEngine`; loader remap covered by tests; `plan` runs on a MoE config without
  loading weights; ADR 019 accepted.

Effort: 2–4 days (loader/config the main unknown).

### Phase 3 — Per-layer layer types + layer-state contract (unblocks hybrid models)

Goal: layers other than full-attention KV layers are first-class.

- **`layer_types` resolution.** One ordered tuple per model (e.g. `"full_attention"`,
  `"sliding_attention"`, `"linear_attention"`, `"moe"`, `"mlp"`); dense models keep using
  their existing defaults. Mistral's model-wide `window_size` becomes a per-layer mask/cache
  parameter (existing `"sliding"` behavior preserved for Mistral defaults).
- **Layer state contract.** Generalize the per-layer cache dict:
  - attention layers: existing `{"k": tensor, "v": tensor}` (unchanged, all KV cache plugins
    still apply);
  - fixed-state layers: `{"state": tensor | dict}` owned by the layer via a small
    `StatefulLayerABC` (`init_state`, `forward_state`, `snapshot_state`, `restore_state`);
  - no-state layers: `None` entry / skipped.
  Define who owns state persistence: `KVCacheABC` implementations must clone/restore opaque
  tensor values in `snapshot`/`restore`/`fork` so speculative `advance()` works, or a
  companion `StateStore` is passed alongside; choose one in ADR 020.
- **Engine and cache refactor.**
  - `GenerateEngine._make_kv_cache()` builds per-layer entries from `resolved_layer_types`
    and asks the model/layers for state shapes (batch=1, device/dtype from model).
  - Block mask logic reads cached length only for attention layers; MLP-only layers skip
    masks. Use `cfg.head_dim` everywhere.
  - `PrefixCache`: only full-attention layers are cacheable; fail loudly (typed error) if
    asked to prefix-cache a model with state/no-KV layers until state prefixing is designed.
  - Indexer forward hooks still work for flat hybrid stacks (no change); looped stacks are
    Phase 5.
  - `core/planning.py`: `kv_cache_bytes` per layer type; state layers contribute fixed
    bytes (`state_dim × dtype`, batch 1 assumed); note the assumption in `plan` output.
- **Tests / exit criteria.** Tiny hybrid fixture (full attention + sliding + mlp-only +
  state layer) prefills and decodes matching a one-shot full forward with causal masking;
  snapshot/restore/advance preserves state layers; Mistral/GQA/MLA dense tests unchanged;
  planner test; ADR 020 accepted.

Effort: 3–5 days.

### Phase 4 — Fixed-state / linear-attention layer

- Implement one reference stateful mixer to prove the contract, then the concrete target:
  Dory2.0's **GDP (Gated DeltaProduct)** layer from `docs/research/dory2.md` as a
  model-internal mixer (`layers/recurrent/` or `layers/attention/linear/`), **not** an
  `AttentionABC` plugin (its API is state-based, not KV-masked attention).
- If GDP's equations need more lead time, land a minimal gated linear attention / delta-rule
  reference first to validate Phase 3, then swap in GDP.
- Conformance: recurrence matches the paper equations on a fixed random input; chunked
  prefill equals token-by-token recurrence; state snapshot/restore; bf16/fp32.
- Effort: 3–6 days.

### Phase 5 — Looped / weight-shared models (Dory2.0 end-to-end)

Follows `docs/research/dory2.md` borrowables 1–4:

- **Forward seam.** Extend `BaseModelABC.forward` with an optional per-request options
  object / `loop_count` kwarg (dense models ignore it) and thread it from
  `GenerateEngine.generate(..., loop_count=...)`, `EngineConfig`, and optionally the chat/
  OpenAI request field. Keep the default path unchanged.
- **Looped model.** Shared recurrent block executed `k` times with input re-injection,
  progress/budget conditioning (`τ = i/k`, `κ = k/K`, sinusoidal MLP, zero-init identity),
  adaptive-delta state update.
- **Last-loop KV caching.** Attention inside the shared block writes/overwrites by position
  each loop, so KV memory stays at one-loop size for any `k`; document the correctness
  trade-off from the research note.
- **Speculation.** Same-checkpoint loop-count drafting (draft at low `k`, verify at request
  `k`) through the existing `SpeculatorABC` seam, after base looped generation works.
- **Planner + tests.** Loop count does not change KV bytes estimate; logits for `k=1` match
  a plain single-pass reference; snapshot/advance correct with loops; benchmark fixture.
- **Exit criteria.** Dory2.0-shaped tiny fixture generates at `k=1..4` with memory invariant;
  ADR 021 accepted. Effort: 4–7 days.

### Phase 6 — Optional research extensions (not required)

- Pure-Python expert-cache policy prototype (Colibri demand-frequency admission + lease
  pinning from `docs/research/ssd-streaming-moe-engines.md`) as a `docs/experiments/` study
  on `PrefixCache`/expert store with fake tiers — no disk streaming.
- Router trace/record-replay helper for routing analysis (per layer/expert counts) built on
  Phase 1's stats surface.
- DeepSeek/Qwen MoE family variants: shared experts, sigmoid/grouped top-k, MLA+MoE block
  composition (MLA plugin already exists) — add only when a target checkpoint is chosen.
- MTP heads as a drafter plugin behind `SpeculatorABC`.

## Cross-cutting workstreams

- **ADRs / docs:** 018–021 as above; update `ARCHITECTURE.md` (component table, data flow),
  `README.md` status/features, `MEMORY.md`, and `PLAN.md` (link to this document). Every
  experiment gets `docs/experiments/<name>/` with conditions and "what this does not show".
- **Testing:** every new ABC gets a `test_base.py`; property tests for routers/MoE/state;
  conformance tests per model family; all fast tests random-weight with tiny dims; real
  checkpoint tests opt-in and marked slow.
- **Benchmark provenance:** while touching model loading, also add CPU thread count to
  `scripts/benchmark.py` provenance (already noted in the MoE-engines research note).
- **Licensing:** only adapt model configs/code from licensed sources (OLMoE Apache-2.0, etc.);
  record licence in research/experiment notes per `docs/research/README.md` convention.

## Sequencing and minimum path

| Step | Depends on | Deliverable |
|---|---|---|
| Phase 0 | — | FFN registry, config fields, layer-aware cache allocation, planner |
| Phase 1 | Phase 0 | `RouterABC`, top-k MoE layer, dense-equivalence tests |
| Phase 2 | Phase 1 | First MoE family + loader + planning/CLI + experiment log |
| Phase 3 | Phase 0 | `layer_types`, layer-state contract, hybrid-safe engine/cache/planner |
| Phase 4 | Phase 3 | First fixed-state mixer (GDP) |
| Phase 5 | Phase 3 (and Phase 4 for Dory2.0) | Looped model seam, last-loop KV, self-speculation |
| Phase 6 | Phase 2/3 | Optional cache-policy/routing experiments, extra MoE families |

**If only MoE is wanted**, Phases 0–2 are the minimum path (~1 week of focused work).
Phases 3–5 are required for any hybrid/recurrent/looped family and are independent of which
MoE model is chosen.

## Risks and mitigations

- **Registry wiring regressions** — change model internals to factory calls with logits
  snapshot tests on tiny configs and `scripts/benchmark.py ab` before/after; keep defaults
  per architecture, not global.
- **Loader layouts differ per checkpoint** — verify the actual HF file/index keys for the
  chosen checkpoint before writing the remap; tests use synthetic state dicts; fail loudly
  on missing router/expert keys instead of silently leaving random weights.
- **Sparse dispatch memory/perf** — per-expert gather/scatter avoids the dense `T×E`
  intermediate; property tests include sequence lengths that would blow up if materialized.
- **State + speculation/prefix cache correctness** — snapshots must clone state tensors;
  prefix cache refuses non-KV layers rather than silently dropping state.
- **Looped stacks break flat-layer assumptions** — engine/indexer/prefix cache all assume
  `kv_cache[i]` aligns with `model.layers`; Phase 5 isolates loop semantics behind the
  model seam and tests `k=1` equivalence.
- **Scope creep** — do not bundle quantization, SSD streaming, or native kernels; those are
  research notes, not prerequisites.

## Open decisions (need owner input before each phase)

1. **First real MoE checkpoint:** OLMoE-1B-7B (simple softmax top-k, no shared expert,
   Apache-2.0) recommended; alternative Qwen1.5-MoE-A2.7B (shared expert, more loader work).
2. **Dispatch scope in Phase 0:** FFN/router factory now + attention/norm dispatch during
   Phase 3 (recommended) vs full registry migration up front.
3. **Layer type representation:** single ordered `layer_types` tuple (recommended, matches
   Dory2.0 config) vs separate attention/FFN layer-type lists.
4. **Expert weight layout:** stacked `(E, in, out)` tensors (recommended for compactness
   and future cache experiments) vs `ModuleList` of experts.
5. **Priority after MoE:** Phase 3–4 (fixed-state/hybrid) or Phase 5 (looped Dory2.0) first?
   Phase 3 blocks both; Phase 4 is needed before Dory2.0, Phase 5 is independent otherwise.
