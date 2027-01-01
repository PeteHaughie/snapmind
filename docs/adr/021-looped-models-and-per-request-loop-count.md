# ADR 021: Looped Models and Per-Request Loop Count

## Status

Accepted

## Context

Dory2.0 is a weight-shared looped hybrid: one checkpoint runs an input block
once, a recurrent block `k` times (adaptive-delta state updates + loop
conditioning), and an output block once, with `k ∈ {1..4}` selected per request
(see `docs/research/dory2.md`). SnapMind's `BaseModelABC.forward` had no
per-request model controls, `GenerateEngine` had no way to pass one, and the
existing cache/KV wiring could not represent per-loop fixed state or last-loop
KV overwrite semantics.

## Decision

1. **Forward seam.** Add optional `loop_count: int | None = None` to
   `BaseModelABC.forward` and all model forwards (dense/hybrid models ignore
   it). `prefill`, `decode_step`, and all internal `GenerateEngine` forwards
   pass `loop_count` only when it is not `None`, preserving monkeypatched /
   legacy forward signatures. `EngineConfig.loop_count` is the default;
   `GenerateEngine.generate(..., loop_count=...)` overrides per request, and
   `ChatRequest` / `PreparedChat` / CLI `--loop-count` thread it through serving.
2. **Dory2 model** (`snapmind/models/dory2.py`): `Dory2Model` with
   `Dory2Layer`, `Dory2Attention` (NoPE GQA, `o_proj` naming), `Dory2MLP`
   (`up_proj`/`down_proj`, squared-ReLU), `Dory2RMSNorm` (FP32 RMS),
   `Dory2LoopConditioning`, `Dory2LoopConditioner`, `Dory2LoopSeam`, and
   `Dory2StateUpdate`, matching the released checkpoint weight names/shapes and
   the NVIDIA-NeMo/Automodel Dory2 reference equations. Registered `dory2`
   (52 layers, 14/24/14 split, `n_recurrent_loops=4`, `layer_types` from the
   released `config.json`, GDP 96×32/8×64, width 4, m=3) and `tiny-dory2`
   (9 layers, 3/3/3, 32 hidden) architectures. `recurrent_kv_cache_mode` must be
   `"last_loop"`; `"per_loop"` raises `NotImplementedError`.
3. **Loop state.** Input/output GDP layers use one fixed-state payload; every
   recurrent GDP layer stores one payload per possible loop
   (`{"state": {"loops": [...]}}`, length `max_loops`) so incremental decode
   keeps independent recurrence state per loop. `Dory2Model.init_layer_state`
   returns those entries; the engine's generic cache initialization wires them.
4. **Last-loop KV caching.** Recurrent full-attention layers share one KV cache
   per layer. `Dory2Model.forward` captures each layer's cache length before the
   loop starts and passes it as `write_start`; `Dory2Attention` appends when the
   cache is empty/at the captured length and overwrites positions
   `[write_start, write_start + T)` on later loops. KV memory is independent of
   `k`; earlier tokens are seen with their final-loop K/V (the documented
   ~last-loop approximation vs per-loop caching). Input/output attention layers
   append once per call.
5. **Loop count resolution.** `loop_count` defaults to
   `EngineConfig.loop_count` or `Dory2Model.default_loop_count` and is validated
   in `[1, max_loops]`. Conditioning uses `tau = (step+1)/loops` (clamped to 1)
   and `budget = min(loops, loop_conditioning_max_loops) / loop_conditioning_max_loops`.
6. **Self-speculation.** `LoopSpeculator` (`SPECULATOR["loop"]`) drafts greedily
   with the same checkpoint at `draft_loops` using a fresh layer cache built with
   `init_layer_cache_entries`; the engine verifies at the request's
   `loop_count` through the existing speculative loop.
7. **Loader.** `_remap_dory2` maps the released checkpoint names (`model.embed_tokens`,
   `model.layers.*`, `model.loop_conditioner.*`, `model.loop_seam.*`,
   `model.state_update.*`, `model.norm_f`, `lm_head`) to local module paths.
8. **Planner.** `estimate_state_bytes` already sums state payloads via
   `init_layer_state`; for Dory2 it therefore counts one state per input/output
   GDP layer and `max_loops` states per recurrent GDP layer (batch 1).

## Invariants

- Dory2 forward matches a functional transcription of the paper/reference
  equations (loop seam, conditioning, state update, last-loop attention, GDP,
  squared-ReLU MLP) for `k = 1..4` on tiny models.
- Single-call prefill matches a stateless forward for all `k`; incremental
  cached decode matches one-shot forward for `k = 1` (last-loop vs per-loop
  equivalence holds at one loop; for `k > 1` decode follows last-loop semantics).
- KV cache length for every attention layer after processing `T` tokens is `T`
  regardless of `k`; cache memory usage is equal for `k = 1..4`.
- Recurrent GDP layers keep one independent state per loop; snapshot/restore
  through `NaiveKVCache` restores all loop states (nested dict/list cloning).
- `LoopSpeculator.propose` equals plain greedy decode at `draft_loops`;
  speculative generation equals baseline at `loop_count = 1`.
- Dense/hybrid models and existing tests are unchanged when `loop_count` is
  omitted; `"per_loop"` and invalid loop counts / splits raise clearly.

## Consequences

- Real Dory2.0 BF16 weights can be loaded through the existing safetensors
  loader with the `dory2` remap (not downloaded/run in the default test suite).
- `per_loop` KV caching, state-aware prefix caching for looped models, stochastic
  loop-draft rejection sampling, and benchmark throughput claims remain
  explicit follow-ups (Phase 6 / future work).
- Last-loop incremental decoding is intentionally not bit-identical to per-loop
  one-shot generation for `k > 1`; this mirrors the model card's documented
  last-loop trade-off.

## References

- `docs/research/dory2.md`, `docs/plans/non-dense-models.md` Phase 5
- NVIDIA-NeMo/Automodel Dory2 GDP/forward reference (Apache-2.0, inspected 2027-01-01)
- `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` `config.json` (2027-01-01)
- ADRs 020 (layer state), 019 (MoE), 016 (speculative seam)
