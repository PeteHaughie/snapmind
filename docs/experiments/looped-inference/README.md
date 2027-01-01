# Looped Inference (Dory2 per-request loop count, last-loop KV)

## Reference

- Research note: [`docs/research/dory2.md`](../../research/dory2.md) §2–§4, §6 ideas 1–5
- Reference equations: NVIDIA-NeMo/Automodel Dory2 GDP/forward reference
  (`generate_reference.py`, `layers.py`; Apache-2.0, inspected 2027-01-01) and the
  released `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` `config.json`.
- Plan: [`docs/plans/non-dense-models.md`](../../plans/non-dense-models.md) Phase 5
- ADR: [`docs/adr/021-looped-models-and-per-request-loop-count.md`](../../adr/021-looped-models-and-per-request-loop-count.md)

## Goal

Support looped weight-shared models end to end: per-request loop count through
model/engine/serving, a Dory2-style looped hybrid (input block → latent recurrent
block × k → output block) with adaptive-delta state updates and loop
conditioning, per-loop GDP state, last-loop KV caching, planner accounting, and
same-checkpoint loop drafting.

## Implementation

- `snapmind/models/dory2.py`: `Dory2Model` + `Dory2Layer`, `Dory2Attention`
  (NoPE GQA with overwrite-by-position KV), `Dory2MLP` (squared ReLU),
  `Dory2RMSNorm`, `Dory2LoopConditioning`, `Dory2LoopConditioner`,
  `Dory2LoopSeam`, `Dory2StateUpdate`; registered `dory2` (52 layers from the
  released config) and `tiny-dory2` (9 layers, 3/3/3).
- `snapmind/core/config.py`: loop fields on `ModelConfig` (`n_input_layers`,
  `n_recurrent_layers`, `n_output_layers`, `n_recurrent_loops`,
  `loop_conditioning_hidden_size`, `loop_conditioning_max_loops`,
  `loop_adapter_rank`, `loop_input_mixing`, `recurrent_kv_cache_mode`) and
  `EngineConfig.loop_count`.
- `snapmind/engine/generate.py`, `prefill.py`, `decode.py`: optional
  `loop_count` threaded through prefill/decode/speculative forwards (omitted
  when `None` to preserve legacy signatures).
- `snapmind/engine/layer_cache.py`: shared layer-cache entry initializer used by
  the engine and `LoopSpeculator`.
- `snapmind/engine/speculative.py`: `LoopSpeculator` (`SPECULATOR["loop"]`)
  drafting with the same checkpoint at `draft_loops`.
- Serving: `ChatRequest.loop_count` → `PreparedChat.loop_count` →
  `engine.generate(loop_count=...)`; CLI `generate --loop-count`.
- Loader: `_remap_dory2` maps released checkpoint names to local modules.
- Tests: `snapmind/tests/models/test_dory2.py`.

## Results

Random-weight `tiny-dory2` (d_model=32, 9 layers = 3/3/3, GDP hv=4/vd=8/hk=2/kd=8,
width=4, m=3, loop hl=16, rank=8, float32, seed=1), 5-token input:

| Experiment | Before | After |
|---|---|---|
| max abs diff vs functional reference, loop_count=1..4 | n/a | 0.0 (all four) |
| KV cache memory after 5 tokens, loop_count=1 vs 2/3/4 | n/a | 19,584 B for every k (num_tokens=15 across 3 KV layers) |
| planned state bytes (batch=1, float32) | n/a | 17,664 (GDP 736×6: input 1 + output 1 + 4 loop states) |
| planner KV cache bytes (seq=8) | n/a | 3,072 |

## What this does not show

- No real Dory2.0 checkpoint was downloaded or run; equations follow the
  reference and released config, tests use a tiny random-weight model.
- No accuracy claim for looping or last-loop caching; the last-loop vs per-loop
  trade-off is a model property.
- Incremental cached decode matches one-shot generation exactly at `loop_count=1`;
  for `k > 1` last-loop decoding intentionally follows last-loop semantics
  (earlier tokens' final-loop K/V), which is not bit-identical to per-loop
  parallel generation.
- No speedup claim for `LoopSpeculator` (pure-Python drafting uses sequential
  calls); `"per_loop"` KV caching, stochastic loop-draft rejection sampling, and
  loop-aware prefix caching are not implemented.
