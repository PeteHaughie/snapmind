# Hybrid Layer State (per-layer `layer_types` + fixed-state contract)

## Reference

- Plan: [`docs/plans/non-dense-models.md`](../../plans/non-dense-models.md) Phase 3
- ADR: [`docs/adr/020-layer-state-contract.md`](../../adr/020-layer-state-contract.md)
- Research: [`docs/research/dory2.md`](../../research/dory2.md) (hybrid GDP + attention
  layer stacks, fixed-state layers)

## Goal

Make layers other than full-attention KV layers first-class: per-layer attention/mixer
kind via `LayerSpec`, a fixed-state layer contract (`StatefulLayerABC`) carried in the
per-layer cache dict, engine allocation of state entries, a hybrid block/model, and
planner accounting — without changing dense models or KV cache plugins.

## Implementation

- `snapmind/core/state.py`: recursive `clone_state_value` / `state_nbytes` helpers.
- `snapmind/layers/state.py`: `StatefulLayerABC` (`init_state`, `forward`,
  `snapshot_state`, `restore_state`).
- `snapmind/layers/recurrent/linear_attention.py`: `LinearAttentionMixer`, a minimal
  causal linear-attention reference with fixed `(B, H, d_k, d_v)` state.
- `snapmind/models/hybrid.py`: `HybridBlock` (full/sliding attention, linear mixer,
  or MLP-only) and `HybridModel`, registered as `tiny-hybrid` with
  `layer_types=("full_attention", "sliding_attention", "linear_attention", "mlp")`.
- `snapmind/kv_cache/naive.py`: `supports_layer_state = True`; opaque `{"state": ...}`
  and `None` layer entries preserved by snapshot/restore/fork, skipped by
  store/fetch/evict, counted in `memory_usage()`.
- `snapmind/engine/generate.py`: `_make_kv_cache()` initializes state layers from
  `model.init_layer_state(...)`, sets no-attention layers to `None`, rejects caches
  without state support; `PrefixCache` rejected for non-full-attention models with
  `PrefixCacheUnsupportedError`.
- `snapmind/core/planning.py`: `estimate_state_bytes()` (meta device, batch=1),
  `MemoryPlan.state_bytes`, total includes state bytes; CLI prints state line.
- Tests: `snapmind/tests/models/test_hybrid.py`, `snapmind/tests/layers/test_state.py`,
  `snapmind/tests/kv_cache/test_naive.py`, `snapmind/tests/test_planning.py`.

## Results

Random-weight `tiny-hybrid` (d_model=32, n_layers=4, d_ff=64, window=2, float32,
seed=1), 7-token sequence, max abs logit difference versus one-shot full forward:

| Experiment | Before | After |
|---|---|---|
| Incremental prefill(4) + decode(3) max abs diff | n/a | 3.58e-07 |
| Prefill(3) + suffix chunk(3) max abs diff | n/a | 4.17e-07 |
| State bytes for linear_attention layer (batch=1, float32) | n/a | 1024 |

## What this does not show

- Nothing about real weights or model quality; `LinearAttentionMixer` is a minimal
  reference layer, not the Dory2.0 GDP mixer (Phase 4).
- No performance claim: `LinearAttentionMixer` loops token-by-token in Python for
  clarity, not speed, and the hybrid block keeps full KV for sliding layers and
  masks instead of evicting.
- No support yet for fixed-state layers in PagedKVCache/TieredKVCache/SlidingWindow
  or for PrefixCache with non-full-attention layers (rejected loudly).
- Batch > 1 state planning is not modeled (`estimate_state_bytes` assumes batch 1).
