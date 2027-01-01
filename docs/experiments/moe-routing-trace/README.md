# MoE Routing Trace (record and replay expert routes)

## Reference

- ADR: [`docs/adr/019-moe-layer-contract.md`](../../adr/019-moe-layer-contract.md)
- Plan: [`docs/plans/non-dense-models.md`](../../plans/non-dense-models.md) Phase 6
- Related research: [`docs/research/ssd-streaming-moe-engines.md`](../../research/ssd-streaming-moe-engines.md)
  (routing locality is what expert-streaming engines exploit; this helper records
  actual routes for analysis)

## Goal

On top of `SparseMoE`'s opt-in routing stats, make per-layer expert routing
observable and replayable: record every MoE layer's `(indices, weights, counts)`
during forward passes and force a recorded route into a later forward (e.g. to
compare expert computations or isolate router effects).

## Implementation

- `snapmind/layers/moe/sparse_moe.py`:
  - `last_routing` now includes `indices` and `weights` payloads when
    `record_routing=True` (off by default); empty-token forwards record empty
    tensors.
  - `set_forced_routing(indices, weights)` / `clear_forced_routing()`; forced
    routing is one-shot, shape-checked against input tokens/top-k, and cast to
    the input dtype/device.
- `snapmind/layers/moe/trace.py`:
  - `RouteRecorder(model)` context manager enables `record_routing` on every
    `SparseMoE` module, attaches forward hooks, records `RouteRecord`s in call
    order, and restores previous flags on exit.
  - `per_layer()`, `last_forward()`, `reset()` helpers.
  - `replay_forward(model, routes, *args, **kwargs)` forces routes by module
    name for one forward and always clears them afterwards.
- Tests: `snapmind/tests/layers/moe/test_trace.py`.

## Results

Tiny MoE (`tiny-moe`: d_model=64, 2 layers, 4 experts, top-2), random weights:

| Experiment | Before | After |
|---|---|---|
| recorded layer calls per forward | n/a | 2 (`layers.0.mlp`, `layers.1.mlp`) |
| recorded counts sum per layer (2×4 tokens, top-2) | n/a | 16 |
| max abs logit diff: replay with router weights re-randomized | n/a | 0.0 |

## What this does not show

- No routing-quality or load-balance claims on real checkpoints; tests use random
  weights on a tiny model.
- No persistence/serialization format for traces (in-memory tensors only).
- Forced routing is one-shot and does not validate expert indices are in range
  beyond shape (callers replay recorded indices).
