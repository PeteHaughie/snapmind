# GDP Mixer (Gated DeltaProduct fixed-state linear attention)

## Reference

- Research note: [`docs/research/dory2.md`](../../research/dory2.md) §4 (GDP layers,
  `linear_*` config fields, weight contract) and §6 idea 6.
- Equation/weight-layout cross-check: NVIDIA-NeMo/Automodel Dory2 GDP reference
  (`nemo_automodel/components/models/dory2/gdp.py`,
  `tests/unit_tests/models/dory2/fixtures/generate_reference.py`), Apache-2.0,
  inspected on GitHub `main` 2027-01-01 (provenance there: vLLM Dory2 PR #69214).
- Plan: [`docs/plans/non-dense-models.md`](../../plans/non-dense-models.md) Phase 4
- Contract: [`docs/adr/020-layer-state-contract.md`](../../adr/020-layer-state-contract.md)

## Goal

Implement Dory2.0's Gated DeltaProduct mixer as a model-internal fixed-state layer
(`StatefulLayerABC`) — not an `AttentionABC` plugin — with stateful causal conv,
Householder delta-rule recurrence, gated group RMSNorm, and Dory2-compatible
parameter names/shapes, so HybridModel can run `linear_attention` layers with GDP.

## Implementation

- `snapmind/layers/recurrent/gdp.py`: `GatedDeltaProductMixer` and
  `GatedGroupRMSNorm`.
  - Projections (no bias): `v_proj` `(m*hv*vd, d_model)`, `k_proj` `(m*hk*kd, d_model)`,
    `q_proj` `(hk*kd, d_model)`, `z_proj` `(hv*vd, d_model)`, `b_proj` `(m*hv, d_model)`,
    `a_proj` `(hv, d_model)`; depthwise causal `conv1d` `(conv_dim, 1, width)`;
    `A_log`/`dt_bias` `(hv,)`; group `norm` weight `(hv*vd,)`; `out_proj`
    `(d_model, hv*vd)` — matching the Dory2 weight-map shapes.
  - Recurrence: `g = -exp(A_log) * softplus(a_proj(x) + dt_bias)` decays the state
    once per token; `beta = sigmoid(b_proj(x))`; `m` consecutive delta updates
    `S += beta * k (v - S^T k)^T` with L2-normalized keys/queries shared across
    value-head groups (`hv/hk` value heads per key head); readout
    `S^T q / sqrt(d_k)` times `silu(z_proj(x))`, then gated group RMSNorm + `out_proj`.
  - State payload: `{"recurrent": (B, hv, kd, vd), "conv": (B, width-1, conv_dim)}`
    stored in the layer cache entry `{"state": payload}`; state is fixed-size and
    sequence-invariant.
- `snapmind/core/config.py`: `GDPConfig` (Dory2 `linear_*` dimensions) and
  `ModelConfig.linear_attention_type` (`"gdp"` selects GDP for `linear_attention`
  layers; empty keeps the Phase 3 reference `LinearAttentionMixer`).
- `snapmind/models/hybrid.py`: `HybridBlock` builds GDP when configured; registered
  `tiny-hybrid-gdp` (`layer_types=("full_attention", "linear_attention", "mlp")`,
  hv=4, vd=8, hk=2, kd=8, width=4, m=3).
- Tests: `snapmind/tests/layers/recurrent/test_gdp.py` (parameter shapes, reference
  recurrence float32/float64, stateless vs initialized, chunked/token-wise equality,
  snapshot/restore, `m=1`, bf16, validation) and `test_hybrid.py` GDP integration +
  planner state bytes.

## Results

Tiny GDP mixer (d_model=32, hv=4, vd=8, hk=2, kd=8, width=4, m=3, random weights),
versus an explicit per-token/per-head reference transcription:

| Experiment | Before | After |
|---|---|---|
| max abs diff vs reference (float32, 2×5×32) | n/a | 0.0 |
| max abs diff vs reference (float64, 1×6×32) | n/a | 0.0 |
| chunked prefill vs one-shot (float32, 1×7×32) | n/a | 1.19e-07 |
| fixed state elements per layer (hv=4, kd=8, vd=8, conv width=4) | n/a | 736 |

## What this does not show

- No real Dory2.0 weights were loaded or run; equations/weight names were checked
  against the NVIDIA reference implementation and the research note, and tests use
  random weights.
- No performance claim: the recurrence and convolution loops are token-by-token
  Python loops for clarity (the reference GPU kernel path is out of scope by ADR 003).
- No Dory2 model file, loader remap, loop seam, loop conditioning, last-loop KV
  caching, or loop-count speculation yet — those are Phase 5.
- State planning is batch-1 only; bf16 numerics are checked only for shape/finiteness.
