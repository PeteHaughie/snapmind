# MoE FFN (Sparse Mixture-of-Experts)

## Reference

- OLMoE-1B-7B checkpoint contract: `allenai/OLMoE-1B-7B-0924` `config.json` and
  `model.safetensors.index.json`, verified 2027-01-01 (64 experts, top-8, no shared
  expert, `norm_topk_prob=false`, per-head Q/K RMSNorm).
- Plan: [`docs/plans/non-dense-models.md`](../../plans/non-dense-models.md) Phases 1–2
- ADR: [`docs/adr/019-moe-layer-contract.md`](../../adr/019-moe-layer-contract.md)

## Goal

Add token-choice sparse MoE feed-forward blocks to SnapMind's FFN registry, with a
pure-PyTorch per-expert sparse dispatch and stacked expert weights loadable from
standard per-expert HF safetensors keys, without changing dense model behaviour.

## Implementation

- `snapmind/layers/moe/base.py`: `RouterABC` contract.
- `snapmind/layers/moe/router.py`: `TopKSoftmaxRouter` registered as
  `ROUTER["topk_softmax"]` (float32 softmax, top-k, optional `norm_topk_prob` and
  `routed_scaling_factor`).
- `snapmind/layers/moe/experts.py`: `StackedExperts` with `(E, out, in)` parameters
  (gate/up `(E, d_expert, d_model)`, down `(E, d_model, d_expert)`), SiLU gating.
- `snapmind/layers/moe/sparse_moe.py`: `SparseMoE` registered as `FFN["moe"]`;
  active-expert grouping, token gather, weighted out-of-place scatter-add, optional
  always-on shared experts, opt-in `record_routing` counts.
- `snapmind/models/olmoe.py`: `OlmoeModel` (`olmoe`, `tiny-moe` architectures) reusing
  the Llama stack with optional per-head Q/K RMSNorm (`qk_norm` in `ModelConfig` and
  `GroupedQueryAttention`) and MoE FFN via `build_ffn(config)`.
- `snapmind/loaders/safetensors.py`: `_remap_olmoe` maps router gate and stacks
  per-expert `gate_proj`/`up_proj`/`down_proj`; partial expert sets raise.
- Planner: `plan_memory` notes all-expert weight counting for MoE configs.
- CLI: `list` shows `moe (N experts, top-k)` for MoE architectures.

## Results

Correctness-only so far; no throughput benchmark has been run (and none is claimed).
Random-weight tiny MoE (`d_model=8, d_ff=16, n_experts=6`, float32), difference between
sparse dispatch and the explicit per-token reference in
`snapmind/tests/layers/moe/test_sparse_moe.py`:

| Experiment | Before | After |
|---|---|---|
| max abs error vs explicit reference, top_k=1 | n/a | 1.46e-11 |
| max abs error vs explicit reference, top_k=2 | n/a | 2.18e-11 |
| max abs error vs explicit reference, top_k=3 | n/a | 2.91e-11 |

## What this does not show

- Nothing about numeric behaviour of real OLMoE weights or expert routing quality; the
  tests use random weights on tiny dimensions (the `olmoe` real checkpoint was not
  downloaded or run).
- No latency, memory, or throughput claim; sparse dispatch is implemented for
  correctness and clarity, not speed, and is not benchmarked.
- No training / load-balancing loss; routers are inference-only.
- No shared-expert gating, sigmoid/grouped top-k routers, or hybrid/parent attention
  variants yet.
