# ADR 019: MoE Layer Contract (Router, Stacked Experts, Sparse Dispatch)

## Status

Accepted

## Context

Phase 1–2 of `docs/plans/non-dense-models.md` add sparse mixture-of-experts support.
SnapMind is pure Python/PyTorch (ADR 003) and values readable, swappable components
(ADR 001) with correctness before speed. The existing FFN registry (ADR 018) gives a
seam, but MoE needs decisions on routing semantics, expert weight layout, sparse
dispatch, and checkpoint naming so that model families (first target: OLMoE-1B-7B,
verified against `allenai/OLMoE-1B-7B-0924` `config.json` and weight index on
2027-01-01) share one contract.

## Decision

1. **Router seam.** Add `RouterABC` (`snapmind/layers/moe/base.py`) and a `ROUTER`
   registry. Registered router `"topk_softmax"` computes softmax over all experts in
   float32, selects top-k, optionally renormalizes (`norm_topk_prob`), multiplies by
   `routed_scaling_factor`, and returns `(indices, weights)` of shape `(N, top_k)`
   with weights in the input dtype.
2. **Expert weight layout.** `StackedExperts` stores every expert of a layer in three
   parameters with a leading expert axis, in HF `nn.Linear` order:
   `gate_proj`/`up_proj` `(E, d_expert, d_model)` and `down_proj`
   `(E, d_model, d_expert)`. Experts use SiLU gating matching `GatedFeedForward`.
3. **Sparse dispatch.** `SparseMoE` (registered in `FFN` as `"moe"`) routes tokens,
   groups routes by active expert (`argsort` on flattened expert ids), gathers token
   rows per expert, runs only that expert, scales by the gate weight, and scatter-adds
   with out-of-place `index_add`. It never materializes outputs for all experts.
   `top_k == n_experts` is equivalent to a weighted dense sum. Optional
   `shared_experts` are always-on experts added to the routed result. Optional
   `record_routing=True` stores `{"expert_counts", "tokens"}` in `last_routing`;
   recording is off by default. Inference only: no auxiliary load-balancing loss.
4. **Config wiring.** `ModelConfig.moe` (`MoEConfig`) drives `build_ffn(config)` when
   `feed_forward_type == "moe"`. Dense/gated families are unaffected.
5. **Model family and loader.** `OlmoeModel` subclasses `LlamaModel`, adding optional
   per-head Q/K RMSNorm (`qk_norm`) before RoPE. `"olmoe"` (HF
   `allenai/OLMoE-1B-7B-0924`) and synthetic `"tiny-moe"` are registered. The
   safetensors loader remaps `model.layers.i.mlp.gate.weight` to
   `mlp.router.gate.weight` and stacks per-expert `experts.j.{gate,up,down}_proj`
   into the stacked tensors; a partial expert set raises `ValueError` instead of
   silently leaving random experts.
6. **Planner.** `plan_memory` notes that MoE weight bytes count all experts while only
   a routed subset is active per token.

## Invariants

- Router indices are in `[0, n_experts)` and unique per token; weights sum to 1 when
  `norm_topk_prob=True` (scaled by `routed_scaling_factor`).
- Sparse MoE output matches the explicit per-token reference (`_reference_moe`) within
  float32 tolerance for any `top_k` in `[1, n_experts]`; `top_k == n_experts` matches
  the dense weighted sum; permuting expert weights and router rows permutes no output.
- No forward path allocates a `(tokens, n_experts, d_expert)` intermediate.
- Unknown router/FFN keys raise `RegistryError`; invalid `top_k`/`n_experts`/
  `shared_experts` raise `ValueError`.
- Loading an OLMoE checkpoint requires all `n_experts` expert tensors per projection
  or raises; every non-RoPE-buffer weight maps with zero missing/unexpected keys.
- Dense GPT-2/Llama/Mistral behaviour and checkpoints are unchanged.

## Consequences

- New routers (sigmoid/grouped top-k, shared-expert gates) extend `ROUTER`; new MoE
  families reuse `SparseMoE` + `StackedExperts` and only add a model file and loader
  remap.
- Real-checkpoint integration (`olmoe` weights download/run) is opt-in and not run in
  the default test suite; tests use synthetic state dicts on a tiny model.
- `OlmoeModel` currently inherits `LlamaModel`'s forward; later per-layer `layer_types`
  and hybrid/layer-state work (Phase 3) can introduce a dedicated MoE block path
  without changing the MoE layer contract.
- Shared-expert gating and Qwen/DeepSeek routing variants are follow-ups, not part of
  this contract.

## References

- `docs/plans/non-dense-models.md` Phases 1–2
- ADR 018 (FFN registry and component dispatch)
- ADR 003 (PyTorch-only backend)
- Verified checkpoint contract: `allenai/OLMoE-1B-7B-0924` `config.json`,
  `model.safetensors.index.json` (2027-01-01)
