# MoE FFN — implementation notes

- 2027-01-01: Phase 1–2 implemented on `feature/support-multiple-model-architectures`.
  - Router: float32 softmax over all experts then top-k; weights cast back to input
    dtype. `norm_topk_prob` renormalizes; `routed_scaling_factor` multiplies.
  - Dispatch: `argsort` flattened expert ids, `unique_consecutive` active experts,
    gather token rows with `index_select`, run expert, scale, `index_add` (out-of-place
    so autograd works in the gradient test; inference runs under `no_grad` through
    `GenerateEngine`).
  - Stacked expert layout matches HF per-expert linear order; loader stacks `(E, out, in)`.
  - OLMoE checkpoint check: `model.layers.i.mlp.gate.weight` → router gate;
    `self_attn.q_norm`/`k_norm` are per-head RMSNorm weights of shape `head_dim`
    (128 for OLMoE-1B-7B); applied after head split, before RoPE.
  - `plan_memory` now uses `ModelConfig.from_dict` so nested `moe`/`layer_types`
    survive dict overrides.
- Open follow-ups: real-checkpoint smoke test (download opt-in), shared-expert gate,
  sigmoid/grouped top-k routers, optional `config.json` reader, throughput benchmark.
