# MoE Routing Trace — implementation notes

- 2027-01-02: Phase 6 subset implemented.
  - `route_routing` debug payload adds `indices`/`weights` only when enabled;
    existing counts/tokens preserved.
  - `RouteRecorder` hooks `SparseMoE.forward`; module names come from
    `model.named_modules()` so replay works for any model stacking SparseMoE.
  - `replay_forward` sets forced routes then clears in `finally`; forced routes
    are consumed by the next `SparseMoE.forward` even if clear is missed.
  - Result: routing recorded per layer and exact logit replay with perturbed
    router weights (max abs diff 0.0 on tiny-moe).
- Follow-ups: optional trace serialization (safetensors/npz), multi-call replay
  queues for decode loops, aggregate routing histograms across prompts.
