# Looped Inference — implementation notes

- 2027-01-02: Phase 5 implemented on `feature/support-multiple-model-architectures`.
  - Forward seam: `loop_count` added to model forwards, prefill/decode helpers and
    GenerateEngine.generate; kwargs only passed when non-None so existing
    monkeypatched forwards keep working.
  - Dory2Model equations transcribed from NVIDIA-NeMo/Automodel Dory2 reference
    (Apache-2.0, 2027-01-01) and `docs/research/dory2.md`; weight names match the
    released checkpoint map (local names in `state_dict` align after `_remap_dory2`).
  - `layer_types` from the released BF16 config: 52 entries, full attention at
    indices 5, 12, 19, 26, 33, 42; 23 linear_attention + 23 mlp.
  - Last-loop KV: recurrent attention captures `base_len` before loops, appends on
    first loop, overwrites `[base_len, base_len + T)` on later loops; KV length
    after T tokens is T independent of k.
  - Per-loop GDP state: recurrent GDP layers initialize `{"loops": [...]}` of
    length `max_loops`; each loop uses its own proxy slot and writes back.
    Planner `estimate_state_bytes` counts all loop slots automatically.
  - LoopSpeculator drafts at `draft_loops` with a fresh NaiveKVCache initialized
    via `init_layer_cache_entries`; speculative baseline equivalence tested at
    loop_count=1.
  - Outcome from the tiny fixture: reference diff 0.0 for k=1..4, KV memory
    equal across k, planned state 17,664 B, KV 3,072 B (seq 8).
- Follow-ups: real Dory2 weight smoke test, per-loop KV cache mode, stochastic
  loop-draft verification, loop-aware prefix caching, benchmark latency/TTFT
  vs k.
