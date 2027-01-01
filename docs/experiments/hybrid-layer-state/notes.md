# Hybrid Layer State — implementation notes

- 2027-01-01: Phase 3 implemented on `feature/support-multiple-model-architectures`.
  - Per-layer cache entries: `{"k","v"}` (KV), `{"state": payload}` (fixed state),
    or `None` (no attention/state).
  - `NaiveKVCache` is the first cache with `supports_layer_state = True`; it deep
    clones opaque entries on snapshot/restore/fork and counts state tensor bytes.
  - `GenerateEngine._make_kv_cache()` injects state entries via
    `model.init_layer_state(i, 1, device, dtype)`; `HybridModel` delegates to
    `HybridBlock.init_state` -> mixer `LinearAttentionMixer.init_state`.
  - Sliding mask convention in `HybridBlock` is "query attends at most window_size
    keys including itself" and is shared between prefill/suffix/decode; note this
    differs by one token from `create_suffix_causal_mask(window_size=...)` used by
    the existing Mistral block (left unchanged).
  - `PrefixCache` guard: construction raises `PrefixCacheUnsupportedError` when a
    model has any non-full-attention layer.
  - Planner: `estimate_state_bytes` uses a meta-device model at batch 1; for dense
    models `state_bytes == 0`.
- Follow-ups: GDP mixer (Phase 4), state support in other cache plugins, state-aware
  prefix caching, batch-aware state planning.
