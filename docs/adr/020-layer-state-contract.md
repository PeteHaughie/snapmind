# ADR 020: Per-Layer Layer Types and Layer-State Contract

## Status

Accepted

## Context

Non-dense model families mix layer kinds in one stack: full attention, sliding
attention, fixed-state mixers (linear attention / SSM / GDP), and MLP-only layers
(e.g. Dory2.0's `layer_types`).  Today every SnapMind cache plugin and block
assumes each layer has a `{"k", "v"}` entry, the planner assumes seq-scaled KV for
every layer, and `PrefixCache` assumes full attention on every layer.  Phase 3 of
`docs/plans/non-dense-models.md` needs a contract for per-layer mixer kind and
fixed state that does not break existing dense models or KV cache plugins.

## Decision

1. **Layer specs.** `ModelConfig.layer_types` (already added in Phase 0) resolves
   to one `LayerSpec` per layer via `resolved_layer_types(cfg)`.  Attention kinds
   are `"full_attention"`, `"sliding_attention"`, `"linear_attention"` (fixed
   state, no KV), and `"none"`; FFN kinds are `"dense"` / `"moe"`.
2. **Per-layer cache entries.** The `kv_cache` dict passed to models maps each
   layer index to:
   - `{"k": tensor|None, "v": tensor|None}` for KV attention layers;
   - `{"state": payload}` for fixed-state layers, where payload is a tensor or a
     nested dict/list/tuple of tensors;
   - `None` for layers with no attention/state (`attention == "none"`).
3. **Stateful layer ABC.** `StatefulLayerABC` (`snapmind/layers/state.py`) defines
   `init_state(batch_size, device, dtype)`, `forward(x, layer_state=None,
   position_ids=None)` (updates `layer_state["state"]`), and
   `snapshot_state` / `restore_state` using recursive deep clones from
   `snapmind/core/state.py`.  `LinearAttentionMixer`
   (`snapmind/layers/recurrent/linear_attention.py`) is the first reference
   implementation (fixed `(batch, heads, head_dim, head_dim)` state, causal
   recurrence).
4. **Engine allocation.** `GenerateEngine._make_kv_cache()` resolves layer specs
   and injects initial entries: `{"state": model.init_layer_state(i, 1, device,
   dtype)}` for `linear_attention` layers and `None` for `none` layers.  A model
   with state layers requires a cache with `supports_layer_state = True`;
   `NaiveKVCache` implements this and treats state entries as opaque for
   snapshot/restore/fork, skipping them in `evict`/`fetch`, and counting their
   bytes in `memory_usage()`.  Other cache plugins keep `False` for now and the
   engine raises `TypeError` early.
5. **Hybrid block/model.** `HybridBlock` (`snapmind/models/hybrid.py`) builds a
   GQA layer for full/sliding attention, a `LinearAttentionMixer` for
   `linear_attention`, or no mixer for `none`, plus a per-layer FFN from
   `spec.ffn`.  `HybridModel` loops layers, passing `kv_cache.get(i)` so `None`
   entries are safe, and implements `init_layer_state`.  `tiny-hybrid` is
   registered with `layer_types=("full_attention", "sliding_attention",
   "linear_attention", "mlp")`.
6. **Prefix cache guard.** `PrefixCache` remains valid only for all-full-attention
   models.  `GenerateEngine` raises `PrefixCacheUnsupportedError` (a
   `ValueError`) at construction when `prefix_cache` is supplied for a model with
   sliding/linear/no-attention layers.
7. **Planner.** `kv_cache_bytes()` counts only KV layers; new
   `estimate_state_bytes()` builds the model on a meta device and sums
   `init_layer_state` payloads for `linear_attention` layers at batch 1.
   `MemoryPlan` gains `state_bytes`; `total_bytes = weights + kv + state`; the
   plan notes batch=1 state assumption.  Dense models have `state_bytes == 0`.

## Invariants

- Cached prefill + per-token decode (and chunked suffix prefill) of a hybrid
  model matches a one-shot full forward within float32 tolerance for every
  layer kind.
- `NaiveKVCache.snapshot`/`restore`/`fork` deep-clone state payloads; mutating a
  live state after snapshot and restoring yields the snapshotted values;
  `advance().abort()` restores fixed state as well as KV.
- State-layer entries never reach KV `store`/`fetch`/`evict` paths; storing into
  a state entry raises `RuntimeError`; `None` entries are skipped.
- `PrefixCacheUnsupportedError` is raised for hybrid models before any
  generation; existing all-full-attention prefix tests still pass.
- Dense GPT-2/Llama/Mistral/OLMoE behaviour, memory plans, and checkpoint state
  are unchanged (`state_bytes == 0`).

## Consequences

- Dense models and existing KV cache plugins are unaffected; `NaiveKVCache` is
  the first cache supporting fixed state.  Paged/tiered/sliding caches can adopt
  the opaque-entry convention later or remain KV-only.
- Hybrid models can already be built and tested through `tiny-hybrid`; Phase 4 adds
  Dory2.0's GDP as `GatedDeltaProductMixer` (`linear_attention_type="gdp"`,
  `GDPConfig`, `tiny-hybrid-gdp`) on the same `{"state": ...}` contract, keeping the
  reference `LinearAttentionMixer` as the default.
- Prefix caching with sliding/state layers needs a separate design (state-aware
  prefix snapshots) and is rejected loudly until then.
- State memory estimation assumes batch 1 and sequences are not reflected in
  state bytes (fixed-state layers are sequence-invariant by design).

## References

- `docs/plans/non-dense-models.md` Phase 3
- ADR 018 (FFN registry and config groundwork), ADR 019 (MoE contract)
- `docs/research/dory2.md` (hybrid GDP + attention layer stack)
