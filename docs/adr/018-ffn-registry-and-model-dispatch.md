# ADR 018: FFN Registry and Component Dispatch for Model Internals

## Status

Accepted

## Context

SnapMind's registries (`ATTENTION`, `NORM`, `PE`, `ACTIVATION`, `KV_CACHE`, …)
exist so components can be swapped by changing a `ModelConfig` string, but model
blocks currently instantiate concrete classes directly (`GroupedQueryAttention`,
`RMSNorm`, `GatedFeedForward`, `FeedForward`). No model or layer code calls a
registry's `.create()`, so the "everything is a plugin" claim does not hold along
the model path.

Supporting MoE and other non-dense architectures requires swapping the
feed-forward block (dense vs gated vs MoE) per model and per layer without
duplicating model families, while leaving dense model behaviour unchanged.
Migrating attention, normalization and positional encoding dispatch at the same
time would touch every model block and mix two risks (behaviour changes and new
architecture support).

## Decision

1. Add `FFNBase` (`snapmind/layers/ffn_base.py`), an `nn.Module` ABC with the
   contract `forward(x) -> x` preserving shape and constructor keyword arguments
   `(d_model, d_ff, dropout=0.0)`.
2. Add an `FFN` registry (`snapmind/core/registry.py`). Register the built-in
   implementations: `FeedForward` as `"dense"` and `GatedFeedForward` as
   `"gated"`.
3. Add `snapmind/layers/ffn.py` as the FFN composition root. Importing it
   registers the built-in FFN plugins; `create_ffn(ffn_type, ...)` dispatches
   through `FFN.create`.
4. Add `ModelConfig.feed_forward_type: str = ""`. An empty value means "use the
   model family default": `"dense"` for GPT-2 blocks, `"gated"` for
   Llama/Mistral blocks. Each `ARCHITECTURE` default config sets the explicit
   value for wired CLI/model construction; model blocks resolve the empty-string
   fallback so directly constructed `ModelConfig`s keep current behaviour.
5. Model blocks build their FFN through `create_ffn(...)`. Attention, norm and
   positional encoding dispatch stay per-file for now; they will be migrated
   together with the per-layer `layer_types` / layer-state work.

This ADR does not add MoE itself. It establishes the seam MoE will register into
(`"moe"`) and the config fields (`MoEConfig`, `layer_types`) it needs.

## Invariants

- Default-config dense models (GPT-2, Llama, Mistral, Ministral) produce the
  same parameters, weight names, and logits as before this change.
- `FFN.list()` contains `"dense"` and `"gated"` after importing
  `snapmind.layers.ffn`; `create_ffn("unknown", ...)` raises `RegistryError`.
- An empty `feed_forward_type` never changes an existing model family's default
  block type.
- Registered FFN implementations subclass `FFNBase` and accept
  `(d_model, d_ff, dropout=0.0)`.

## Consequences

- Adding an FFN variant (e.g. `"moe"`) is a new file with
  `@FFN.register("moe")`; model blocks need no conditional logic.
- Users can override `feed_forward_type` per model or per test config.
- `snapmind/layers/ffn.py` imports the built-in implementations for registration
  side effects; this is the single composition root for FFN plugins, matching
  how model modules and the serving CLI import implementations to populate
  registries.
- `MoEConfig` and `LayerSpec`/`layer_types` are added to `ModelConfig` as
  groundwork; validation lives in `core/config.py`, and the memory planner counts
  KV cache layers through `resolved_layer_types`.
- Attention/norm/PE dispatch remains a later change; `ARCHITECTURE.md` and
  README should describe FFN dispatch as the current state.

## References

- ADR 001 (Registry Pattern for Component Dispatch)
- ADR 002 (Per-File Model Architecture Definitions)
- `docs/plans/non-dense-models.md` Phase 0
