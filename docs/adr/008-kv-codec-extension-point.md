# ADR 008: KV Codec Extension Point

## Status

Proposed

## Context

snapmind's `KV_CACHE` registry hosts live caches used during generation
(`naive`, `sliding_window`, `paged`, `tiered`). Offline KV-cache compression
and transfer codecs — such as EmbedKV (arXiv:2612.30841), CacheGen, or KVTC —
have a different contract: they encode a completed multi-layer cache once into
a stream and reconstruct a (possibly rate-truncated) cache later, which does
not fit the `store`/`fetch`/`evict` lifecycle of `KVCacheABC`.

## Decision

Add a `KV_CODEC` registry and a `KVCodecABC` abstract base class in
`snapmind/kv_cache/base.py` with two methods:

- `encode(kv_cache) -> stream`
- `decode(stream) -> kv_cache`

Codecs are registered by string key and dispatched through
`KV_CODEC.create(...)`; they do not replace `KVCacheABC` implementations.
Codec-specific configuration lives in a dedicated dataclass in
`snapmind/core/config.py` (`EmbedKVConfig` for the first codec).

## Consequences

- Offline/streaming KV compression codecs can be added without changing
  `KVCacheABC` or the live generation pipeline.
- The first implementation, `EmbedKVCodec` (`embed_kv`), is experimental and
  does not wire itself into `GenerateEngine` yet.
- Codec-specific options are namespaced in `EmbedKVConfig` rather than
  duplicating `ModelConfig` fields.

## References

- `docs/experiments/embed-kv/README.md`
- EmbedKV paper: https://arxiv.org/abs/2612.30841
- ADR 001: Registry Pattern for Component Dispatch
- ADR 003: PyTorch-Only Backend
