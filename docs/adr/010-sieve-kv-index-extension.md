# ADR 010: Sparse KV-Index Extension Point

## Status

Proposed

## Context

snapmind has an `INDEXER` registry for neural hidden-state scorers
(`IndexerABC`, used by lookahead sparse attention) and `KV_CACHE` for live
cache storage, but no abstraction for offline cluster-based sparse-attention
indices over a segment's keys/values. SIEVE (arXiv:2612.40324), ClusterKV, and
RetroInfer-style indices are built from keys/values and query moments, expose
cluster metadata (centroids, sizes, value sums), and produce estimate-aware
sparse attention; this does not fit `IndexerABC.score(hidden_states, chunk_ids)`
or `KVCacheABC`.

## Decision

Add a `KV_INDEX` registry and `KVIndexABC` in
`snapmind/layers/indexer/base.py` with:

- `build(keys, values, query_mean, query_second_moment) -> index`
- `attention(query, keys, values, index, *, budget, steady_keys=None, steady_values=None) -> output`

The first implementation is `SieveKVIndex` (`"sieve"`, in
`snapmind/layers/indexer/sieve.py`) configured by `SieveConfig` in
`snapmind/core/config.py`. The returned `SieveIndex` holds centroids, cluster
sizes, value sums, and assignments; `SieveKVIndex.select` exposes
retrieval/estimation-zone cluster selection.

## Consequences

- Cluster-based sparse indices are plugin-swappable without touching attention
  or cache implementations.
- The implementation is single-head/single-query and experimental; it is not
  wired into `SDPA`/`GQA` attention yet.
- Query-moment estimation currently expects position-aligned queries; the
  paper's RoPE placement mixture (Appendix C) is documented as a follow-up.

## References

- `docs/experiments/sieve-sparse-kv-index/README.md`
- Paper: https://arxiv.org/abs/2612.40324
- ADR 001: Registry Pattern
- ADR 003: PyTorch-Only Backend
