# EmbedKV: Embedded Transform KV Cache Codec

## Paper Reference

Zhao, X., Zhou, P. Y., & Lucani, D. E. (2026). "EmbedKV: Scalable KV Cache Compression via Embedded Transform Coding." *arXiv preprint arXiv:2612.30841*.

https://arxiv.org/abs/2612.30841

## Goal

Implement EmbedKV's embedded transform codec for stored/reused KV caches: one
stream is encoded once, and its prefix at any bit budget decodes a lower-rate
cache. The paper's use case is remote KV-cache transfer under varying
bandwidth, so the codec maps to a new offline `KV_CODEC` extension point rather
than to the live `KVCacheABC` store/fetch lifecycle.

## Implementation

- **Files:** `snapmind/kv_cache/embed.py`, `snapmind/kv_cache/base.py`
  (`KVCodecABC`), `snapmind/core/registry.py` (`KV_CODEC`),
  `snapmind/core/config.py` (`EmbedKVConfig`).
- **Registry key:** `KV_CODEC["embed_kv"]` (`EmbedKVCodec`).
- **Config knobs / defaults (`EmbedKVConfig`):**
  - `sink_tokens=4` (leading tokens stored raw)
  - `token_page_size=512` (DCT page size, partial final page uses its own DCT)
  - `recency_band_sizes=(32, 96, 384)` and `recency_band_weights=(1.0, 1.0, 1.0)`
    (paper uses measured weights ≈21, 12, 6 on Qwen2.5-7B; generic default is
    unweighted)
  - `base_step=2**-10` (finest dead-zone step Δ₀)
  - `max_planes=20` (maximum coded bit planes per unit)
  - `sensitivity_gamma=0.5` (paper γ=1/2 on measured tensor sensitivities)
  - `sensitivity_weights={}` keyed by `"<layer>:<k|v>"` or `"k"/"v"`
  - `normalize_sensitivity=True` (normalize provided sensitivities to mean 1)

### Algorithm summary (as implemented)

1. **Calibration (`fit`):** de-rotate keys if RoPE cos/sin are supplied;
   channel-weight each tensor by `w_τ = s_τ^γ`; concatenate channels across all
   layers/heads (`p = L·H·d`); estimate mean and covariance on calibration
   tokens; build a cross-layer Karhunen–Loève transform (KLT) basis `U`
   (columns ordered by decreasing variance). Components are regrouped into
   `G = L·H` pseudo-heads of `d` components.
2. **Encode (`encode`):** project weighted, centered caches with `U`; split
   coded tokens (all except sink tokens) into recency bands (no token transform,
   weighted by `sqrt(w~)`) and body pages; transform each body page along tokens
   with an orthonormal DCT-II; assign frequencies to dyadic bands
   `j(k)=ceil(log2(k+1))` (partial page maps `floor(k·P/r)`). Each coding unit
   `(tensor type, pseudo-head, band)` is dead-zone quantized at `Δ₀`; planes are
   coded from the top plane downward with the paper's Laplacian probability
   model (`σ_{u,i}` quantized to nearest power of `√2`, 6 bits/component). Rate
   per plane uses the analytic `-log₂ p` estimate.
3. **Embedded stream:** for every unit, points `(R_u(n), D_u(n))` are reduced
   to the lower convex hull; consecutive planes form segments with slope
   `λ = -ΔD/ΔR`. All segments are sorted by decreasing slope; a budget selects
   the longest fitting prefix of complete segments. Reconstruction uses the
   dead-zone quantizer step `Δ_b = 2^b Δ₀` and Laplacian centroid offset
   `δ = σ - Δ_b/(e^{Δ_b/σ}-1)` clipped to `[0, Δ_b/2]`, then inverse DCT,
   inverse KLT, unweighting, and re-rotation.
4. **Rate accounting:** bits per KV element include sink tokens (16 bits/elem),
   unit side information (6-bit top plane + 6 bits per component scale), and an
   18-bit header per transmitted segment. KLT basis/mean are shared and cost no
   rate, as in the paper.

## Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Extension point | New `KV_CODEC` registry + `KVCodecABC` (ADR 008) | Offline encode/decode stream does not fit live `KVCacheABC` lifecycle |
| Device support | CPU/CUDA; MPS runs with CPU fallback for `linalg.eigh` | MPS lacks `aten::_linalg_eigh` in current PyTorch |
| Entropy coding | Laplacian analytic rate + stored magnitude indices | Pure-Python implementation; paper's CUDA rANS coder is out of scope |
| Sinks | Stored losslessly in input dtype, counted at 16 bits/element | Avoids BF16 casts in tests while preserving faithful rate accounting |
| Recency weights | Configurable, default unweighted | Paper's 21/12/6 are Qwen-specific calibrated values |
| Sensitivity weights | Per-tensor scalar `w_τ = s_τ^γ` | Paper's primary measured-sensitivity path; attention-model per-channel weights are an ablation/alternative |

## Verification Plan

- **ABC / registry contract:** `KVCodecABC` abstract; `embed_kv` registered and
  constructible via `KV_CODEC.create`; pre-fit encode raises.
- **Mathematical properties:** DCT-II orthonormality (`D Dᵀ = Dᵀ D = I`), dyadic
  band mapping, RoPE de-rotate/re-rotate roundtrip, KLT basis orthonormality and
  non-increasing transformed variance, Laplacian probabilities/rates finite and
  non-negative.
- **Algorithm principles:** every `EmbedKVStream` prefix has non-decreasing bits
  and non-increasing distortion; segment slopes sorted non-increasing; per-unit
  segments are consecutive in plane order; rate-budget decode selects the
  longest fitting prefix; sink tokens are bit-exact at every rate; with no sinks
  and unit weights, full-stream weighted distortion equals cache SSE; full
  decode approximates the cache; larger prefixes reduce reconstruction SSE.
- **Architecture conformance:** output layer keys, tensor shapes, batch layout,
  and dtypes match the input cache.

## Risks and Limitations

- **No real-model quality evaluation:** paper reports LongBench/VLM scores on
  7B models; SnapMind only validates math and synthetic tiny caches. No claim is
  made about task accuracy or compression ratio at scale.
- **No entropy coder:** magnitude indices are stored and plane rates are
  Laplacian estimates; memory usage is not a real bitstream size. The 18-bit
  segment headers and 6-bit scales are accounted analytically in rate.
- **Full `p × p` covariance:** `p = L·H·d` grows quickly (e.g. 14,336 for
  Qwen2.5-7B), so this implementation targets tiny configs; real-scale use
  needs a structured/low-rank KLT.
- **Attention-model per-channel distortion weights, visual 2-D/temporal DCT,
  token eviction combinations, and sensitivity calibration via model forward
  passes are not implemented.**
- **MPS:** eigensolve falls back to CPU; encoding loops in Python can be slow.

## Status

experimental

## Results

See [results.tsv](results.tsv). Measurements are from a deterministic synthetic
tiny cache only; no paper headline results were reproduced.
