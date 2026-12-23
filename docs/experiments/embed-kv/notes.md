# EmbedKV Implementation Notes

## Deep-read extraction (arXiv:2612.30841v1)

- **Setting:** decoder-only transformer, `L` layers, `H` KV heads, head dim `d`,
  sequence length `S`. Cache tensors `X^(l,c) ∈ R^{H×S×d}` for
  `c ∈ {K,V}`.
- **Transforms:** first `s0=4` tokens are sinks sent in BF16. Keys are
  de-rotated (`R_t^-1 k_t`) using the model's RoPE; values unchanged.
  Channels all layers/heads concatenated (`p=L·H·d`), weighted by distortion
  weights, mean/covariance estimated on 8 calibration contexts, KLT basis
  `C=UΛUᵀ`, `y_t=Uᵀ(x_t-μ)`. Components regrouped into `G=L·H` pseudo-heads.
  Token axis split into pages `P=512`, each orthonormal DCT-II; partial page of
  `r<P` tokens uses length-`r` DCT. Frequency `k` maps to dyadic band
  `j=ceil(log2(k+1))`; partial page maps `floor(kP/r)`. Coding unit
  `u=(c,g,j)` collects all coefficients of band `j`, pseudo-head `g`,
  tensor type `c` over all pages and `d` components.
- **Distortion weights:** measured end-to-end sensitivity
  `s_τ = E[KL(p_clean||p_noisy)] / E[δx²]` with noise energy `ε E[x²]`
  (`ε=0.01`) added to one tensor at a time; geometric mean over calibration
  prompts, normalized to mean 1; `w_τ = s_τ^γ`, `γ=1/2`. Recency: last 512
  tokens split into bands (last 32, previous 96, previous 384), no token
  transform, weight `w~ = r_β^γ` on top of `w_τ`; paper weights ≈21, 12, 6 on
  Qwen. Keys channel weights averaged over RoPE pairs. Local attention model
  weights (Eqs. 1–2) are an alternative that the paper finds worse than
  measured sensitivity on Qwen.
- **Quantization:** `z = sqrt(w~) y`; `Δ₀=2^-10`; magnitude index
  `m = floor(|z|/Δ₀)`; bit planes from `b_u^max = floor(log2 max m)` downward,
  at most 20 planes/unit; top plane index sent in 6 bits/unit. Reconstruction
  after plane `b`: dead-zone step `Δ_b=2^b Δ₀`, centroid offset
  `δ=σ-Δ_b/(e^{Δ_b/σ}-1)` clipped `[0, Δ_b/2]`, dead-zone coefficients zero.
- **Probability model:** Laplacian mean absolute `σ_{u,i}` per component,
  quantized to nearest power of `√2` in 6 bits. With `T=Δ_b`,
  `α=e^{-T/σ}`: significance probability `(α-α²)/(1-α²)` (followed by 1 sign
  bit), refinement lower-half probability `(1-α)/(1-α²)`.
- **Embedded stream / PCRD:** for each unit record `R_u(n)`, `D_u(n)` after `n`
  planes with `D_u(0)=Σz²`; reduce points to lower convex hull; each hull
  interval is a segment with slope `λ=-ΔD/ΔR`; sort all segments by decreasing
  slope; write prefix up to budget; each segment header 18 bits. Rate includes
  sinks, side info, headers.
- **Paper metrics:** LongBench scores on Qwen2.5-7B/Llama-3.1-8B at 0.13–0.5
  bpe, VLM benchmarks, GPU decode timing. SnapMind cannot measure these
  without real checkpoints/data/GPU entropy coder; this implementation makes
  no headline claims.

## Implementation diary

1. Added `EmbedKVConfig` to `snapmind/core/config.py` and `KV_CODEC` registry +
   `KVCodecABC` (ADR 008). Kept `KVCacheABC` unchanged for live caches.
2. Implemented `EmbedKVCodec` in `snapmind/kv_cache/embed.py`:
   - `fit()` calibrates cross-layer KLT basis/mean per K/V on weighted,
     optionally de-rotated calibration caches. MPS runs `linalg.eigh` on CPU
     and moves the basis back (MPS lacks the operator).
   - Layout builder partitions coded tokens into body pages and recency bands;
     body DCT pages apply per-page matrices; bands are packed into coding units.
   - Unit encoder performs dead-zone magnitude indexing, quantized Laplacian
     `σ` per component, per-plane analytic rate via the paper's significance /
     refinement probability formulas, and per-plane reconstruction distortion.
   - Segment builder computes lower convex hull per unit and globally sorts
     segments by decreasing slope; `EmbedKVStream` exposes prefix bits/rates,
     distortion, and received-plane counts.
   - `decode(stream, rate_bpe=... | n_segments=...)` reconstructs prefixes,
     inverse transforms, re-rotates keys, and restores sink tokens bit-exactly.
3. Tests in `snapmind/tests/kv_cache/test_embed.py` cover ABC/registry contract,
   transform math, algorithm invariants, rate budgets, RoPE, sinks, and
   distortion/SSE equivalence.

## Deviations / known gaps

- **GPU rANS coder omitted:** stream stores magnitude indices/signs; rates use
  the paper's Laplacian `-log₂ p` estimate (paper says the model estimate is
  accurate to ~0.02% for its range coder, but we did not measure that).
- **Sinks stored losslessly** in input dtype (rate counted at 16 bits/element,
  as BF16 would be); paper converts sinks to BF16.
- **No per-channel attention-model weights**, no visual-token 2-D/temporal DCT,
  no token-eviction coding, no sensitivity calibration through model forward
  passes. Sensitivity inputs are supplied via `EmbedKVConfig`.
- **`fit` calibration** uses tokens concatenated across supplied caches and a
  single global basis per tensor type; context length / number of calibration
  contexts is caller-controlled.
- **Recency weights default to 1** instead of model-specific calibrated values.
- **Memory/CPU:** deterministic tiny benchmark only; full `p×p` basis limits
  scaling; Python per-plane loops make encode slow on MPS.
- **Paper metric claim vs measured:** all paper numbers are claims from the
  paper; this branch reports only synthetic measured metrics in `results.tsv`.
