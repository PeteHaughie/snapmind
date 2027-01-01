# LoFaR Implementation Notes

## Deep-read extraction (arXiv:2612.50938v1)

- **RoPE setup:** `q_m^j, k_n^j ∈ C` are bands `j=0..d/2-1` of Q/K complex
  pairs, frequency `θ_j = Θ^(-2j/d)`. Standard logit
  `ℓ(m,n) = Re[Σ_j q_m^j conj(k_n^j) e^{i(m-n)θ_j}]` (Eq. 1), attention uses
  `exp(ℓ/√d)` (Eq. 2).
- **Fields/bands/sinks:** near field `m-n <= L_n`; far field earlier;
  low bands suffix `J={j>=j_s}`; first `n_s` tokens are sinks (paper n_s=128).
- **Near field:** plain RoPE all bands (Eq. 4).
- **Far field non-sink:** only low bands at fixed distance
  `L_n`: `hat_l(m,n)=Re[Σ_{j∈J} q_m^j conj(k_n^j) e^{i L_n θ_j}]` (Eq. 5);
  other bands dropped.
- **Sinks:** low-frequency bands use Eq. 5 (fixed L_n) and other bands stay at
  true distance; sinks are not scaled.
- **Sink reference:** `b(m)=max_{n<=n_s} hat_l(m,n)` (Eq. 6).
- **Sink-pivot scaling:** `tilde_l(m,n)=b(m)+λ(m)(hat_l(m,n)-b(m))` (Eq. 7),
  `λ(m)=1+c(max(1, ln m/ln L)-1)` (Eq. 8). Offset δ moves pivot from `b(m)` to
  `b(m)-δ√d` and shifts far logits; δ=0 is sink pivot. Near field and sinks
  unscaled; λ=1 within window.
- **Table 7 model settings:** OLMo-2-7B (L_n=768, j_s=32, c=2, δ=-2);
  Llama-3-8B (1024, 32, c=1, δ=2); Qwen3-8B (4096, 36, c=2, δ=0);
  Qwen3-235B-A22B (4096, 35, c=3, δ=0); Gemma-2-9B (4096, 100, c=5, δ=0);
  Jet-4B (8192, 37, c=3, δ=0). n_s=128 throughout. `L_n` kept below half
  period of first low-frequency band.
- **Paper metrics:** RULER 16K-4M, LongBench, InfiniteBench, LME, NIAH passkey;
  best average rank on five/six models vs seven training-free baselines;
  22-24% fewer KV keys/values and 10-20% faster prefill/decoding at 128K via
  custom kernels. Not measured here.

## Implementation diary

1. Added `LoFARConfig` and nested `ModelConfig.lofar_config` (round-trip
   `from_dict` expands nested dict) in `snapmind/core/config.py`.
2. Implemented `lofar_frequencies`, `lofar_length_scale`, and
   `lofar_attention_logits` using SnapMind's rotate-half pair convention
   (band j pairs channels j and j+d/2), with near/far/sink masks, causal sink
   pivot, λ scaling, and offset pivot; MPS uses float32 for λ.
3. Added `LoFARPositionalEncoding` (`PE` key `"lofar"`,
   `uses_custom_attention_scores=True`) and GQA custom scoring path that keeps
   raw Q/K, caches raw keys, derives query/key positions, and applies mask
   after LoFaR logits. Llama/Mistral select LoFaR when `pe_type="lofar"`.
4. Added 20 tests in `snapmind/tests/layers/positional/test_lofar.py` covering
   contract/validation, frequency/λ formulas, near-field RoPE equivalence,
   far non-sink band dropping, far sink rule, pivot/offset scaling,
   unscaled near/sinks, dtype, and tiny Llama model/ cache integration.

## Deviations / known gaps

- No dedicated FlashAttention-3 split near/far kernels or compact low-band
  KV storage; reference pure-PyTorch scorer loops over bands and computes
  full Q×K logits.
- Offset δ implemented as pivot `b - δ√d` in Eq. 7 (interpretation of paper
  wording; paper also quotes a far-logit shift of δ(λ-1) nats).
- Cached key positions assume contiguous positions starting at 0 and no
  eviction; batched ``(B, Q)`` query positions are supported per batch, but
  cached prefixes still share positions ``0..cached_len-1``. Mistral LoFaR
  rejects positive ``window_size`` because sliding eviction would invalidate
  absolute key positions. Fixed-angle LoFaR trigonometry is computed on-device
  without per-band host synchronization.
- `training_length` is a config knob defaulting to 8192 (Llama-3-8B training
  window) rather than inferred from checkpoints.
- Low-precision (float16/bfloat16) Q/K inputs keep LoFaR logits in float32
  through attention scaling and softmax; attention weights are cast to the
  value dtype before the value matmul to avoid narrow-dtype logit overflow.
- No paper repository code executed; no model weights downloaded.
