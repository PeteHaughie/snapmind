# LoFaR Low-Frequency Far-field RoPE Extension

## Paper Reference

Tai, Y., Li, W. W., Vergari, A., & Keller, F. (2026). "LoFaR: Understanding
RoPE and Extending Models Far Beyond Their Training Length Efficiently."
*arXiv preprint arXiv:2612.50938*.

https://arxiv.org/abs/2612.50938

## Goal

Implement LoFaR's training-free long-context positional encoding: keep exact
RoPE for near-field tokens, drop high/mid-frequency bands for far tokens, hold
far low-frequency bands at a fixed distance, and calibrate far-field logits
around a sink-token pivot. Map it to SnapMind's positional-encoding and
attention plugins.

## Implementation

- **Files:** `snapmind/layers/positional/lofar.py` (`LoFARPositionalEncoding`,
  `lofar_attention_logits`, `lofar_frequencies`, `lofar_length_scale`),
  `snapmind/layers/attention/gqa.py` (custom-score path), `snapmind/models/llama.py`
  and `snapmind/models/mistral.py` (`pe_type="lofar"` selection),
  `snapmind/core/config.py` (`LoFARConfig` + nested `ModelConfig.lofar_config`).
- **Registry key:** `PE["lofar"]` (`LoFARPositionalEncoding`).
- **Config knobs / defaults (`LoFARConfig` — Llama-3-8B Table 7 setting):**
  - `window_near=1024` (L_n)
  - `first_low_band=32` (j_s; low bands are j ≥ j_s)
  - `strength_c=1.0` (c in Eq. 8; Llama-3-8B)
  - `offset_delta=2.0` (δ offset; Llama-3-8B)
  - `num_sinks=128` (n_s first tokens)
  - `training_length=8192` (L in Eq. 8; Llama-3-8B training window)
  - Paper model-specific settings from Table 7: OLMo-2-7B (768, 32, c=2, δ=-2),
    Llama-3-8B (1024, 32, c=1, δ=2), Qwen3-8B (4096, 36, c=2, δ=0),
    Qwen3-235B-A22B (4096, 35, c=3, δ=0), Gemma-2-9B (4096, 100, c=5, δ=0),
    Jet-4B (8192, 37, c=3, δ=0); theta comes from `ModelConfig.rope_theta`.

### Algorithm summary (as implemented)

1. **RoPE bands:** head dimension `d` is `d/2` complex bands with frequencies
   `θ_j = Θ^(-2j/d)`; band `j` pairs channels `(j, j+d/2)` in SnapMind's
   rotate-half convention.
2. **Near field** (`m - n <= L_n`): all bands contribute standard RoPE logit
   `Re[Σ_j q_m^j conj(k_n^j) e^{i(m-n)θ_j}]` (Eq. 4/1).
3. **Far field non-sink** (`m - n > L_n`, `n >= n_s`): only low bands
   `j >= j_s` at fixed distance `L_n`:
   `hat_l(m,n) = Re[Σ_{j>=j_s} q_m^j conj(k_n^j) e^{i L_n θ_j}]` (Eq. 5);
   high/mid bands are dropped.
4. **Far sinks** (`n < n_s`, far): low bands at `L_n`, high/mid bands at the
   true distance (Eq. 5 low + true high/mid).
5. **Sink-pivot calibration:** `b(m) = max` over causal sink keys of the sink
   scores (Eq. 6);
   `lambda(m) = 1 + c(max(1, ln m / ln L) - 1)` (Eq. 8); far non-sink logits
   become `b_eff + lambda(m)(hat_l - b_eff)` where
   `b_eff = b(m) - delta*sqrt(d)` (Eq. 7 with offset pivot). Near-field and
   sink logits are unscaled. `lambda = 1` for `m <= L`.

## Verification Plan

- **PE/registry contract:** `"lofar"` registered; `injection_point ==
  "attention"`; `uses_custom_attention_scores`; `apply_to_qk` no-op; config
  validation; attention-logit shape/validation/dtype.
- **Mathematical properties:** frequency formula; `lambda(m)` formula
  (λ=1 within training window, grows logarithmically, c=0 gives 1); near-field
  logits equal full RoPE; far non-sink logits equal low-band fixed-distance
  formula and are invariant to high-band perturbations; far sink logits keep
  high bands at true distance and low bands fixed; sink-pivot scaling matches
  Eq. 7–8 with offset; near and sink logits are not scaled; query within
  training window insensitive to offset; batched positions match independent
  per-batch calls; fixed-angle scoring avoids host `.item()` sync.
- **Architecture conformance:** tiny Llama with `pe_type="lofar"` matches the
  equivalent RoPE model token-for-token when all pairs are in the near field;
  far-field Llama forward is finite and cached single-token decode matches full
  forward logits.

## Risks and Limitations

- **No real-model long-context evaluation:** paper reports RULER/LongBench/
  InfiniteBench/4M-token passkey results on 4B–235B models; not reproduced.
- **Reference pure-PyTorch scorer:** no FlashAttention-3 split near/far kernels,
  no reduced-band key storage, and O(B·H·Q·K·d/2) band loop; not optimized for
  long contexts.
- **Cached positions assumption:** custom attention path supports batched
  `(batch, query_length)` query positions, but derives cached key positions as
  `0..cached_len-1`; sliding-window eviction or prefix-cache position offsets
  are not supported (full-attention only). Mistral LoFaR therefore rejects
  positive `window_size` values. Hybrid linear-attention architectures are not
  present in SnapMind.
- Defaults are model-specific; `training_length` must be set to the model's
  training window for Eq. 8 and sweep/search values from Table 7 are not
  automatically inferred from checkpoints.

## Status

experimental

## Results

See [results.tsv](results.tsv). Synthetic attention-logit benchmarks only.
