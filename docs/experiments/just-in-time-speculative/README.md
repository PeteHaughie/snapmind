# Just-in-Time Speculative Decoding

## Paper Reference

Hammal, A., Zweigenbaum, P., & Corro, C. (2026). "Just-in-Time Speculative
Decoding." *arXiv preprint arXiv:2612.35758*.

https://arxiv.org/abs/2612.35758

## Goal

Implement a training-free online speculative drafter that predicts the target
model's next hidden features from the current hidden feature and token
embedding, is calibrated on the prompt, and is updated in closed form after
each verification.  It maps to a new `DRAFTER` extension point (ADR 009) and a
chain-level speculative generation helper.

## Implementation

- **Files:** `snapmind/speculative/kernel_ridge.py` (`OnlineKernelRidgeRegressor`,
  `JITDrafter`, `jit_kernel`), `snapmind/speculative/base.py` (`DrafterABC`,
  `TrainingPair`), `snapmind/speculative/engine.py` (hidden-feature extraction,
  suffix KV-cache rollback, chain drafting, exact greedy/temperature
  verification, `speculative_generate_tokens`).
- **Registry key:** `DRAFTER["jit_kernel"]` (`JITDrafter`).
- **Config knobs / defaults (`JITDrafterConfig`):**
  - `ridge_lambda=100.0` (paper λ=100)
  - `budget=None` → `2 * hidden_size` (paper ω=2h)
  - `accepted_quota=None` → `floor(budget * accepted_quota_fraction)`
  - `accepted_quota_fraction=0.5` (paper s_accepted ≤ ω/2)
  - `draft_length=6` (paper evaluates γ∈{4,6,8}; γ=6 in main results)
  - `token_scale=None` (β computed from prompt features vs embedding table norms)
  - `bandwidth_sq=None` (σ² computed from prompt input pairs; paper's σ² = E‖Z−Z̄‖²)
  - `kernel_amplitude=None` (α computed as E‖Z‖² from prompt input pairs)
  - `use_rejected_pairs=True` (two-queue accepted/rejected pairs; ablation knob)
- **Engine additions:** `create_suffix_causal_mask` supports multi-token
  verification with a cached prefix (including sliding-window left boundaries);
  `rollback_kv_cache` handles both plain and sliding-window caches, and draft
  length is capped to remaining output work. `GenerateEngine` itself is
  unchanged.

### Algorithm summary (as implemented)

1. **Inputs:** target final hidden features `h ∈ R^H`, token embedding
   `f_emb(y) ∈ R^H`, token scale `β`; `z(h,y) = [h, β f_emb(y)] ∈ R^{2H}`.
2. **Kernel (dual ridge):** `κ(z,z') = zᵀz' + α exp(−‖z−z'‖²/(2σ²))`.
   With training inputs `Z ∈ R^{s×2H}` and targets `T ∈ R^{s×H}`:
   `D = κ(Z,Z)`, `P = (D + λI)^{-1}`, `C = P T`; prediction for query `z` is
   `Cᵀ κ(Z,z)`.
3. **Prompt calibration:** prompt hidden states `H[0..n−1]` produce pairs
   `(H[i], tokens[i+1]) -> H[i+1]`; β is computed from mean squared prompt
   feature norm / mean squared vocabulary embedding norm; σ² and α from the
   prompt input vectors `Z_j`; only the newest `accepted_quota` prompt pairs
   initialise the regressor (paper: last ω/2).
4. **Online update:** after verification, new accepted/rejected pairs are
   added in one rank-`k_new` block update (`M = D_new + λI − D_×ᵀ P D_×`,
   `E = T_new − D_×ᵀ C`, `U = [P D_×; −I]`, `P' = P̄ + U M^{-1} Uᵀ`,
   `C' = C̄ − U M^{-1} E`), then oldest pairs beyond accepted/rejected FIFO
   quotas are forgotten with the Schur update
   (`G = P'[:,r]`, `G_r = P'[r,r]`, `H = C'[r,:]`,
   `P ← P' − G G_r^{-1} Gᵀ`, `C ← C' − G G_r^{-1} H`).  Solved in float64 on
   CPU/CUDA (float32 on MPS).
5. **Drafting / verification:** chain drafts are produced by predicting features
   then applying the target `lm_head`; verification supports exact greedy and
   temperature speculative sampling with KV-cache rollback.  The paper's
   dynamic draft tree (EAGLE-2 style, `b=10`, `m=59`) is not implemented;
   chain drafting is the `b=1` special case.

## Verification Plan

- **ABC / registry contract:** `DrafterABC` abstract; `"jit_kernel"` registered
  and dispatchable; pre-calibration prediction raises; config validation.
- **Mathematical properties:** kernel symmetry/PSD and direct formula; dual
  ridge optimality (`(K+λI)C=T`, training predictions `T−λC`); closed-form
  `add`, `forget`, and combined add/forget match full refits to ~1e-8;
  prompt-calibrated β/σ²/α match formulas; prediction matches direct dual solve.
- **Algorithm principles:** accepted/rejected FIFO quotas and budget enforced;
  rejected-pair ablation knob; two-queue ordering; exact greedy verification
  accept/correct; stochastic speculative sampling empirically preserves the
  target distribution; greedy speculative generation matches sequential greedy
  decoding token-for-token on tiny GPT-2, Llama, and sliding-window Mistral
  models; suffix causal mask multi-token forward matches sequential forward
  with cache; rolling-window rollback and positional-capacity draft capping
  are covered.
- **Architecture conformance:** hidden-feature hook equals `lm_head` preimage;
  KV-cache trimming; output shapes/dtypes/valid token ranges.

## Risks and Limitations

- **No real-model speedup validation:** paper reports 2.0×–2.7× on 0.6B–70B
  models; SnapMind only tests tiny synthetic models and measures small-scale
  timing, not speedups at scale.
- **Chain drafting only:** paper uses dynamic draft trees (b=10, m=59) and
  scored tree verification; the implementation covers chain (b=1) verification.
- **Approximate/experimental:** snapshot memory for tree verification and
  full embedding table copy on device are not optimized; no batched serving
  integration; `speculative_generate_tokens` is a helper, not wired into
  `GenerateEngine`.
- **MPS:** uses float32 internally (paper recommends float64 for numerical
  stability of long online update sequences); CPU/CUDA use float64.
- **Suffix mask addition** touches GPT-2/Llama/Mistral blocks; existing tests
  pass, but this is an engine-level change that needs human review.

## Status

experimental

## Results

See [results.tsv](results.tsv). Only tiny deterministic synthetic benchmarks
were measured; paper headline speedups were not reproduced.
