# JIT Speculative Decoding Implementation Notes

## Deep-read extraction (arXiv:2612.35758v1)

- **Goal:** online drafter learned during generation; no offline training.
  Draft model predicts target features `f_dec(x)` from parent features and next
  token; target `f_head` maps predicted feature to token distribution.
- **Regression model:** `z(h,y) = [h, β f_emb(y)] ∈ R^{2h}`;
  `f_draft(h,y) = Wᵀ φ(z)`; dual solution with prototypes:
  `f_draft(h,y) = Σ_j C_j κ(Z_j, z)`, `C = P T`, `P = (D + λ I)^{-1}`,
  `D_{jj'} = κ(Z_j, Z_{j'})`.
- **Kernel:** `κ(z,z') = zᵀz' + α exp(−‖z−z'‖²/(2σ²))`.
- **Training pairs:** `(z(h_parent, token), h_token)`; accepted pairs from the
  verified prefix, rejected pairs from off-path verified tree edges. A
  verification with `k` accepted draft tokens and `m` tree nodes gives `m+1`
  pairs: `k+1` accepted and `m−k` rejected.
- **Online updates:** add `k_new` pairs via Schur complement (Eqs. 8–9);
  forget `r` oldest pairs via column Schur complement (Eqs. 10–13/17–18); exact
  ridge solution on kept+new pairs. Float64 recommended because float32 loses
  positive definiteness after ~1–2k pairs.
- **Budget:** `ω` pairs max; accepted quota `s_accepted ≤ ω/2`, rejected
  `s_rejected ≤ ω − s_accepted`; FIFO per queue; during a step holds
  `≤ ω + k_new` pairs. Prompt keeps only its last `ω/2` accepted pairs.
- **Hyperparameters (§6.1):** `λ=100`; `ω=2h`;
  `β² = (1/n Σ_i ‖f_dec(x_{<i+1})‖²) / ((1/|V|) Σ_y ‖f_emb(y)‖²)`;
  prompt inputs `Z_j` give `σ² = (1/(n−1)) Σ_j ‖Z_j − z̄‖²`,
  `α = (1/(n−1)) Σ_j ‖Z_j‖²`; fixed during generation. Draft tree: `b=10`,
  `m=59` in experiments; γ∈{4,6,8}, main γ=6.
- **Paper metrics:** speedups 2.0×–2.7× on seven models from 0.6B to 70B;
  Spec-Bench/MATH/AIME/LiveCodeBench evaluations under sampling. Not measured
  here.

## Implementation diary

1. Added `JITDrafterConfig` (`snapmind/core/config.py`), `DRAFTER` registry
   (`snapmind/core/registry.py`), `DrafterABC`/`TrainingPair`
   (`snapmind/speculative/base.py`), and ADR 008.
2. Implemented `OnlineKernelRidgeRegressor` with exact `fit`, rank-k `add`,
   Schur `forget`, and `predict` using Cholesky solves in float64 (float32 on
   MPS).
3. Implemented `JITDrafter`: prompt calibration (β, σ², α, initial accepted
   pairs), two-queue accepted/rejected FIFO budget updates accepting
   `TrainingPair`s, feature prediction using stored token embeddings.
4. Added `snapmind/speculative/engine.py`: `forward_with_hidden` (pre-hook on
   `lm_head`), `trim_kv_cache`, `rollback_kv_cache`, greedy/temperature
   `draft_chain`, `speculative_verify`, and `speculative_generate_tokens` with
   exact speculative sampling and online drafter updates from verification
   hidden states. Draft length is capped to the remaining output work so the
   verification forward stays within positional capacity.
5. Added `create_suffix_causal_mask` (with an optional rolling-window left
   boundary) and wired it into GPT-2/Llama/Mistral blocks so a multi-token
   verification suffix attends causally to a cached prefix and matches
   sequential decoding. Sliding-window blocks defer eviction during
   verification and roll back to the accepted prefix window afterwards.
6. Tests cover math exactness, calibration, queue quotas, verification, suffix
   mask equivalence, sliding-window rollback, and greedy
   speculative-vs-sequential equivalence on tiny GPT-2, Llama, and Mistral
   models.

## Deviations / known gaps

- Chain drafting/verification (b=1) rather than dynamic draft tree (b=10,
  m=59); tree verification not implemented.
- `speculative_generate_tokens` is a standalone helper; `GenerateEngine` async
  path is not modified.
- Stochastic speculative sampling test is empirical Monte Carlo (2500 samples),
  not an exhaustive analytical proof; greedy path is exact token-for-token
  compared against sequential greedy.
- MPS uses float32 for numerical speed/compatibility; long update runs may
  drift as the paper warns for float32.
- Benchmark numbers are tiny synthetic measurements; no real LLM speedup or
  quality evaluation was run.
- No paper repository code was executed; no model weights downloaded.
