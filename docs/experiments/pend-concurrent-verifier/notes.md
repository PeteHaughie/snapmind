# PEND Implementation Notes

## Deep-read extraction (arXiv:2612.46503v1)

- **Problem:** strict SD stops at first mismatch and discards remaining cached
  target predictions; deferred verification uses subsequent target outputs as
  evidence but later mismatches can overlap earlier pending decisions. PEND
  maintains mismatch-specific pending states while sharing observations.
- **Inputs:** draft span `d_1..d_V`; cached target distributions `q_1..q_{V+1}`
  from current target pass (`q_t` verifies draft position `t`, `q_{V+1}` bonus).
- **Local quantities:** `q_t^(1)=q_t(y_t*)`, top-1 token `y_t*`;
  `q_t^(2)` runner-up; `q_t^(d)=q_t(d_t)`. `r_t=1-q_t^(d)/q_t^(1)` (Eq. 2);
  `c_t=1-q_t^(2)/q_t^(1)` (Eq. 6). Admission mismatch `m` iff `r_m <= tau_r`
  (Eq. 3); else reject anchored segment. `rho_m=r_m/tau_r` (Eq. 4),
  `Z_req(m)=Z_0 + lambda_Z rho_m` (Eq. 5).
- **Accumulation:** `N_m(t)=Σ_{j=m+1}^t c_j r_j`,
  `Z_m(t)=Σ_{j=m+1}^t c_j`, `D_m(t)=N_m(t)/(Z_m(t)+epsilon)` (Eqs. 7–8).
- **Completion/joint commit:** pending `m` completes when
  `Z_m(t)>=Z_req(m)` and `D_m(t)<=tau_D` (Eq. 9); commit `d_{anchor:t}` only
  when pending set empty (Eq. 10). Update order: update earlier pending states
  first; then admit mismatch at `t` with zero accumulators; then test
  completion and joint commitment (so `t` cannot evidence its own state).
- **Boundary/early reject:** `B=min(anchor+W_max,V)`; remaining `R_t=B-t`;
  optimistic `Z_best=Z_m(t)+R_t`, `D_best=N_m/(Z_m+R_t+epsilon)` (Eq. 11);
  reject anchored segment if `Z_best<Z_req` or `D_best>tau_D` (Eq. 12) or if
  any pending remains at `B`. Rejection emits `y_anchor*` and discards drafts.
  If all V accepted/committed emit `y_{V+1}*`.
- **Defaults:** paper global `W_max=8`, `tau_D=0.15`, `Z_0=1.00`; task-specific
  `(tau_r, lambda_Z)`: HumanEval+ (0.90, 2.50), GSM8K (0.73, 1.50), HotpotQA
  (0.72, 2.00), MT-Bench (0.75, 1.50). `K=15` proposal length; greedy BF16.
- **Paper metrics:** 46.6–70.3% throughput gain over vanilla SD (57.2% avg)
  across Qwen2.5-7B→32B and Llama-3.1-8B→70B on HumanEval+/GSM8K/HotpotQA/
  MT-Bench, quality close to strict; not reproduced here.

## Implementation diary

1. Added `PendConfig` (`snapmind/core/config.py`), `VERIFIER` registry
   (`snapmind/core/registry.py`), `VerifierABC`/`VerificationResult`
   (`snapmind/speculative/base.py`), and ADR 010.
2. Implemented `PendVerifier` Algorithm 1 in `snapmind/speculative/pend.py`
   with `PendResult` stats (emitted tokens, rejected/early_rejected,
   committed/completed mismatches, max concurrent pending) and math helpers
   `pend_relative_disagreement`/`pend_confidence_weight`.
3. Wired optional `verifier`/`verifier_config` into
   `speculative_generate_tokens` while preserving strict default path.
4. Added 25 tests in `snapmind/tests/speculative/test_pend.py` covering
   contract, validation, all algorithm branches, concurrent states, and tiny
   GPT-2 engine integration.

## Deviations / known gaps

- PEND is implemented for greedy decoding only (`temperature > 0` raises);
  paper experiments are greedy as well.
- Probability ratios (`q_draft/q_top1`, `q_top2/q_top1`) are computed as
  `exp(logit - top1_logit)` from selected logits promoted to float64 on
  CPU/CUDA (float32 on MPS), avoiding full-vocabulary softmax temporaries.
- Uses direct float comparisons (no implementation comparison tolerance
  specified in paper beyond fixed tolerance; we use direct comparisons).
- Verification wrapper returns `accepted` committed draft count and corrected
  token compatible with existing engine; detailed per-mismatch event traces
  are summarized in `PendResult` counts rather than full histories.
- No real model pairs/long benchmarks; synthetic benchmark below measures
  verifier-only accepted draft counts and Python latency.
- No paper repository code executed; no weights downloaded.
