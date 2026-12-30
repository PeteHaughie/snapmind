# PEND Concurrent Speculative Verifier

## Paper Reference

Shen, Z., Li, X., Niu, L., Xu, Y., Luo, J., Wu, L., Chen, H., & Sun, P. (2026).
"When Mismatches Overlap: Concurrent Verification for Speculative Decoding."
*arXiv preprint arXiv:2612.46503*.

https://arxiv.org/abs/2612.46503

## Goal

Implement PEND's training-free concurrent relaxed verifier for speculative
decoding. PEND keeps a separate pending state for every deferred mismatch over
a fixed continuation window, shares causally subsequent cached target outputs
across them, and commits a segment only when all pending mismatches satisfy
their evidence and disagreement conditions. It maps to a new `VERIFIER`
extension point (ADR 010) and can be selected in `speculative_generate_tokens`.

## Implementation

- **Files:** `snapmind/speculative/pend.py` (`PendVerifier`, `PendResult`,
  math helpers), `snapmind/speculative/base.py` (`VerifierABC`,
  `VerificationResult`), `snapmind/speculative/engine.py` (optional
  `verifier` / `verifier_config` wiring), `snapmind/core/registry.py`
  (`VERIFIER`), `snapmind/core/config.py` (`PendConfig`).
- **Registry key:** `VERIFIER["pend"]` (`PendVerifier`).
- **Config knobs / defaults (`PendConfig`):**
  - `tau_r=0.73` (paper task-specific: HumanEval+ 0.90, GSM8K 0.73,
    HotpotQA 0.72, MT-Bench 0.75)
  - `lambda_z=1.50` (paper task-specific: 2.50 / 1.50 / 2.00 / 1.50)
  - `tau_d=0.15` (paper global)
  - `z0=1.0` (paper global)
  - `w_max=8` (paper global continuation window)
  - `epsilon=1e-8` (numerical stabilizer; paper only says epsilon > 0)
- **Engine integration:** `speculative_generate_tokens(..., verifier="pend",
  verifier_config=PendConfig(...))` or pass a `PendVerifier` instance; default
  `verifier=None` preserves strict verification unchanged.

### Algorithm summary (as implemented)

1. **Local disagreement and confidence:** for draft position `t`, target
   top-1 probability `q_t^(1)`, runner-up `q_t^(2)`, draft probability
   `q_t^(d)`: `r_t = 1 - q_t^(d)/q_t^(1)` (Eq. 2),
   `c_t = 1 - q_t^(2)/q_t^(1)` (Eq. 6).
2. **Admission and evidence requirement:** a mismatch is admitted only if
   `r_m <= tau_r`; otherwise reject at the anchor. For admitted mismatch:
   `rho_m = r_m / tau_r`, `Z_req(m) = Z_0 + lambda_Z rho_m` (Eqs. 4–5).
3. **Evidence accumulation:** for each pending mismatch `m`,
   `N_m(t) = sum_{j=m+1..t} c_j r_j`, `Z_m(t) = sum_{j=m+1..t} c_j`,
   `D_m(t) = N_m(t)/(Z_m(t)+epsilon)` (Eqs. 7–8). Observations update every
   pending `m < t`; a mismatch admitted at `t` starts with `N=Z=0`.
4. **Completion and joint commitment:** pending `m` completes when
   `Z_m(t) >= Z_req(m)` and `D_m(t) <= tau_D`; commit `d_{anchor:t}` only when
   all pending states complete (Eqs. 9–10); resume scanning from `t+1`.
5. **Boundary and early rejection:** shared boundary
   `B = min(anchor + W_max, V)`. If `t=B` with pending states, or any pending
   state fails the optimistic feasibility check
   `Z_m(t)+R_t < Z_req(m)` or `N_m/(Z_m(t)+R_t+epsilon) > tau_D` with
   `R_t = B-t` (Eqs. 11–12), reject at the anchor, emit target top-1 at the
   anchor, and discard the rest. If all `V` drafts are accepted/committed,
   emit the target top-1 bonus token at row `V`.

## Verification Plan

- **ABC / registry contract:** `VerifierABC` abstract; `"pend"` registered and
  dispatchable; config/verify validation; greedy-only temperature guard.
- **Math properties:** disagreement/confidence formulas; all-exact-match path;
  gate rejection at anchor; admitted mismatch resolved by later exact-match
  evidence; Proposition-5 joint-commitment ordering (new mismatch at `t` not
  evidenced by `t` itself); two concurrent pending states sharing evidence and
  completing independently; bounded window rejection; early rejection when
  evidence requirement unreachable; later gate failure rejects earlier anchor.
- **Algorithm principle:** on random target distributions PEND eagerly accepts
  at least as many drafts as strict greedy verification, emitted tokens match
  committed prefix + corrected/bonus top-1, and corrected token equals target
  top-1 at the return row.
- **Engine conformance:** restrictive PEND matches sequential greedy decoding
  token-for-token on a tiny GPT-2; `PendVerifier` instance runs through
  `speculative_generate_tokens` with valid token range/length.

## Risks and Limitations

- **No real-model evaluation:** paper reports 46.6–70.3% throughput gain
  (57.2% avg) on Qwen2.5-7B→32B and Llama-3.1-8B→70B over four benchmarks;
  SnapMind only tests synthetic target outputs and tiny GPT-2.
- **Relaxed verification:** PEND trades exact target-distribution preservation
  for draft reuse; it is not appropriate where strict sampling equivalence is
  required.
- **Greedy only:** paper evaluates greedy decoding; positive temperature is
  rejected.
- **No production serving integration:** no batched verifier, CUDA kernels, or
  benchmark harness; CPU Python loop only. MPS uses float32 probabilities
  (float64 unsupported on MPS).
- Default task-specific operating points vary by benchmark; config defaults
  pick GSMS8K values (`tau_r=0.73`, `lambda_z=1.5`) and must be tuned/selected
  for deployment.

## Status

experimental

## Results

See [results.tsv](results.tsv). Only synthetic and tiny-model timings; paper
benchmark throughput was not reproduced.
