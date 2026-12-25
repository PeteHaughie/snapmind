# SIEVE Implementation Notes

## Deep-read extraction (arXiv:2612.40324v1)

- **Setting:** decoding head with keys `k_1..k_n ∈ R^d` (query rescaled by
  `1/sqrt(d)` so logit is `<q,k_i>`), values values `v_i`; steady tokens D
  (sinks, recent window, pending) attended exactly; indexed region X in CPU
  memory; retrieval budget B.
- **Cluster index:** clusters C_1..C_m; centroid `c_j = mean keys`;
  index stores `n_j`, `c_j`, `n_j vbar_j = sum_{i∈Cj} v_i`. Rank clusters by
  `<q,c_j>`; load top clusters until B tokens; next clusters form estimation
  zone E with `Zhat_j = n_j e^{<q,c_j>}`, `Nhat_j = Zhat_j vbar_j`;
  output Eq. 2 combines exact D∪S(q) and estimated E in one softmax.
- **Robust score metric:** residual logit
  `x_i(q)=<q,k_i-c_j>`; `E_q[x_i(q)^2] = ||k_i-c_j||_Sigma^2`. Worst-case
  over spectral ball `||Sigma'-Sigma||_2 <= rho * lambdabar` (Lambda bar mean
  eigenvalue) gives `max tr(Sigma' M) = tr(Sigma_rho M)` with
  `Sigma_rho = Sigma + rho lambdabar I = Sigma + (rho/d) tr(Sigma) I`
  (Lemma 4.3); partition objective reduces to k-means on whitened keys
  `Sigma_rho^{1/2} k_i`.
- **Target weighting:** `log omega_i = <mu,k_i-kbar> + 1/2 ||k_i-kbar||_{Sigma_0,rho}^2`,
  `Sigma_0,rho = Sigma_rho - mu mu^T`; `s_i = max(tanh(1/2(log omega_i - tau)),0)`
  where tau is segment median. Axis
  `m_i = mu + Sigma_0,rho (k_i-kbar)`,
  `m_hat_i = Sigma_rho^{-1/2} m_i / ||...||_2`.
- **Cost and centroid:** Eq. 7 assignment cost; Eq. 8 centroid system
  `G_j c~_j = sum (k~_i + gamma s_i <m_hat_i,k~_i> m_hat_i)`,
  `G_j = n_j I + gamma sum s_i m_hat_i m_hat_i^T`; solved with 6 CG iterations
  (condition number <= 1+gamma); output
  `c_j = Sigma_rho^{-1/2} c~_j + kbar`. Lloyd iterations 10.
- **Procedure (Algorithm 1):** index region split into 16 segments, each
  clustered independently with one cluster per 16 keys on average; centroids
  initialized at evenly spaced keys; per-key s_i/m_hat_i computed once before
  iterations.
- **Query moments (Appendix C):** last T0=100 queries per head, pooled over
  query heads sharing a KV head, undo rotary rotation, rotate onto next W=128
  positions via mixture; `Sigma_0,rho` PD since `Sigma >= mu mu^T`.
- **Hyperparameters (Table 13):** T0=100, W=128, rho=10, gamma=2, 16 segments,
  16 keys/cluster, 10 Lloyd iterations, 6 CG iterations, page size 8 tokens,
  estimation-zone share 0.232.
- **Paper metrics:** RULER 16K-128K, LongBench 14-task macro, AIME-25/GPQA
  reasoning scores on Qwen3-4B-Instruct-2507 and Llama-3.1-8B-Instruct;
  speedup 1.44x / -33.3% peak memory at 128K. Not measured here.

## Implementation diary

1. Added `SieveConfig` (`snapmind/core/config.py`), `KV_INDEX` registry
   (`snapmind/core/registry.py`), `KVIndexABC` (`snapmind/layers/indexer/base.py`),
   and ADR 010.
2. Implemented `sieve.py` math helpers: Sigma_rho, symmetric metric square
   roots with MPS CPU eigen fallback, target weights, assignment cost, CG solver.
3. Implemented `SieveKVIndex.build` with segment splitting, per-segment Lloyd
   loops, CG centroid solves, centroid/value-sum/size outputs, and deterministic
   assignment; `select` for ranked cluster retrieval + estimation zone; and
   `attention` for Eq. 2 with logit shifting and optional steady keys/values.
4. Added 31 tests in `snapmind/tests/layers/indexer/test_sieve.py` covering
   contract, math identities, build stationarity, selection, and Eq. 2 / exact
   attention equivalence.

## Deviations / known gaps

- Query moment RoPE placement mixture (Appendix C) not implemented; moments are
  estimated directly from supplied recent queries in their current coordinates.
- Segment-level moments are shared (same supplied mu/Sigma for all segments);
  paper may estimate per-segment at construction.
- Page size 8 tokens and token-level page loading not modeled; clusters are
  loaded whole and budget is approximate (whole-cluster loop stops once budget
  tokens reached).
- Estimation-zone share applied to number of clusters, not page/token column
  accounting; single head/query; no decode-loop integration or offloading.
- MPS eigendecomposition falls back to CPU; build loop is slow on MPS.
- No real-model benchmark; synthetic metrics only in `results.tsv`.
- No paper repository code executed; no model weights downloaded.
