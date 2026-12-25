# SIEVE Sparse KV Index

## Paper Reference

Nguyen, B., Tsaras, D., Nguyen, H. T., She, R., Fu, X., & Yuan, M. (2026).
"SIEVE: Estimate-Aware Clustering in the Query-Induced Space for Sparse
Attention." *arXiv preprint arXiv:2612.40324*.

https://arxiv.org/abs/2612.40324

## Goal

Implement SIEVE's training-free cluster-based sparse-attention index and
estimate-aware attention. SIEVE clusters KV keys under a robust query-induced
score metric instead of angular distance, adds a target term that protects keys
likely to be retrieval targets, and stores cluster centroids, sizes and value
sums for retrieval plus a centroid-estimated estimation zone.

## Implementation

- **Files:** `snapmind/layers/indexer/sieve.py` (`SieveKVIndex`, `SieveIndex`,
  `SieveSelection`, math helpers `sieve_sigma_rho`, `sieve_metric_matrices`,
  `sieve_target_weights`, `sieve_assignment_cost`,
  `sieve_conjugate_gradient`), `snapmind/layers/indexer/base.py`
  (`KVIndexABC`), `snapmind/core/registry.py` (`KV_INDEX`),
  `snapmind/core/config.py` (`SieveConfig`).
- **Registry key:** `KV_INDEX["sieve"]` (`SieveKVIndex`).
- **Config knobs / defaults (`SieveConfig`):**
  - `query_moment_tokens=100` (paper T0=100 recent queries)
  - `ridge_rho=10.0` (paper rho=10)
  - `target_gamma=2.0` (paper gamma=2)
  - `num_segments=16` (paper 16 segments per indexed region)
  - `keys_per_cluster=16` (paper one cluster per 16 keys on average)
  - `lloyd_iterations=10` (paper Lloyd iterations=10)
  - `cg_iterations=6` (paper CG iterations per centroid update=6)
  - `estimation_zone_fraction=0.232` (paper share of clusters in estimation zone)
- **Additional paper hyperparameters not exposed as config:** retrieval page size
  (8 tokens) is not modeled because this implementation clusters token sets
  directly; query-moment placement window W=128 and RoPE moment rotation
  (Appendix C) are not implemented (caller supplies position-aligned moments).

### Algorithm summary (as implemented)

1. **Query moments:** queries use the paper's pre-scaled logit convention
   (`q` scaled by `1/sqrt(d)`; the API applies no extra scaling). `mu = mean(last T0 queries)`,
   `Sigma = mean(q q^T)`. Robust metric
   `Sigma_rho = Sigma + (rho/d) tr(Sigma) I` (Lemma 4.3) and
   `Sigma_0,rho = Sigma_rho - mu mu^T`; symmetric eigendecomposition yields
   `Sigma_rho^{1/2}` and `Sigma_rho^{-1/2}`.
2. **Per-key targets (Sec. 4.3, Algorithm 1):** for each segment,
   `kbar = mean(keys)`,
   `log omega_i = <mu, k_i-kbar> + 1/2 ||k_i-kbar||_{Sigma_0,rho}^2`,
   `s_i = max(tanh(1/2 (log omega_i - median(log omega))), 0)`;
   whitened `k_tilde_i = Sigma_rho^{1/2}(k_i-kbar)`;
   axis `m_tilde_i = Sigma_rho^{-1/2}(mu + Sigma_0,rho(k_i-kbar))`,
   `m_hat_i = m_tilde_i / ||m_tilde_i||_2`.
3. **Lloyd clustering:** cost
   `||k_tilde_i - c~||^2 + gamma s_i <m_hat_i, k_tilde_i - c~>^2` (Eq. 7);
   centroids initialized at evenly spaced keys; each cluster centroid solves
   `G_j c~_j = sum_{i in C_j}(k~_i + gamma s_i <m_hat_i,k~_i> m_hat_i)`,
   `G_j = n_j I + gamma sum_{i in C_j} s_i m_hat_i m_hat_i^T` (Eq. 8) by
   `cg_iterations` conjugate-gradient steps; output centroids
   `c_j = Sigma_rho^{-1/2} c~_j + kbar`, cluster sizes `n_j`, and value sums
   `sum_{i in C_j} v_i`.
4. **Selection and attention (Eq. 2):** rank clusters by `q^T c_j` using the
   caller-supplied pre-scaled query (no `1/sqrt(d)` is applied inside the API),
   load whole ranked clusters until the budget in tokens is reached, estimate the next
   `round(m * estimation_zone_fraction)` ranked clusters via
   `Z_hat_j = n_j exp(q^T c_j)` and `N_hat_j = exp(q^T c_j) (sum v_i)`;
   combine with exact attention over retrieved tokens and optional steady
   tokens in a numerically shifted softmax.

## Verification Plan

- **ABC / registry contract:** `KVIndexABC` abstract; `"sieve"` registered and
  constructible; config/build/attention validation.
- **Mathematical properties:** `Sigma_rho` formula/symmetry/PD and metric
  square-root identities; target-weight formula, median zeroing and saturation;
  dominant-key importance; assignment cost formula and Cauchy-Schwarz bound;
  CG solver correctness; moment estimator uses last T0 queries.
- **Algorithm principles:** cluster sizes sum to n, value sums equal total
  values, deterministic build; with `gamma=0` centroids equal cluster means;
  with `gamma>0` centroid matches direct solution of Eq. 8; selection budget
  and non-overlapping estimation zone; full-budget attention equals exact
  attention over indexed (+ steady) keys; partial-budget output matches manual
  Eq. 2.
- **Architecture conformance:** output dtype/shape, `SieveIndex` metadata,
  `SieveSelection` cluster/token reconstruction.

## Risks and Limitations

- **No real-model evaluation:** paper reports RULER/LongBench/reasoning scores
  on Qwen3-4B and Llama-3.1-8B; only synthetic tiny geometry tests and a small
  synthetic benchmark were run here.
- **Single head/single query:** per-head batching, decode-loop flush integration,
  GPU kernels, page loading and CPU offloading are not implemented.
- **RoPE moment placement (Appendix C)** and multi-segment per-segment moment
  estimation are simplified to caller-supplied moments shared across segments.
- **Estimation zone** is counted as a fraction of total clusters; exact paper
  page/token accounting is approximated.
- **MPS:** eigendecomposition falls back to CPU; Python cluster loops make
  build slow on MPS (measured below).

## Status

experimental

## Results

See [results.tsv](results.tsv). Only synthetic measurements; no paper headline
scores were reproduced.
