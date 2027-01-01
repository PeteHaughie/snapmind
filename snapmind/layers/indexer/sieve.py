# ─── SECTION: SIEVE Query-Induced Sparse KV Index ────────
"""Training-free query-induced cluster index for sparse attention.

Reference: Nguyen et al., "SIEVE: Estimate-Aware Clustering in the
Query-Induced Space for Sparse Attention", arXiv:2612.40324 (2026).

Implements Algorithm 1: Whitened/Sigma_rho k-means with a key-importance
target term (Eqs. 3, 7, 8), target-weighted centroids solved with conjugate
gradient, and estimate-aware sparse attention with a cluster index (Eq. 2).

Query-scaling convention: all public entry points expect queries already
pre-scaled by ``1 / sqrt(d)`` (the paper's logit convention ``<q, k_i>``).
Neither :meth:`SieveKVIndex.estimate_query_moments`, :meth:`SieveKVIndex.build`,
nor :meth:`SieveKVIndex.attention` applies a ``1 / sqrt(d)`` factor; unscaled
queries change the softmax temperature even at full retrieval budget. Queries
used to estimate moments and moments supplied directly to ``build()`` must
follow the same scaling convention.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from snapmind.core.config import SieveConfig
from snapmind.core.registry import KV_INDEX
from snapmind.layers.indexer.base import KVIndexABC


# ─── SECTION: SIEVE Math Helpers ──────────────────────────
def sieve_sigma_rho(second_moment: torch.Tensor, ridge_rho: float) -> torch.Tensor:
    """Robust metric ``Sigma_rho = Sigma + (rho / d) tr(Sigma) I`` (Lemma 4.3)."""
    if second_moment.ndim != 2 or second_moment.shape[0] != second_moment.shape[1]:
        raise ValueError("second_moment must be a square matrix")
    d = second_moment.shape[0]
    if ridge_rho < 0:
        raise ValueError("ridge_rho must be non-negative")
    trace = torch.trace(second_moment)
    eye = torch.eye(d, device=second_moment.device, dtype=second_moment.dtype)
    return second_moment + (ridge_rho / float(d)) * trace * eye


def sieve_metric_matrices(
    sigma_rho: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return symmetric ``(Sigma_rho^{1/2}, Sigma_rho^{-1/2})`` via eigensolve."""
    if sigma_rho.ndim != 2 or sigma_rho.shape[0] != sigma_rho.shape[1]:
        raise ValueError("sigma_rho must be a square matrix")
    device = sigma_rho.device
    dtype = sigma_rho.dtype
    sym = 0.5 * (sigma_rho + sigma_rho.transpose(0, 1))
    eig_device = torch.device("cpu") if device.type == "mps" else device
    vals, vecs = torch.linalg.eigh(sym.to(device=eig_device))
    max_val = float(vals.abs().max().item()) if vals.numel() > 0 else 1.0
    floor = max(1e-12, max_val * 1e-12)
    vals = torch.clamp(vals, min=floor)
    sqrt_vals = torch.sqrt(vals)
    inv_vals = 1.0 / sqrt_vals
    sqrt_mat = (vecs * sqrt_vals) @ vecs.transpose(0, 1)
    inv_mat = (vecs * inv_vals) @ vecs.transpose(0, 1)
    return sqrt_mat.to(device=device, dtype=dtype), inv_mat.to(device=device, dtype=dtype)


def sieve_target_weights(
    keys: torch.Tensor,
    query_mean: torch.Tensor,
    sigma_rho: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(log_omega, s_i, kbar)`` for a segment (Sec. 4.3).

    ``log omega_i = <mu, k_i - kbar> + 1/2 (k_i - kbar)^T Sigma_{0,rho} (k_i - kbar)``
    and ``s_i = max(tanh(1/2 (log omega_i - median(log omega))), 0)``.
    Also returns the whitened-space axis helper pieces via ``m_hat`` computed
    by :func:`sieve_whitened_targets`.
    """
    if keys.ndim != 2:
        raise ValueError("keys must be 2-D")
    kbar = keys.mean(dim=0)
    centered = keys - kbar
    sigma0 = sigma_rho - torch.outer(query_mean, query_mean)
    log_omega = centered @ query_mean + 0.5 * ((centered @ sigma0) * centered).sum(dim=-1)
    tau = torch.median(log_omega)
    importance = torch.clamp(torch.tanh(0.5 * (log_omega - tau)), min=0.0)
    return log_omega, importance, kbar


def sieve_assignment_cost(
    k_tilde: torch.Tensor,
    centroids_tilde: torch.Tensor,
    importance: torch.Tensor,
    m_hat: torch.Tensor,
    target_gamma: float,
) -> torch.Tensor:
    """Pairwise assignment cost Eq. 7: ``||k~_i - c~||^2 + gamma s_i <m_hat_i, k~_i - c~>^2``.

    Computed with matrix products over ``(n, d)`` and ``(m, d)`` so only an
    ``(n, m)`` cost matrix is materialized instead of ``(n, m, d)`` temporaries.
    """
    k_sq = (k_tilde * k_tilde).sum(dim=-1, keepdim=True)
    c_sq = (centroids_tilde * centroids_tilde).sum(dim=-1).unsqueeze(0)
    dist_sq = torch.clamp(k_sq + c_sq - 2.0 * (k_tilde @ centroids_tilde.transpose(0, 1)), min=0.0)
    if target_gamma == 0.0:
        return dist_sq
    axis_proj = (m_hat * k_tilde).sum(dim=-1, keepdim=True) - m_hat @ centroids_tilde.transpose(0, 1)
    return dist_sq + target_gamma * importance.unsqueeze(1) * axis_proj * axis_proj


def sieve_conjugate_gradient(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    x0: torch.Tensor,
    iterations: int,
) -> torch.Tensor:
    """Solve a small SPD system with the given number of CG iterations."""
    x = x0.clone()
    r = rhs - matvec(x)
    p = r.clone()
    rs_old = torch.dot(r, r)
    for _ in range(max(0, int(iterations))):
        if float(rs_old.item()) <= 1e-24:
            break
        ap = matvec(p)
        pap = torch.dot(p, ap)
        if float(pap.item()) <= 1e-24:
            break
        alpha = rs_old / pap
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = torch.dot(r, r)
        if float(rs_new.item()) <= 1e-24:
            break
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new
    return x


# ─── SECTION: Index Data Model ────────────────────────────
@dataclass
class SieveIndex:
    """Cluster metadata produced by :meth:`SieveKVIndex.build`."""

    centroids: torch.Tensor  # (m, d) original key coordinates
    sizes: torch.Tensor  # (m,) integer cluster sizes
    value_sums: torch.Tensor  # (m, dv) sum of values per cluster (= n_j vbar_j)
    assignments: torch.Tensor  # (n,) cluster id per indexed key
    num_keys: int
    num_clusters: int
    member_ids: torch.Tensor | None = None  # (n,) token ids grouped by cluster
    member_offsets: torch.Tensor | None = None  # (m + 1,) slice offsets into member_ids

    def rank_clusters(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cluster_order, ordered_centroid_logits)`` descending by logit."""
        q = query.to(device=self.centroids.device, dtype=self.centroids.dtype)
        scores = self.centroids @ q
        order = torch.argsort(scores, descending=True, stable=True)
        return order, scores[order]

    def cluster_members(self, cluster_id: int) -> torch.Tensor:
        cid = int(cluster_id)
        if self.member_ids is not None and self.member_offsets is not None:
            if cid < 0 or cid + 1 >= int(self.member_offsets.numel()):
                return torch.zeros(0, device=self.assignments.device, dtype=torch.long)
            start = int(self.member_offsets[cid].item())
            end = int(self.member_offsets[cid + 1].item())
            return self.member_ids[start:end]
        return torch.nonzero(self.assignments == cid, as_tuple=False).flatten()


@dataclass
class SieveSelection:
    """Clusters chosen for exact retrieval and for centroid estimation."""

    selected_clusters: torch.Tensor
    estimated_clusters: torch.Tensor
    selected_tokens: torch.Tensor


# ─── SECTION: SIEVE Index ─────────────────────────────────
# ANCHOR: SieveKVIndex
@KV_INDEX.register("sieve")
class SieveKVIndex(KVIndexABC):
    """SIEVE sparse-attention KV cluster index and estimate-aware attention.

    All queries, query moments, and centroid/key logits use the paper's logit
    convention ``<q, k>``; callers must pre-scale model queries by
    ``1 / sqrt(d)``. No extra scaling is applied internally.
    """

    def __init__(self, config: SieveConfig | None = None) -> None:
        self.config = config if config is not None else SieveConfig()
        self._validate_config(self.config)

    @staticmethod
    def _validate_config(cfg: SieveConfig) -> None:
        if cfg.query_moment_tokens < 1:
            raise ValueError("query_moment_tokens must be >= 1")
        if cfg.ridge_rho < 0:
            raise ValueError("ridge_rho must be non-negative")
        if cfg.target_gamma < 0:
            raise ValueError("target_gamma must be non-negative")
        if cfg.num_segments < 1:
            raise ValueError("num_segments must be >= 1")
        if cfg.keys_per_cluster < 1:
            raise ValueError("keys_per_cluster must be >= 1")
        if cfg.lloyd_iterations < 0:
            raise ValueError("lloyd_iterations must be non-negative")
        if cfg.cg_iterations < 0:
            raise ValueError("cg_iterations must be non-negative")
        if not (0.0 <= cfg.estimation_zone_fraction <= 1.0):
            raise ValueError("estimation_zone_fraction must be in [0, 1]")

    @staticmethod
    def _work_dtype(device: torch.device) -> torch.dtype:
        return torch.float32 if device.type == "mps" else torch.float64

    def estimate_query_moments(self, recent_queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate ``(mu, Sigma)`` from the last T0 queries (2-D ``(T, d)``).

        ``recent_queries`` must be pre-scaled by ``1 / sqrt(d)`` to match the
        scaling convention used by :meth:`build` and :meth:`attention`.
        """
        if recent_queries.ndim != 2:
            raise ValueError("recent_queries must have shape (T, d)")
        t0 = min(self.config.query_moment_tokens, recent_queries.shape[0])
        if t0 < 1:
            raise ValueError("recent_queries must contain at least one query")
        device = recent_queries.device
        dtype = self._work_dtype(device)
        q = recent_queries[-t0:].to(device=device, dtype=dtype)
        mean = q.mean(dim=0)
        second = (q.transpose(0, 1) @ q) / float(t0)
        return mean, second

    # ─── build ───
    def build(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        query_mean: torch.Tensor,
        query_second_moment: torch.Tensor,
    ) -> SieveIndex:
        """Build a SIEVE cluster index for one indexed segment (Algorithm 1).

        ``query_mean`` and ``query_second_moment`` must be computed from queries
        pre-scaled by ``1 / sqrt(d)`` (the same convention as
        :meth:`estimate_query_moments` and :meth:`attention`).
        """
        if keys.ndim != 2 or values.ndim != 2:
            raise ValueError("keys and values must be 2-D")
        if keys.shape[0] != values.shape[0]:
            raise ValueError("keys and values must have the same number of rows")
        n, d = keys.shape
        if n < 1:
            raise ValueError("at least one key is required")
        if query_mean.shape != (d,):
            raise ValueError("query_mean must have shape (d,)")
        if query_second_moment.shape != (d, d):
            raise ValueError("query_second_moment must have shape (d, d)")
        device = keys.device
        work_dtype = self._work_dtype(device)
        if values.device != device or query_mean.device != device or query_second_moment.device != device:
            raise ValueError("keys, values, and query moments must be on the same device")
        k = keys.to(dtype=work_dtype)
        v = values.to(dtype=work_dtype)
        mu = query_mean.to(dtype=work_dtype)
        sigma = query_second_moment.to(dtype=work_dtype)

        sigma_rho = sieve_sigma_rho(sigma, float(self.config.ridge_rho))
        sigma_sqrt, sigma_inv_sqrt = sieve_metric_matrices(sigma_rho)
        sigma0 = sigma_rho - torch.outer(mu, mu)

        num_segments = max(1, min(int(self.config.num_segments), n))
        all_centroids: list[torch.Tensor] = []
        all_sizes: list[torch.Tensor] = []
        all_value_sums: list[torch.Tensor] = []
        global_assignments = torch.zeros(n, device=device, dtype=torch.long)
        cluster_offset = 0
        gamma = float(self.config.target_gamma)

        for seg_idx in range(num_segments):
            start = seg_idx * n // num_segments
            end = (seg_idx + 1) * n // num_segments
            if end <= start:
                continue
            ks = k[start:end]
            vs = v[start:end]
            ns = ks.shape[0]
            kbar = ks.mean(dim=0)
            centered = ks - kbar
            k_tilde = centered @ sigma_sqrt  # (ns, d)
            log_omega = centered @ mu + 0.5 * ((centered @ sigma0) * centered).sum(dim=-1)
            tau = torch.median(log_omega)
            importance = torch.clamp(torch.tanh(0.5 * (log_omega - tau)), min=0.0)
            m_tilde = (mu.unsqueeze(0) + centered @ sigma0) @ sigma_inv_sqrt
            norms = torch.linalg.vector_norm(m_tilde, dim=1, keepdim=True)
            safe_norms = torch.where(norms > 1e-12, norms, torch.ones_like(norms))
            m_hat = torch.where(norms > 1e-12, m_tilde / safe_norms, torch.zeros_like(m_tilde))

            m_seg = max(1, min(ns, int(round(ns / float(self.config.keys_per_cluster)))))
            init_idx = (torch.arange(m_seg, device=device) * ns // m_seg).long()
            centroids_tilde = k_tilde[init_idx].clone()

            iterations = int(self.config.lloyd_iterations)
            if iterations == 0:
                assignments = sieve_assignment_cost(
                    k_tilde, centroids_tilde, importance, m_hat, gamma
                ).argmin(dim=1)
            else:
                assignments = torch.zeros(ns, device=device, dtype=torch.long)
            for _ in range(iterations):
                cost = sieve_assignment_cost(k_tilde, centroids_tilde, importance, m_hat, gamma)
                assignments = cost.argmin(dim=1)
                for j in range(m_seg):
                    mask = assignments == j
                    nj = int(mask.sum().item())
                    if nj == 0:
                        continue
                    kj = k_tilde[mask]
                    sj = importance[mask]
                    mj = m_hat[mask]
                    weighted = kj + gamma * sj.unsqueeze(1) * (kj * mj).sum(dim=1, keepdim=True) * mj
                    rhs = weighted.sum(dim=0)

                    def matvec(vec: torch.Tensor, nj: int = nj, sj: torch.Tensor = sj, mj: torch.Tensor = mj) -> torch.Tensor:
                        return nj * vec + gamma * (((mj @ vec) * sj).unsqueeze(1) * mj).sum(dim=0)

                    centroids_tilde[j] = sieve_conjugate_gradient(
                        matvec, rhs, centroids_tilde[j], int(self.config.cg_iterations)
                    )

            seg_centroids = centroids_tilde @ sigma_inv_sqrt + kbar
            seg_sizes = torch.zeros(m_seg, device=device, dtype=torch.long)
            seg_value_sums = torch.zeros(m_seg, vs.shape[1], device=device, dtype=work_dtype)
            for j in range(m_seg):
                mask = assignments == j
                nj = int(mask.sum().item())
                seg_sizes[j] = nj
                if nj > 0:
                    seg_value_sums[j] = vs[mask].sum(dim=0)
            all_centroids.append(seg_centroids)
            all_sizes.append(seg_sizes)
            all_value_sums.append(seg_value_sums)
            global_assignments[start:end] = assignments + cluster_offset
            cluster_offset += m_seg

        centroids = torch.cat(all_centroids, dim=0)
        sizes = torch.cat(all_sizes, dim=0)
        value_sums = torch.cat(all_value_sums, dim=0)
        num_clusters = int(centroids.shape[0])
        member_ids = torch.argsort(global_assignments, stable=True)
        counts = torch.zeros(num_clusters, device=device, dtype=torch.long)
        counts.scatter_add_(0, global_assignments, torch.ones(n, device=device, dtype=torch.long))
        member_offsets = torch.zeros(num_clusters + 1, device=device, dtype=torch.long)
        member_offsets[1:] = torch.cumsum(counts, dim=0)
        return SieveIndex(
            centroids=centroids,
            sizes=sizes,
            value_sums=value_sums,
            assignments=global_assignments,
            num_keys=n,
            num_clusters=num_clusters,
            member_ids=member_ids,
            member_offsets=member_offsets,
        )

    # ─── selection / attention ───
    def select(
        self,
        index: SieveIndex,
        query: torch.Tensor,
        budget: int,
        estimation_zone_fraction: float | None = None,
    ) -> SieveSelection:
        """Choose retrieval clusters (until budget tokens) and estimation-zone clusters."""
        if budget < 0:
            raise ValueError("budget must be non-negative")
        if index.num_keys != index.assignments.numel():
            raise ValueError("index assignments do not match num_keys")
        order_all, _ = index.rank_clusters(query)
        sizes_on_device = index.sizes.to(device=order_all.device)
        order = order_all[sizes_on_device[order_all] > 0]
        selected: list[int] = []
        selected_tokens_count = 0
        pos = 0
        for cid in order.tolist():
            if selected_tokens_count >= budget:
                break
            selected.append(int(cid))
            selected_tokens_count += int(index.sizes[int(cid)].item())
            pos += 1
        frac = (
            float(self.config.estimation_zone_fraction)
            if estimation_zone_fraction is None
            else float(estimation_zone_fraction)
        )
        if frac < 0 or frac > 1:
            raise ValueError("estimation_zone_fraction must be in [0, 1]")
        remaining = order[pos:].tolist() if pos < len(order) else []
        n_est = min(len(remaining), max(0, int(round(len(order) * frac))))
        estimated = remaining[:n_est]
        selected_tensor = torch.tensor(selected, device=order.device, dtype=torch.long)
        estimated_tensor = torch.tensor(estimated, device=order.device, dtype=torch.long)
        if selected:
            token_parts = [index.cluster_members(cid) for cid in selected]
            selected_tokens = torch.cat(token_parts, dim=0)
        else:
            selected_tokens = torch.zeros(0, device=order.device, dtype=torch.long)
        return SieveSelection(
            selected_clusters=selected_tensor,
            estimated_clusters=estimated_tensor,
            selected_tokens=selected_tokens,
        )

    def attention(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        index: object,
        *,
        budget: int,
        steady_keys: torch.Tensor | None = None,
        steady_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Estimate-aware sparse attention output for one query (Eq. 2).

        ``query`` must already be pre-scaled by ``1 / sqrt(d)``: this method
        applies no attention scale factor, so logits are ``keys @ query`` and
        centroid logits use the same pre-scaled query. Unscaled model queries
        would alter the softmax temperature even at full retrieval budget.
        """
        if not isinstance(index, SieveIndex):
            raise ValueError("index must be a SieveIndex from build()")
        if query.ndim != 1 or keys.ndim != 2 or values.ndim != 2:
            raise ValueError("query must be (d,), keys (n, d), values (n, dv)")
        if keys.shape[0] != index.num_keys or values.shape[0] != index.num_keys:
            raise ValueError("keys/values length must match the built index")
        if keys.shape[1] != index.centroids.shape[1]:
            raise ValueError("keys dimension must match the built index")
        if values.shape[1] != index.value_sums.shape[1]:
            raise ValueError("values dimension must match the built index")
        if query.shape[0] != keys.shape[1]:
            raise ValueError("query dimension must match keys")
        if keys.shape[0] != values.shape[0]:
            raise ValueError("keys and values must have the same length")
        if (steady_keys is None) != (steady_values is None):
            raise ValueError("steady_keys and steady_values must be provided together")
        if steady_keys is not None and steady_values is not None:
            if steady_keys.ndim != 2 or steady_values.ndim != 2:
                raise ValueError("steady_keys/steady_values must be 2-D")
            if steady_keys.shape[0] != steady_values.shape[0]:
                raise ValueError("steady_keys and steady_values must have the same length")
            if steady_keys.shape[1] != keys.shape[1] or steady_values.shape[1] != values.shape[1]:
                raise ValueError("steady key/value dimensions must match the indexed cache")

        device = query.device
        if keys.device != device or values.device != device:
            raise ValueError("query, keys, and values must be on the same device")
        out_dtype = query.dtype
        work_dtype = self._work_dtype(device)
        q = query.to(dtype=work_dtype)

        selection = self.select(index, q, budget)
        exact_logits_parts: list[torch.Tensor] = []
        exact_values_parts: list[torch.Tensor] = []
        if selection.selected_tokens.numel() > 0:
            tok = selection.selected_tokens
            selected_k = keys[tok].to(dtype=work_dtype)
            selected_v = values[tok].to(dtype=work_dtype)
            exact_logits_parts.append(selected_k @ q)
            exact_values_parts.append(selected_v)
        if steady_keys is not None and steady_values is not None and steady_keys.shape[0] > 0:
            sk = steady_keys.to(device=device, dtype=work_dtype)
            sv = steady_values.to(device=device, dtype=work_dtype)
            exact_logits_parts.append(sk @ q)
            exact_values_parts.append(sv)

        if exact_logits_parts:
            exact_logits = torch.cat(exact_logits_parts, dim=0)
            exact_values = torch.cat(exact_values_parts, dim=0)
        else:
            exact_logits = torch.zeros(0, device=device, dtype=work_dtype)
            exact_values = torch.zeros(0, values.shape[1], device=device, dtype=work_dtype)

        est_ids = selection.estimated_clusters
        if est_ids.numel() > 0:
            est_logits = index.centroids.to(device=device, dtype=work_dtype)[est_ids] @ q
            est_sizes = index.sizes.to(device=device, dtype=work_dtype)[est_ids]
            est_vsums = index.value_sums.to(device=device, dtype=work_dtype)[est_ids]
        else:
            est_logits = torch.zeros(0, device=device, dtype=work_dtype)
            est_sizes = torch.zeros(0, device=device, dtype=work_dtype)
            est_vsums = torch.zeros(0, values.shape[1], device=device, dtype=work_dtype)

        all_logits = torch.cat([exact_logits, est_logits], dim=0)
        if all_logits.numel() == 0:
            return torch.zeros(values.shape[1], device=device, dtype=out_dtype)
        shift = torch.max(all_logits)
        exact_w = torch.exp(exact_logits - shift) if exact_logits.numel() > 0 else exact_logits
        est_w = torch.exp(est_logits - shift) if est_logits.numel() > 0 else est_logits
        numerator = (exact_w @ exact_values) if exact_logits.numel() > 0 else torch.zeros(
            values.shape[1], device=device, dtype=work_dtype
        )
        denominator = exact_w.sum() if exact_logits.numel() > 0 else torch.zeros((), device=device, dtype=work_dtype)
        if est_ids.numel() > 0:
            numerator = numerator + (est_w.unsqueeze(1) * est_vsums).sum(dim=0)
            denominator = denominator + (est_w * est_sizes).sum()
        if float(denominator.item()) <= 0.0:
            return torch.zeros(values.shape[1], device=device, dtype=out_dtype)
        return (numerator / denominator).to(dtype=out_dtype)


# ENDANCHOR: SieveKVIndex
# ─── ENDSECTION: SIEVE Query-Induced Sparse KV Index ─────
