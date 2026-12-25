import pytest
import torch

from snapmind.core.config import SieveConfig
from snapmind.layers.indexer.base import KVIndexABC
from snapmind.layers.indexer.sieve import (
    SieveIndex,
    SieveKVIndex,
    sieve_assignment_cost,
    sieve_conjugate_gradient,
    sieve_metric_matrices,
    sieve_sigma_rho,
    sieve_target_weights,
)


def make_data(n=32, d=8, dv=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randn(n, d, generator=g, dtype=torch.float64)
    values = torch.randn(n, dv, generator=g, dtype=torch.float64)
    queries = torch.randn(24, d, generator=g, dtype=torch.float64)
    query = torch.randn(d, generator=g, dtype=torch.float64)
    return keys, values, queries, query


def small_config(**overrides):
    kwargs = dict(
        num_segments=1,
        keys_per_cluster=4,
        lloyd_iterations=6,
        cg_iterations=6,
        estimation_zone_fraction=0.25,
    )
    kwargs.update(overrides)
    return SieveConfig(**kwargs)


class TestSieveContract:
    def test_kv_index_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            KVIndexABC()

    def test_minimal_subclass_works(self):
        class MinimalIndex(KVIndexABC):
            def build(self, keys, values, query_mean, query_second_moment):
                return {}

            def attention(self, query, keys, values, index, *, budget, steady_keys=None, steady_values=None):
                return torch.zeros(values.shape[1])

        idx = MinimalIndex()
        assert idx.build(None, None, None, None) == {}
        assert idx.attention(torch.zeros(2), None, torch.zeros(1, 3), {}, budget=0).shape == (3,)

    def test_registered_and_dispatchable(self):
        from snapmind.core.registry import KV_INDEX
        from snapmind.layers.indexer import sieve  # noqa: F401

        assert "sieve" in KV_INDEX
        instance = KV_INDEX.create("sieve", config=small_config())
        assert isinstance(instance, SieveKVIndex)
        assert isinstance(instance, KVIndexABC)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"query_moment_tokens": 0},
            {"ridge_rho": -1.0},
            {"target_gamma": -1.0},
            {"num_segments": 0},
            {"keys_per_cluster": 0},
            {"lloyd_iterations": -1},
            {"cg_iterations": -1},
            {"estimation_zone_fraction": -0.1},
            {"estimation_zone_fraction": 1.1},
        ],
    )
    def test_config_validation(self, overrides):
        with pytest.raises(ValueError):
            SieveKVIndex(SieveConfig(**overrides))

    def test_build_validation(self):
        idx = SieveKVIndex(small_config())
        keys, values, queries, _ = make_data()
        mu, sigma = idx.estimate_query_moments(queries)
        with pytest.raises(ValueError):
            idx.build(keys[0], values, mu, sigma)
        with pytest.raises(ValueError):
            idx.build(keys, values[:-1], mu, sigma)
        with pytest.raises(ValueError):
            idx.build(keys, values, mu[:-1], sigma)
        with pytest.raises(ValueError):
            idx.build(keys, values, mu, sigma[:-1])
        with pytest.raises(ValueError):
            idx.build(keys[:0], values[:0], mu, sigma)
        with pytest.raises(ValueError):
            idx.estimate_query_moments(queries.unsqueeze(0))

    def test_attention_validation(self):
        idx = SieveKVIndex(small_config())
        keys, values, queries, query = make_data()
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        with pytest.raises(ValueError):
            idx.attention(query, keys, values, {}, budget=4)
        with pytest.raises(ValueError):
            idx.attention(query[:-1], keys, values, index, budget=4)
        with pytest.raises(ValueError):
            idx.attention(query, keys[:-1], values, index, budget=4)
        with pytest.raises(ValueError):
            idx.attention(query, keys, values, index, budget=4, steady_keys=keys)
        with pytest.raises(ValueError):
            idx.attention(query, keys, values, index, budget=-1)
        with pytest.raises(ValueError):
            idx.select(index, query, budget=4, estimation_zone_fraction=1.5)


class TestSieveMath:
    def test_sigma_rho_formula_and_metric_sqrt(self):
        g = torch.Generator().manual_seed(1)
        q = torch.randn(50, 6, generator=g, dtype=torch.float64)
        sigma = q.T @ q / 50.0
        rho = 10.0
        s_rho = sieve_sigma_rho(sigma, rho)
        expected = sigma + (rho / 6.0) * torch.trace(sigma) * torch.eye(6, dtype=torch.float64)
        assert torch.allclose(s_rho, expected, atol=1e-12)
        assert torch.allclose(s_rho, s_rho.T, atol=1e-12)
        eig = torch.linalg.eigvalsh(s_rho)
        assert float(eig.min().item()) > 0.0
        with pytest.raises(ValueError):
            sieve_sigma_rho(sigma, -1.0)
        with pytest.raises(ValueError):
            sieve_sigma_rho(torch.zeros(2, 3), 1.0)

        sqrt_m, inv_m = sieve_metric_matrices(s_rho)
        assert torch.allclose(sqrt_m @ sqrt_m, s_rho, atol=1e-10)
        assert torch.allclose(inv_m @ inv_m, torch.linalg.inv(s_rho), atol=1e-9)
        assert torch.allclose(sqrt_m @ inv_m, torch.eye(6, dtype=torch.float64), atol=1e-10)
        assert torch.allclose(sqrt_m, sqrt_m.T, atol=1e-12)
        with pytest.raises(ValueError):
            sieve_metric_matrices(torch.zeros(2, 3))

    def test_target_weights_formula_and_median(self):
        g = torch.Generator().manual_seed(2)
        keys = torch.randn(12, 5, generator=g, dtype=torch.float64)
        q = torch.randn(40, 5, generator=g, dtype=torch.float64)
        mu = q.mean(dim=0)
        sigma = q.T @ q / 40.0
        s_rho = sieve_sigma_rho(sigma, 10.0)
        log_omega, s, kbar = sieve_target_weights(keys, mu, s_rho)
        assert torch.allclose(kbar, keys.mean(dim=0), atol=1e-12)
        sigma0 = s_rho - torch.outer(mu, mu)
        centered = keys - kbar
        expected_log = centered @ mu + 0.5 * ((centered @ sigma0) * centered).sum(-1)
        assert torch.allclose(log_omega, expected_log, atol=1e-10)
        tau = torch.median(log_omega)
        expected_s = torch.clamp(torch.tanh(0.5 * (log_omega - tau)), min=0.0)
        assert torch.allclose(s, expected_s, atol=1e-12)
        assert float(s.min().item()) >= 0.0
        assert float(s.max().item()) <= 1.0
        # Keys at or below median have zero importance; top keys have positive importance.
        assert torch.all(s[log_omega <= tau] == 0)
        assert float(s[log_omega == log_omega.max()].item()) > 0.0

    def test_target_term_protects_dominant_key(self):
        # Paper Example 4.1: k1=2*(1,0) has twice the norm of angular neighbors.
        import math

        a = math.radians(5.0)
        keys = torch.tensor([[2.0, 0.0], [math.cos(a), math.sin(a)], [math.cos(a), -math.sin(a)]], dtype=torch.float64)
        mu = torch.tensor([5.0, 0.0], dtype=torch.float64)
        sigma = torch.outer(mu, mu)
        s_rho = sieve_sigma_rho(sigma, 10.0)
        log_omega, s, _ = sieve_target_weights(keys, mu, s_rho)
        assert int(s.argmax().item()) == 0
        assert float(s[0].item()) > 0.0
        assert log_omega[0] > torch.median(log_omega)

    def test_assignment_cost_formula_and_cauchy_schwarz(self):
        g = torch.Generator().manual_seed(3)
        n, m, d = 10, 4, 5
        k_tilde = torch.randn(n, d, generator=g, dtype=torch.float64)
        centroids = torch.randn(m, d, generator=g, dtype=torch.float64)
        s = torch.rand(n, generator=g, dtype=torch.float64)
        m_hat = torch.randn(n, d, generator=g, dtype=torch.float64)
        m_hat = m_hat / m_hat.norm(dim=1, keepdim=True)
        gamma = 2.0
        cost = sieve_assignment_cost(k_tilde, centroids, s, m_hat, gamma)
        diff = k_tilde.unsqueeze(1) - centroids.unsqueeze(0)
        dist2 = (diff * diff).sum(-1)
        proj = (diff * m_hat.unsqueeze(1)).sum(-1)
        expected = dist2 + gamma * s.unsqueeze(1) * proj * proj
        assert torch.allclose(cost, expected, atol=1e-12)
        # gamma=0 is plain squared Euclidean distance.
        cost0 = sieve_assignment_cost(k_tilde, centroids, s, m_hat, 0.0)
        assert torch.allclose(cost0, dist2, atol=1e-12)
        # Target term <= gamma s * dist2
        assert torch.all(cost - dist2 <= gamma * s.unsqueeze(1) * dist2 + 1e-12)

    def test_conjugate_gradient(self):
        g = torch.Generator().manual_seed(4)
        d = 4
        A = torch.randn(d, d, generator=g, dtype=torch.float64)
        A = A.T @ A + 2.0 * torch.eye(d, dtype=torch.float64)
        b = torch.randn(d, generator=g, dtype=torch.float64)
        x = sieve_conjugate_gradient(lambda v: A @ v, b, torch.zeros(d, dtype=torch.float64), 20)
        expected = torch.linalg.solve(A, b)
        assert torch.allclose(x, expected, atol=1e-8)
        # Six iterations should reduce residual for a well-conditioned system (cond <=1+gamma=3).
        x6 = sieve_conjugate_gradient(lambda v: A @ v, b, torch.zeros(d, dtype=torch.float64), 6)
        assert float((A @ x6 - b).norm().item()) < float(b.norm().item()) * 1e-3
        # Zero iterations leaves x0.
        x0 = torch.ones(d, dtype=torch.float64)
        assert torch.equal(sieve_conjugate_gradient(lambda v: A @ v, b, x0, 0), x0)

    def test_estimate_query_moments_uses_last_t0(self):
        idx = SieveKVIndex(SieveConfig(query_moment_tokens=5))
        g = torch.Generator().manual_seed(5)
        queries = torch.randn(12, 4, generator=g, dtype=torch.float64)
        mu, sigma = idx.estimate_query_moments(queries)
        last = queries[-5:]
        assert torch.allclose(mu, last.mean(dim=0), atol=1e-12)
        assert torch.allclose(sigma, last.T @ last / 5.0, atol=1e-12)


class TestSieveBuild:
    def test_build_shapes_sums_and_determinism(self):
        keys, values, queries, _ = make_data(n=40, d=6, dv=3, seed=6)
        idx = SieveKVIndex(small_config(num_segments=2, keys_per_cluster=5, lloyd_iterations=4))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        assert isinstance(index, SieveIndex)
        assert index.num_keys == 40
        assert index.assignments.shape == (40,)
        assert int(index.sizes.sum().item()) == 40
        assert index.centroids.shape[0] == index.num_clusters == int(index.sizes.numel())
        assert index.value_sums.shape == (index.num_clusters, 3)
        assert torch.allclose(index.value_sums.sum(dim=0), values.sum(dim=0), atol=1e-10)
        assert int(index.assignments.min().item()) >= 0
        assert int(index.assignments.max().item()) < index.num_clusters
        index2 = idx.build(keys, values, mu, sigma)
        assert torch.allclose(index.centroids, index2.centroids, atol=1e-12)
        assert torch.equal(index.assignments, index2.assignments)

    def test_gamma_zero_centroids_are_cluster_means(self):
        keys, values, queries, _ = make_data(n=24, d=5, dv=4, seed=7)
        idx = SieveKVIndex(
            small_config(target_gamma=0.0, keys_per_cluster=4, lloyd_iterations=10, cg_iterations=6)
        )
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        for j in range(index.num_clusters):
            members = index.cluster_members(j)
            if members.numel() == 0:
                continue
            expected = keys[members].mean(dim=0)
            assert torch.allclose(index.centroids[j], expected, atol=1e-8)

    def test_target_weighted_centroid_stationarity(self):
        keys, values, queries, _ = make_data(n=16, d=5, dv=2, seed=8)
        idx = SieveKVIndex(
            small_config(
                num_segments=1,
                keys_per_cluster=100,  # one cluster
                lloyd_iterations=1,
                cg_iterations=80,
                target_gamma=2.0,
                ridge_rho=5.0,
            )
        )
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        assert index.num_clusters == 1
        # Directly solve Eq. 8 in whitened coordinates for the single cluster.
        s_rho = sieve_sigma_rho(sigma, 5.0)
        sqrt_m, inv_m = sieve_metric_matrices(s_rho)
        kbar = keys.mean(dim=0)
        centered = keys - kbar
        k_tilde = centered @ sqrt_m
        sigma0 = s_rho - torch.outer(mu, mu)
        log_omega = centered @ mu + 0.5 * ((centered @ sigma0) * centered).sum(-1)
        tau = torch.median(log_omega)
        s = torch.clamp(torch.tanh(0.5 * (log_omega - tau)), min=0.0)
        m_tilde = (mu.unsqueeze(0) + centered @ sigma0) @ inv_m
        m_hat = m_tilde / torch.linalg.vector_norm(m_tilde, dim=1, keepdim=True)
        gamma = 2.0
        G = keys.shape[0] * torch.eye(5, dtype=torch.float64) + gamma * (
            s.unsqueeze(1) * m_hat
        ).T @ m_hat
        rhs = (k_tilde + gamma * s.unsqueeze(1) * (k_tilde * m_hat).sum(1, keepdim=True) * m_hat).sum(0)
        c_tilde = torch.linalg.solve(G, rhs)
        expected_centroid = c_tilde @ inv_m + kbar
        assert torch.allclose(index.centroids[0], expected_centroid, atol=1e-8)


class TestSieveSelectionAndAttention:
    def test_rank_clusters_descending_and_stable(self):
        index = SieveIndex(
            centroids=torch.tensor([[1.0, 0.0], [2.0, 0.0], [2.0, 0.0]], dtype=torch.float64),
            sizes=torch.tensor([1, 1, 1]),
            value_sums=torch.zeros(3, 1, dtype=torch.float64),
            assignments=torch.tensor([0, 1, 2]),
            num_keys=3,
            num_clusters=3,
        )
        order, logits = index.rank_clusters(torch.tensor([1.0, 0.0], dtype=torch.float64))
        assert order.tolist() == [1, 2, 0]
        assert torch.allclose(logits, torch.tensor([2.0, 2.0, 1.0], dtype=torch.float64))

    def test_selection_budget_estimation_and_overlap(self):
        keys, values, queries, query = make_data(n=20, d=4, dv=2, seed=9)
        idx = SieveKVIndex(small_config(keys_per_cluster=4, estimation_zone_fraction=0.5))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        sel = idx.select(index, query, budget=5)
        order, scores = index.rank_clusters(query)
        assert sel.selected_clusters.tolist() == order[: len(sel.selected_clusters)].tolist()
        assert len(sel.selected_clusters) >= 1
        token_total = int(index.sizes[sel.selected_clusters].sum().item())
        assert token_total >= 5
        # previous cluster alone was below budget (unless single cluster covers it)
        if len(sel.selected_clusters) > 1:
            prev = int(index.sizes[sel.selected_clusters[:-1]].sum().item())
            assert prev < 5
        sel_set = set(sel.selected_clusters.tolist())
        est_set = set(sel.estimated_clusters.tolist())
        assert not (sel_set & est_set)
        assert len(sel.estimated_clusters) == min(
            index.num_clusters - len(sel_set), max(0, int(round(index.num_clusters * 0.5)))
        )
        # selected token indices exactly union of member sets
        expected_tokens = torch.cat([index.cluster_members(int(c)) for c in sel.selected_clusters]) if len(sel.selected_clusters) else torch.zeros(0, dtype=torch.long)
        assert torch.equal(sel.selected_tokens, expected_tokens)

    def test_selection_zero_and_full_budget(self):
        keys, values, queries, query = make_data(n=16, d=4, dv=2, seed=10)
        idx = SieveKVIndex(small_config(keys_per_cluster=4, estimation_zone_fraction=0.0))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        zero = idx.select(index, query, budget=0)
        assert zero.selected_clusters.numel() == 0
        assert zero.selected_tokens.numel() == 0
        full = idx.select(index, query, budget=index.num_keys)
        assert len(full.selected_clusters) == index.num_clusters
        assert full.estimated_clusters.numel() == 0
        assert full.selected_tokens.numel() == index.num_keys

    def test_full_budget_attention_equals_exact_attention(self):
        keys, values, queries, query = make_data(n=24, d=6, dv=3, seed=11)
        idx = SieveKVIndex(small_config(keys_per_cluster=4))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        out = idx.attention(query, keys, values, index, budget=index.num_keys)
        exact = torch.softmax(keys @ query, dim=0) @ values
        assert torch.allclose(out, exact, atol=1e-10)

    def test_full_budget_with_steady_equals_combined_exact_attention(self):
        keys, values, queries, query = make_data(n=18, d=5, dv=2, seed=12)
        g = torch.Generator().manual_seed(13)
        steady_k = torch.randn(4, 5, generator=g, dtype=torch.float64)
        steady_v = torch.randn(4, 2, generator=g, dtype=torch.float64)
        idx = SieveKVIndex(small_config(keys_per_cluster=3))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        out = idx.attention(query, keys, values, index, budget=index.num_keys, steady_keys=steady_k, steady_values=steady_v)
        all_k = torch.cat([steady_k, keys], dim=0)
        all_v = torch.cat([steady_v, values], dim=0)
        exact = torch.softmax(all_k @ query, dim=0) @ all_v
        assert torch.allclose(out, exact, atol=1e-10)

    def test_attention_matches_manual_eq2_with_estimation_zone(self):
        keys, values, queries, query = make_data(n=20, d=4, dv=3, seed=14)
        idx = SieveKVIndex(small_config(keys_per_cluster=3, estimation_zone_fraction=0.5))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        budget = 4
        out = idx.attention(query, keys, values, index, budget=budget)
        sel = idx.select(index, query, budget)
        # manual Eq 2
        exact_logits = keys[sel.selected_tokens] @ query
        exact_num = (torch.exp(exact_logits).unsqueeze(1) * values[sel.selected_tokens]).sum(0)
        exact_den = torch.exp(exact_logits).sum()
        est_logits = index.centroids[sel.estimated_clusters] @ query
        est_w = torch.exp(est_logits)
        est_num = (est_w.unsqueeze(1) * index.value_sums[sel.estimated_clusters]).sum(0)
        est_den = (est_w * index.sizes[sel.estimated_clusters].to(torch.float64)).sum()
        expected = (exact_num + est_num) / (exact_den + est_den)
        assert torch.allclose(out, expected, atol=1e-10)

    def test_attention_zero_when_no_clusters_used(self):
        keys, values, queries, query = make_data(n=8, d=4, dv=2, seed=15)
        idx = SieveKVIndex(small_config(keys_per_cluster=4, estimation_zone_fraction=0.0))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        out = idx.attention(query, keys, values, index, budget=0)
        assert torch.equal(out, torch.zeros(2, dtype=torch.float64))

    def test_attention_preserves_query_dtype(self):
        keys, values, queries, query = make_data(n=12, d=4, dv=2, seed=16)
        idx = SieveKVIndex(small_config(keys_per_cluster=4))
        mu, sigma = idx.estimate_query_moments(queries)
        index = idx.build(keys, values, mu, sigma)
        out32 = idx.attention(query.to(torch.float32), keys.to(torch.float32), values.to(torch.float32), index, budget=12)
        assert out32.dtype == torch.float32
        out64 = idx.attention(query, keys, values, index, budget=12)
        assert out64.dtype == torch.float64
