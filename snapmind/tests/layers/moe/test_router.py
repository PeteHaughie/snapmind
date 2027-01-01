import pytest
import torch


class TestTopKSoftmaxRouter:
    def test_index_and_weight_shapes(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        torch.manual_seed(0)
        router = TopKSoftmaxRouter(d_model=16, n_experts=8, top_k=3)
        x = torch.randn(2, 5, 16)
        indices, weights = router(x)
        assert indices.shape == (10, 3)
        assert indices.dtype == torch.long
        assert weights.shape == (10, 3)
        assert weights.dtype == x.dtype

    def test_indices_in_range_and_unique_per_token(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        torch.manual_seed(1)
        router = TopKSoftmaxRouter(d_model=8, n_experts=6, top_k=4)
        x = torch.randn(7, 8)
        indices, _ = router(x)
        assert indices.min() >= 0
        assert indices.max() < 6
        for row in indices.tolist():
            assert len(set(row)) == 4

    def test_weights_match_manual_topk_softmax(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        torch.manual_seed(2)
        router = TopKSoftmaxRouter(d_model=8, n_experts=5, top_k=2, norm_topk_prob=True)
        x = torch.randn(4, 8)
        indices, weights = router(x)
        scores = torch.softmax(router.gate(x).float(), dim=-1)
        expected_w, expected_i = torch.topk(scores, 2, dim=-1)
        expected_w = expected_w / expected_w.sum(dim=-1, keepdim=True)
        assert torch.equal(indices, expected_i)
        assert torch.allclose(weights, expected_w, atol=1e-6)

    def test_norm_topk_prob_sums_to_one(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        router = TopKSoftmaxRouter(d_model=8, n_experts=8, top_k=3, norm_topk_prob=True)
        x = torch.randn(16, 8)
        _, weights = router(x)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(16), atol=1e-5)

    def test_unnormalized_weights_are_subset_of_softmax(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        router = TopKSoftmaxRouter(d_model=8, n_experts=8, top_k=3, norm_topk_prob=False)
        x = torch.randn(16, 8)
        _, weights = router(x)
        assert (weights.sum(dim=-1) <= 1.0 + 1e-5).all()
        assert (weights > 0).all()

    def test_routed_scaling_factor_scales_weights(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        torch.manual_seed(3)
        base = TopKSoftmaxRouter(d_model=8, n_experts=4, top_k=2, norm_topk_prob=True)
        scaled = TopKSoftmaxRouter(
            d_model=8, n_experts=4, top_k=2, norm_topk_prob=True, routed_scaling_factor=2.5
        )
        scaled.gate.weight.data.copy_(base.gate.weight.data)
        x = torch.randn(5, 8)
        _, w_base = base(x)
        _, w_scaled = scaled(x)
        assert torch.allclose(w_scaled, w_base * 2.5, atol=1e-6)

    def test_deterministic(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        router = TopKSoftmaxRouter(d_model=8, n_experts=4, top_k=2)
        x = torch.randn(6, 8)
        i1, w1 = router(x)
        i2, w2 = router(x)
        assert torch.equal(i1, i2)
        assert torch.equal(w1, w2)

    def test_invalid_config_raises(self):
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        with pytest.raises(ValueError):
            TopKSoftmaxRouter(d_model=8, n_experts=0, top_k=1)
        with pytest.raises(ValueError):
            TopKSoftmaxRouter(d_model=8, n_experts=4, top_k=0)
        with pytest.raises(ValueError):
            TopKSoftmaxRouter(d_model=8, n_experts=4, top_k=5)
