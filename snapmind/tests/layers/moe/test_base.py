import pytest
import torch

from snapmind.core.registry import ROUTER


class TestRouterABC:
    def test_cannot_instantiate_directly(self):
        from snapmind.layers.moe.base import RouterABC

        with pytest.raises(TypeError):
            RouterABC()

    def test_minimal_subclass_works(self):
        from snapmind.layers.moe.base import RouterABC

        class MinimalRouter(RouterABC):
            n_experts = 2
            top_k = 1

            def forward(self, x):
                n = x.shape[0]
                return torch.zeros(n, 1, dtype=torch.long), torch.ones(n, 1, dtype=x.dtype)

        router = MinimalRouter()
        x = torch.randn(3, 8)
        indices, weights = router(x)
        assert indices.shape == (3, 1)
        assert weights.shape == (3, 1)

    def test_topk_softmax_is_registered_subclass(self):
        from snapmind.layers.moe.base import RouterABC
        from snapmind.layers.moe.router import TopKSoftmaxRouter

        assert issubclass(TopKSoftmaxRouter, RouterABC)
        assert "topk_softmax" in ROUTER.list()
        router = ROUTER.create("topk_softmax", d_model=8, n_experts=4, top_k=2)
        assert isinstance(router, TopKSoftmaxRouter)
