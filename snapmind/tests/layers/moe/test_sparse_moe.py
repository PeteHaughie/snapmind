import copy

import pytest
import torch

from snapmind.core.registry import FFN


def _reference_moe(moe, x):
    """Explicit per-token reference: all experts computed per selected route."""
    flat = x.reshape(-1, x.shape[-1])
    logits = moe.router.gate(flat).float()
    scores = torch.softmax(logits, dim=-1)
    top_w, top_i = torch.topk(scores, moe.top_k, dim=-1)
    if moe.router.norm_topk_prob:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    top_w = top_w * moe.router.routed_scaling_factor
    out = torch.zeros_like(flat)
    for t in range(flat.shape[0]):
        for j in range(moe.top_k):
            expert_id = int(top_i[t, j])
            y = moe.experts(flat[t : t + 1], expert_id)[0] * top_w[t, j].to(flat.dtype)
            out[t] = out[t] + y
    if moe.shared is not None:
        for e in range(moe.shared_experts):
            out = out + moe.shared(flat, e)
    return out.reshape(x.shape)


class TestSparseMoE:
    def test_registered_as_ffn(self):
        from snapmind.layers.ffn import create_ffn
        from snapmind.layers.ffn_base import FFNBase
        from snapmind.layers.moe.sparse_moe import SparseMoE

        assert "moe" in FFN.list()
        assert issubclass(SparseMoE, FFNBase)
        moe = create_ffn("moe", d_model=16, d_ff=32, n_experts=4, top_k=2)
        assert isinstance(moe, SparseMoE)

    def test_output_shape_and_finiteness(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(0)
        moe = SparseMoE(d_model=16, d_ff=32, n_experts=4, top_k=2)
        x = torch.randn(2, 5, 16)
        out = moe(x)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

    def test_matches_reference_top_k_one(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(1)
        moe = SparseMoE(d_model=8, d_ff=16, n_experts=5, top_k=1, norm_topk_prob=True)
        x = torch.randn(2, 4, 8)
        assert torch.allclose(moe(x), _reference_moe(moe, x), atol=1e-5)

    def test_matches_reference_partial_top_k(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(2)
        moe = SparseMoE(d_model=8, d_ff=16, n_experts=6, top_k=3, norm_topk_prob=False)
        x = torch.randn(3, 4, 8)
        assert torch.allclose(moe(x), _reference_moe(moe, x), atol=1e-5)

    def test_top_k_equals_n_experts_matches_dense_weighted_sum(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(3)
        n_experts = 4
        moe = SparseMoE(
            d_model=8, d_ff=16, n_experts=n_experts, top_k=n_experts, norm_topk_prob=True
        )
        x = torch.randn(2, 3, 8)
        flat = x.reshape(-1, 8)
        scores = torch.softmax(moe.router.gate(flat).float(), dim=-1)
        dense = torch.zeros_like(flat)
        for e in range(n_experts):
            dense = dense + moe.experts(flat, e) * scores[:, e : e + 1].to(flat.dtype)
        expected = dense.reshape(x.shape)
        assert torch.allclose(moe(x), expected, atol=1e-5)

    def test_expert_permutation_equivariance(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(4)
        moe = SparseMoE(d_model=8, d_ff=16, n_experts=4, top_k=2, norm_topk_prob=True)
        perm = torch.tensor([2, 0, 3, 1])
        permuted = copy.deepcopy(moe)
        with torch.no_grad():
            permuted.router.gate.weight.copy_(moe.router.gate.weight[perm])
            for name in ("gate_proj", "up_proj", "down_proj"):
                getattr(permuted.experts, name).copy_(getattr(moe.experts, name)[perm])
        x = torch.randn(2, 5, 8)
        assert torch.allclose(moe(x), permuted(x), atol=1e-5)

    def test_empty_experts_are_skipped(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(5)
        moe = SparseMoE(d_model=8, d_ff=16, n_experts=32, top_k=1)
        x = torch.randn(2, 8)
        out = moe(x)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()
        # At most one token per route and 2 routes => many experts receive nothing.
        assert torch.allclose(out, _reference_moe(moe, x), atol=1e-5)

    def test_shared_experts_add_always_on_output(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(6)
        moe = SparseMoE(d_model=8, d_ff=16, n_experts=4, top_k=2, shared_experts=2)
        assert moe.shared is not None
        assert moe.shared.n_experts == 2
        x = torch.randn(2, 4, 8)
        assert torch.allclose(moe(x), _reference_moe(moe, x), atol=1e-5)

    def test_record_routing_counts(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(7)
        moe = SparseMoE(d_model=8, d_ff=16, n_experts=6, top_k=2, record_routing=True)
        x = torch.randn(2, 5, 8)
        moe(x)
        assert moe.last_routing is not None
        counts = moe.last_routing["expert_counts"]
        assert counts.shape == (6,)
        assert int(counts.sum()) == 10 * 2
        assert moe.last_routing["tokens"] == 10

    def test_record_routing_off_by_default(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        moe = SparseMoE(d_model=8, d_ff=16, n_experts=4, top_k=2)
        moe(torch.randn(3, 8))
        assert moe.last_routing is None

    def test_bf16_forward_matches_dtype(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(8)
        moe = SparseMoE(d_model=16, d_ff=32, n_experts=4, top_k=2).to(torch.bfloat16)
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        out = moe(x)
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out.float()).all()

    def test_empty_token_input(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        moe = SparseMoE(d_model=8, d_ff=16, n_experts=4, top_k=2, record_routing=True)
        x = torch.randn(1, 0, 8)
        out = moe(x)
        assert out.shape == x.shape
        assert int(moe.last_routing["expert_counts"].sum()) == 0

    def test_gradients_flow(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        torch.manual_seed(9)
        moe = SparseMoE(d_model=8, d_ff=16, n_experts=4, top_k=2)
        x = torch.randn(2, 4, 8, requires_grad=True)
        loss = moe(x).sum()
        loss.backward()
        assert x.grad is not None
        assert moe.router.gate.weight.grad is not None
        assert moe.experts.down_proj.grad is not None

    def test_invalid_config_raises(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        with pytest.raises(ValueError):
            SparseMoE(d_model=8, d_ff=16, n_experts=0, top_k=1)
        with pytest.raises(ValueError):
            SparseMoE(d_model=8, d_ff=16, n_experts=4, top_k=5)
        with pytest.raises(ValueError):
            SparseMoE(d_model=8, d_ff=16, n_experts=4, top_k=2, shared_experts=-1)
