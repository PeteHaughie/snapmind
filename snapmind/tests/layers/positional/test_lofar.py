import math

import pytest
import torch

from snapmind.core.config import LoFARConfig, ModelConfig
from snapmind.layers.positional.lofar import (
    LoFARPositionalEncoding,
    lofar_attention_logits,
    lofar_frequencies,
    lofar_length_scale,
)
from snapmind.models.llama import LlamaModel


def make_qk(seed=0, B=1, H=2, Q=8, K=8, d=8, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, Q, d, generator=g, dtype=dtype)
    k = torch.randn(B, H, K, d, generator=g, dtype=dtype)
    return q, k


def band_reference(
    q, k, qpos, kpos, theta, dtype=torch.float64, band_indices=None, fixed_distance=None
):
    """Reference band-wise loit dot product (independent implementation)."""
    B, H, Q, d = q.shape
    K = k.shape[2]
    half = d // 2
    freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=dtype) / float(d)))
    if band_indices is None:
        band_indices = list(range(half))
    out = torch.zeros(B, H, Q, K, dtype=dtype)
    delta = qpos.unsqueeze(1) - kpos.unsqueeze(0)
    for j in band_indices:
        if fixed_distance is not None:
            angle = torch.full_like(delta, float(fixed_distance)) * freqs[j]
        else:
            angle = delta.to(dtype) * freqs[j]
        q1, q2 = q[..., j], q[..., j + half]
        k1, k2 = k[..., j], k[..., j + half]
        a = torch.einsum("bhq,bhk->bhqk", q1, k1) + torch.einsum("bhq,bhk->bhqk", q2, k2)
        b = torch.einsum("bhq,bhk->bhqk", q2, k1) - torch.einsum("bhq,bhk->bhqk", q1, k2)
        out = out + a * torch.cos(angle) - b * torch.sin(angle)
    return out


class TestLoFARContract:
    def test_pe_registered(self):
        from snapmind.core.registry import PE
        from snapmind.layers.positional import lofar  # noqa: F401

        assert "lofar" in PE
        pe = PE.create("lofar", dim=8, max_seq_len=64, theta=10000.0, config=LoFARConfig(first_low_band=2))
        assert isinstance(pe, LoFARPositionalEncoding)
        assert pe.injection_point == "attention"
        assert pe.uses_custom_attention_scores is True
        assert pe.forward(torch.ones(2, 3)) is not None
        q = torch.randn(1, 1, 3, 8)
        assert torch.equal(pe.apply_to_qk(q, q)[0], q)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dim": 0},
            {"dim": 3},
            {"dim": 8, "config": LoFARConfig(first_low_band=4)},
            {"dim": 8, "config": LoFARConfig(first_low_band=-1)},
            {"dim": 8, "config": LoFARConfig(window_near=0)},
            {"dim": 8, "config": LoFARConfig(strength_c=-1.0)},
            {"dim": 8, "config": LoFARConfig(num_sinks=0)},
            {"dim": 8, "config": LoFARConfig(training_length=1)},
        ],
    )
    def test_pe_config_validation(self, kwargs):
        with pytest.raises(ValueError):
            LoFARPositionalEncoding(**kwargs)

    def test_default_training_length_matches_llama3_8b(self):
        assert LoFARConfig().training_length == 8192

    def test_logits_validation(self):
        cfg = LoFARConfig(window_near=2, first_low_band=1, num_sinks=1, training_length=4)
        q, k = make_qk(Q=4, K=4)
        pos = torch.arange(4)
        with pytest.raises(ValueError):
            lofar_attention_logits(q[0], k, pos, pos, cfg)
        with pytest.raises(ValueError):
            lofar_attention_logits(q, k, pos[:3], pos, cfg)
        with pytest.raises(ValueError):
            lofar_attention_logits(q, k, pos, pos[:3], cfg)
        bad = LoFARConfig(window_near=2, first_low_band=4, num_sinks=1, training_length=4)
        with pytest.raises(ValueError):
            lofar_attention_logits(q, k, pos, pos, bad)


class TestLoFARMath:
    def test_frequencies(self):
        freqs = lofar_frequencies(8, 10000.0, torch.device("cpu"), torch.float64)
        expected = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float64) / 8.0))
        assert torch.allclose(freqs, expected, atol=1e-12)
        with pytest.raises(ValueError):
            lofar_frequencies(3, 10000.0, torch.device("cpu"), torch.float64)

    def test_length_scale_formula(self):
        pos = torch.tensor([0, 1, 4, 16, 64], dtype=torch.float64)
        lam = lofar_length_scale(pos, strength_c=2.0, training_length=4)
        assert lam[0].item() == pytest.approx(1.0)
        assert lam[1].item() == pytest.approx(1.0)
        assert lam[2].item() == pytest.approx(1.0)  # ln4/ln4 = 1
        # ln16/ln4 = 2 -> 1 + 2*(2-1) = 3
        assert lam[3].item() == pytest.approx(3.0)
        # ln64/ln4 = 3 -> 1 + 2*(3-1) = 5
        assert lam[4].item() == pytest.approx(5.0)
        assert torch.allclose(lofar_length_scale(pos, strength_c=0.0, training_length=4), torch.ones_like(pos))
        with pytest.raises(ValueError):
            lofar_length_scale(pos, strength_c=-1.0, training_length=4)
        with pytest.raises(ValueError):
            lofar_length_scale(pos, strength_c=1.0, training_length=1)

    def test_near_field_equals_full_rope(self):
        q, k = make_qk(seed=1, Q=8, K=8, d=8)
        pos = torch.arange(8)
        cfg = LoFARConfig(
            window_near=100,
            first_low_band=2,
            strength_c=2.0,
            offset_delta=3.0,
            num_sinks=2,
            training_length=4,
        )
        logits = lofar_attention_logits(q, k, pos, pos, cfg, theta=10000.0)
        ref = band_reference(q, k, pos, pos, 10000.0)
        assert torch.allclose(logits, ref, atol=1e-10)

    def test_far_non_sink_uses_low_bands_at_fixed_distance(self):
        q, k = make_qk(seed=2, Q=10, K=10, d=8)
        pos = torch.arange(10)
        cfg = LoFARConfig(
            window_near=2,
            first_low_band=1,
            strength_c=0.0,  # lambda = 1 so no scaling
            offset_delta=10.0,
            num_sinks=1,
            training_length=4,
        )
        logits = lofar_attention_logits(q, k, pos, pos, cfg, theta=10000.0)
        # query m=8, key n=5: delta=3 > 2, non-sink (n=5 >= 1)
        ref_far = band_reference(
            q[:, :, 8:9], k[:, :, 5:6], pos[8:9], pos[5:6], 10000.0,
            band_indices=[1, 2, 3], fixed_distance=2.0,
        )
        assert torch.allclose(logits[:, :, 8:9, 5:6], ref_far, atol=1e-10)
        # High-frequency-only perturbation must not change far non-sink logit.
        q2 = q.clone()
        k2 = k.clone()
        q2[..., 0] += 5.0
        q2[..., 4] += 5.0
        k2[..., 0] -= 3.0
        k2[..., 4] += 2.0
        logits2 = lofar_attention_logits(q2, k2, pos, pos, cfg, theta=10000.0)
        assert torch.allclose(logits2[:, :, 8:9, 5:6], logits[:, :, 8:9, 5:6], atol=1e-10)

    def test_far_sink_keeps_high_bands_true_and_low_fixed(self):
        q, k = make_qk(seed=3, Q=10, K=10, d=8)
        pos = torch.arange(10)
        cfg = LoFARConfig(
            window_near=2,
            first_low_band=1,
            strength_c=0.0,
            offset_delta=0.0,
            num_sinks=2,
            training_length=4,
        )
        logits = lofar_attention_logits(q, k, pos, pos, cfg, theta=10000.0)
        # query m=8, sink key n=0: high band [0] true distance + low bands fixed 2
        ref_sink = band_reference(
            q[:, :, 8:9], k[:, :, 0:1], pos[8:9], pos[0:1], 10000.0, band_indices=[0]
        ) + band_reference(
            q[:, :, 8:9], k[:, :, 0:1], pos[8:9], pos[0:1], 10000.0,
            band_indices=[1, 2, 3], fixed_distance=2.0,
        )
        assert torch.allclose(logits[:, :, 8:9, 0:1], ref_sink, atol=1e-10)
        # Changing high frequency bands affects sink logit.
        q2 = q.clone()
        q2[..., 0] += 1.0
        logits2 = lofar_attention_logits(q2, k, pos, pos, cfg, theta=10000.0)
        assert not torch.allclose(logits2[:, :, 8:9, 0:1], logits[:, :, 8:9, 0:1])

    def test_sink_pivot_scaling_and_offset(self):
        q, k = make_qk(seed=4, Q=10, K=10, d=8)
        pos = torch.arange(10)
        cfg = LoFARConfig(
            window_near=2,
            first_low_band=1,
            strength_c=2.0,
            offset_delta=1.5,
            num_sinks=2,
            training_length=4,
        )
        logits = lofar_attention_logits(q, k, pos, pos, cfg, theta=10000.0)
        m = 8  # ln8/ln4 = 1.5 -> lambda = 1 + 2*0.5 = 2
        lam = 2.0
        # b(m) = max over causal sinks n=0,1 of sink score
        sink_near_b = (pos[m] - pos[:2] <= 2)
        high_true = band_reference(q[:, :, m:m+1], k[:, :, :2], pos[m:m+1], pos[:2], 10000.0, band_indices=[0])
        low_fixed = band_reference(
            q[:, :, m:m+1], k[:, :, :2], pos[m:m+1], pos[:2], 10000.0,
            band_indices=[1, 2, 3], fixed_distance=2.0,
        )
        sink_scores = torch.where(sink_near_b.view(1, 1, 1, 2), high_true + low_fixed, high_true + low_fixed)
        b_ref = sink_scores.max(dim=-1, keepdim=True).values
        pivot = b_ref - cfg.offset_delta * math.sqrt(8.0)
        # non-sink far key n=5
        low_far = band_reference(
            q[:, :, m:m+1], k[:, :, 5:6], pos[m:m+1], pos[5:6], 10000.0,
            band_indices=[1, 2, 3], fixed_distance=2.0,
        )
        expected = pivot + lam * (low_far - pivot)
        assert torch.allclose(logits[:, :, m:m+1, 5:6], expected, atol=1e-10)

    def test_near_and_sinks_are_not_scaled(self):
        q, k = make_qk(seed=5, Q=10, K=10, d=8)
        pos = torch.arange(10)
        base = LoFARConfig(
            window_near=2, first_low_band=1, strength_c=0.0, offset_delta=0.0, num_sinks=2, training_length=4
        )
        scaled = LoFARConfig(
            window_near=2, first_low_band=1, strength_c=5.0, offset_delta=4.0, num_sinks=2, training_length=4
        )
        l0 = lofar_attention_logits(q, k, pos, pos, base, theta=10000.0)
        l1 = lofar_attention_logits(q, k, pos, pos, scaled, theta=10000.0)
        # Near field pair m=3,n=2 delta=1 <= 2 unchanged
        assert torch.allclose(l0[:, :, 3:4, 2:3], l1[:, :, 3:4, 2:3], atol=1e-10)
        # Far sink n=0 for m=8 unchanged
        assert torch.allclose(l0[:, :, 8:9, 0:1], l1[:, :, 8:9, 0:1], atol=1e-10)
        # Far non-sink m=8,n=5 differs when lambda/offset change
        assert not torch.allclose(l0[:, :, 8:9, 5:6], l1[:, :, 8:9, 5:6])
        # Query within training length (m=2) lambda=1, offset has no effect
        assert torch.allclose(l0[:, :, 2:3, :], l1[:, :, 2:3, :], atol=1e-10)

    def test_batched_positions_match_independent_batches(self):
        q, k = make_qk(seed=7, B=2, H=2, Q=5, K=5, d=8)
        positions = torch.stack([torch.arange(5), torch.tensor([0, 1, 2, 3, 8])])
        cfg = LoFARConfig(
            window_near=2,
            first_low_band=1,
            strength_c=2.0,
            offset_delta=1.0,
            num_sinks=2,
            training_length=4,
        )
        logits = lofar_attention_logits(q, k, positions, positions, cfg, theta=10000.0)
        assert logits.shape == (2, 2, 5, 5)
        for b in range(2):
            single = lofar_attention_logits(q[b : b + 1], k[b : b + 1], positions[b], positions[b], cfg)
            assert torch.allclose(logits[b : b + 1], single, atol=1e-10)
        broadcast = lofar_attention_logits(q, k, positions[0:1], positions[0:1], cfg)
        for b in range(2):
            single = lofar_attention_logits(q[b : b + 1], k[b : b + 1], positions[0], positions[0], cfg)
            assert torch.allclose(broadcast[b : b + 1], single, atol=1e-10)
        with pytest.raises(ValueError):
            lofar_attention_logits(q, k, positions[:1].expand(3, 5), positions, cfg)

    def test_masked_sink_excluded_from_pivot_maximum(self):
        q = torch.ones(1, 1, 5, 4, dtype=torch.float64)
        k = torch.zeros(1, 1, 5, 4, dtype=torch.float64)
        k[:, :, 1, :] = 1.0  # sink key 1 has a higher score than sink key 0
        positions = torch.arange(5)
        cfg = LoFARConfig(
            window_near=1,
            first_low_band=0,
            strength_c=2.0,
            offset_delta=0.0,
            num_sinks=2,
            training_length=2,
        )
        mask = torch.zeros(5, 5, dtype=torch.float64)
        mask[:, 1] = float("-inf")
        logits = lofar_attention_logits(q, k, positions, positions, cfg, mask=mask)
        perturbed_k = k.clone()
        perturbed_k[:, :, 1, :] *= 2.0
        logits_perturbed = lofar_attention_logits(
            q, perturbed_k, positions, positions, cfg, mask=mask
        )
        # Query 4, far non-sink key 2 uses the sink pivot, which must ignore
        # the masked sink key 1.
        assert torch.allclose(logits[:, :, 4, 2], logits_perturbed[:, :, 4, 2], atol=1e-12)
        scale = 4**-0.5
        weights = torch.softmax(logits * scale + mask, dim=-1)
        weights_perturbed = torch.softmax(logits_perturbed * scale + mask, dim=-1)
        assert torch.allclose(weights, weights_perturbed, atol=1e-12)
        # Without the mask, the same perturbation changes the pivot and far score.
        unmasked = lofar_attention_logits(q, k, positions, positions, cfg)
        unmasked_perturbed = lofar_attention_logits(q, perturbed_k, positions, positions, cfg)
        assert not torch.allclose(unmasked[:, :, 4, 2], unmasked_perturbed[:, :, 4, 2])

    def test_three_dimensional_head_mask_preserves_batch_dimension(self):
        q, k = make_qk(seed=9, B=1, H=2, Q=5, K=5, d=8)
        positions = torch.arange(5)
        cfg = LoFARConfig(
            window_near=1,
            first_low_band=0,
            strength_c=2.0,
            offset_delta=0.0,
            num_sinks=2,
            training_length=2,
        )
        mask = torch.zeros(2, 5, 5, dtype=torch.float64)
        mask[0, :, 1] = float("-inf")
        logits = lofar_attention_logits(q, k, positions, positions, cfg, mask=mask)
        assert logits.shape == (1, 2, 5, 5)
        for h in range(2):
            single = lofar_attention_logits(
                q[:, h : h + 1], k[:, h : h + 1], positions, positions, cfg, mask=mask[h]
            )
            assert torch.allclose(logits[:, h : h + 1], single, atol=1e-12)

        q2, k2 = make_qk(seed=10, B=2, H=2, Q=5, K=5, d=8)
        logits2 = lofar_attention_logits(q2, k2, positions, positions, cfg, mask=mask)
        assert logits2.shape == (2, 2, 5, 5)

    def test_one_dimensional_key_mask_broadcasts_like_gqa_mask_addition(self):
        q, k = make_qk(seed=11, B=2, H=2, Q=5, K=5, d=8)
        positions = torch.arange(5)
        cfg = LoFARConfig(
            window_near=1,
            first_low_band=0,
            strength_c=2.0,
            offset_delta=0.0,
            num_sinks=2,
            training_length=2,
        )
        key_mask = torch.zeros(5, dtype=torch.float64)
        key_mask[1] = float("-inf")
        logits = lofar_attention_logits(q, k, positions, positions, cfg, mask=key_mask)
        assert logits.shape == (2, 2, 5, 5)
        full_mask = key_mask.unsqueeze(0).expand(5, 5)
        reference = lofar_attention_logits(q, k, positions, positions, cfg, mask=full_mask)
        assert torch.allclose(logits, reference, atol=1e-12)

        from snapmind.layers.attention.gqa import GroupedQueryAttention

        pe = LoFARPositionalEncoding(dim=8, max_seq_len=32, theta=10000.0, config=cfg)
        attn = GroupedQueryAttention(d_model=16, n_heads=2, n_kv_heads=1, pe=pe)
        x = torch.randn(2, 5, 16)
        with torch.no_grad():
            out, weights = attn(x, mask=key_mask.float())
        assert out.shape == (2, 5, 16)
        assert torch.isfinite(out).all()
        assert torch.all(weights[..., 1] == 0)

    def test_logits_avoid_host_item_sync(self, monkeypatch):
        q, k = make_qk(seed=8, B=1, H=2, Q=6, K=6, d=8)
        pos = torch.arange(6)
        cfg = LoFARConfig(
            window_near=2,
            first_low_band=1,
            strength_c=1.0,
            offset_delta=2.0,
            num_sinks=1,
            training_length=4,
        )

        def forbidden_item(self):
            raise AssertionError("unexpected tensor.item() host synchronization")

        monkeypatch.setattr(torch.Tensor, "item", forbidden_item)
        logits = lofar_attention_logits(q, k, pos, pos, cfg, theta=10000.0)
        assert torch.isfinite(logits).all()

    def test_dtype_preserved(self):
        cfg = LoFARConfig(window_near=2, first_low_band=1, num_sinks=1, training_length=4)
        pos = torch.arange(6)
        q32, k32 = make_qk(seed=6, Q=6, K=6, d=8, dtype=torch.float32)
        out32 = lofar_attention_logits(q32, k32, pos, pos, cfg, theta=10000.0)
        assert out32.dtype == torch.float32
        q64, k64 = make_qk(seed=6, Q=6, K=6, d=8, dtype=torch.float64)
        out64 = lofar_attention_logits(q64, k64, pos, pos, cfg, theta=10000.0)
        assert out64.dtype == torch.float64

    def test_float16_logits_stay_float32_and_avoid_overflow(self):
        q = torch.full((1, 1, 1, 128), 22.0, dtype=torch.float16)
        k = torch.zeros(1, 1, 2, 128, dtype=torch.float16)
        k[:, :, 1, :] = 22.0  # non-sink key; sink key 0 is zero
        qpos = torch.tensor([4])
        kpos = torch.tensor([0, 1])
        cfg = LoFARConfig(
            window_near=1,
            first_low_band=0,
            strength_c=1.0,
            offset_delta=0.0,
            num_sinks=1,
            training_length=2,
        )
        logits = lofar_attention_logits(q, k, qpos, kpos, cfg, theta=1.0)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
        # Far non-sink raw logit exceeds float16 max (~65504) but stays finite.
        assert float(logits[0, 0, 0, 1].item()) > 65504.0


class TestLoFARModelIntegration:
    def _config(self, pe_type, lofar_config=None):
        kwargs = dict(
            model_type="llama",
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            d_ff=128,
            vocab_size=64,
            max_seq_len=32,
            norm_eps=1e-5,
            attention_type="gqa",
            pe_type=pe_type,
            norm_type="rmsnorm",
            activation_type="silu",
            kv_cache_type="naive",
            rope_theta=10000.0,
        )
        if lofar_config is not None:
            kwargs["lofar_config"] = lofar_config
        return ModelConfig(**kwargs)

    def test_near_field_lofar_model_matches_rope_model(self):
        torch.manual_seed(0)
        cfg_rope = self._config("rope")
        cfg_lofar = self._config(
            "lofar",
            LoFARConfig(
                window_near=16, first_low_band=3, strength_c=2.0, offset_delta=1.0, num_sinks=2, training_length=8
            ),
        )
        rope_model = LlamaModel(cfg_rope).eval()
        lofar_model = LlamaModel(cfg_lofar).eval()
        rope_state = {
            key: value for key, value in rope_model.state_dict().items() if key in lofar_model.state_dict()
        }
        lofar_model.load_state_dict(rope_state, strict=True)
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        with torch.no_grad():
            out_rope = rope_model(tokens)
            out_lofar = lofar_model(tokens)
        assert out_lofar.shape == out_rope.shape
        assert torch.allclose(out_lofar, out_rope, atol=1e-4)

    def test_gqa_batched_position_ids_with_lofar(self):
        from snapmind.layers.attention.gqa import GroupedQueryAttention

        pe = LoFARPositionalEncoding(
            dim=8,
            max_seq_len=32,
            theta=10000.0,
            config=LoFARConfig(
                window_near=2,
                first_low_band=1,
                strength_c=1.0,
                offset_delta=0.5,
                num_sinks=1,
                training_length=4,
            ),
        )
        attn = GroupedQueryAttention(d_model=16, n_heads=2, n_kv_heads=1, pe=pe)
        torch.manual_seed(0)
        x = torch.randn(2, 5, 16)
        positions = torch.stack([torch.arange(5), torch.tensor([0, 1, 2, 3, 8])])
        with torch.no_grad():
            out_batched, _ = attn(x, position_ids=positions)
            for b in range(2):
                out_single, _ = attn(x[b : b + 1], position_ids=positions[b : b + 1])
                assert torch.allclose(out_batched[b : b + 1], out_single, atol=1e-5)

            shared = attn(x, position_ids=torch.arange(5))
            assert shared[0].shape == (2, 5, 16)

            kv_cache = {"k": None, "v": None}
            attn(x[:, :4], kv_cache=kv_cache, position_ids=positions[:, :4])
            decode_out, _ = attn(x[:, 4:5], kv_cache=kv_cache, position_ids=positions[:, 4:5])
            full_out, _ = attn(x, position_ids=positions)
            assert torch.allclose(decode_out, full_out[:, 4:5], atol=1e-5)

    def test_gqa_lofar_float16_produces_finite_output(self):
        from snapmind.layers.attention.gqa import GroupedQueryAttention

        pe = LoFARPositionalEncoding(
            dim=8,
            max_seq_len=32,
            theta=10000.0,
            config=LoFARConfig(
                window_near=2,
                first_low_band=1,
                strength_c=1.0,
                offset_delta=0.5,
                num_sinks=1,
                training_length=4,
            ),
        )
        attn = GroupedQueryAttention(d_model=16, n_heads=2, n_kv_heads=1, pe=pe).half().eval()
        x = torch.randn(1, 5, 16).half()
        with torch.no_grad():
            out, weights = attn(x)
        assert out.dtype == torch.float16
        assert torch.isfinite(out).all()
        assert torch.isfinite(weights).all()

    def test_gqa_passes_mask_to_lofar_scorer(self):
        from snapmind.layers.attention.gqa import GroupedQueryAttention

        class SpyLoFAR(LoFARPositionalEncoding):
            def __init__(self) -> None:
                super().__init__(
                    dim=8,
                    max_seq_len=32,
                    theta=10000.0,
                    config=LoFARConfig(
                        window_near=2,
                        first_low_band=1,
                        strength_c=1.0,
                        offset_delta=0.5,
                        num_sinks=1,
                        training_length=4,
                    ),
                )
                self.seen_mask: torch.Tensor | None = None

            def compute_attention_scores(self, q, k, query_positions, key_positions, mask=None):
                self.seen_mask = mask
                return super().compute_attention_scores(
                    q, k, query_positions, key_positions, mask=mask
                )

        pe = SpyLoFAR()
        attn = GroupedQueryAttention(d_model=16, n_heads=2, n_kv_heads=1, pe=pe)
        x = torch.randn(1, 4, 16)
        mask = torch.zeros(4, 4)
        attn(x, mask=mask)
        assert pe.seen_mask is mask

    def test_mistral_lofar_rejects_positive_window_size(self):
        from snapmind.models.mistral import MistralModel

        lofar_config = LoFARConfig(
            window_near=2,
            first_low_band=1,
            strength_c=1.0,
            offset_delta=0.5,
            num_sinks=1,
            training_length=4,
        )
        kwargs = dict(
            model_type="mistral",
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            n_layers=1,
            d_ff=64,
            vocab_size=64,
            max_seq_len=32,
            norm_eps=1e-5,
            attention_type="gqa",
            pe_type="lofar",
            norm_type="rmsnorm",
            activation_type="silu",
            kv_cache_type="sliding_window",
            rope_theta=10000.0,
            lofar_config=lofar_config,
        )
        with pytest.raises(ValueError, match="window_size=0"):
            MistralModel(ModelConfig(**kwargs, window_size=4))
        model = MistralModel(ModelConfig(**kwargs, window_size=0)).eval()
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.no_grad():
            logits = model(tokens)
        assert logits.shape == (1, 4, 64)

    def test_far_field_lofar_model_runs_and_cache_matches_full(self):
        torch.manual_seed(1)
        cfg = self._config(
            "lofar",
            LoFARConfig(
                window_near=2, first_low_band=3, strength_c=2.0, offset_delta=0.5, num_sinks=2, training_length=4
            ),
        )
        model = LlamaModel(cfg).eval()
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        kv = {i: {"k": None, "v": None} for i in range(cfg.n_layers)}
        with torch.no_grad():
            full_logits = model(tokens)
            prefill_logits = model(tokens[:, :9], kv_cache=kv)
            decode_logits = model(
                tokens[:, 9:10],
                kv_cache=kv,
                position_ids=torch.tensor([[9]], dtype=torch.long),
            )
        assert torch.isfinite(full_logits).all()
        assert torch.allclose(prefill_logits[:, -1, :], full_logits[:, 8, :], atol=1e-4)
        assert torch.allclose(decode_logits[:, -1, :], full_logits[:, 9, :], atol=1e-4)
