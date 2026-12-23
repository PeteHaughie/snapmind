import pytest
import torch

from snapmind.core.config import EmbedKVConfig
from snapmind.kv_cache.embed import (
    EmbedKVCodec,
    EmbedKVSegment,
    EmbedKVStream,
    _band_for_frequency,
    _derotate_keys,
    _Layout,
    _rerotate_keys,
    dct_matrix,
)


def make_cache(seed, L=2, H=2, S=20, d=4, batch=True):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for layer in range(L):
        k = torch.randn(1, H, S, d, generator=g) * 0.5
        v = torch.randn(1, H, S, d, generator=g) * 0.5
        if not batch:
            k = k[0]
            v = v[0]
        out[layer] = {"k": k, "v": v}
    return out


def tiny_config(**overrides):
    kwargs = dict(
        sink_tokens=2,
        token_page_size=4,
        recency_band_sizes=(2, 3),
        recency_band_weights=(4.0, 2.0),
        base_step=2.0**-10,
        max_planes=20,
    )
    kwargs.update(overrides)
    return EmbedKVConfig(**kwargs)


def fitted_codec(config=None, caches=None):
    cfg = config or tiny_config()
    codec = EmbedKVCodec(cfg)
    calibration = caches if caches is not None else [make_cache(i) for i in range(3)]
    codec.fit(calibration)
    return codec, calibration


@pytest.fixture
def codec_stream():
    codec, _ = fitted_codec()
    cache = make_cache(99)
    stream = codec.encode(cache)
    return codec, cache, stream


class TestEmbedKVContract:
    def test_kv_codec_abc_cannot_instantiate(self):
        from snapmind.kv_cache.base import KVCodecABC

        with pytest.raises(TypeError):
            KVCodecABC()

    def test_registered_and_dispatchable(self):
        from snapmind.core.registry import KV_CODEC
        from snapmind.kv_cache import embed  # noqa: F401
        from snapmind.kv_cache.base import KVCodecABC

        assert "embed_kv" in KV_CODEC
        instance = KV_CODEC.create("embed_kv", config=tiny_config())
        assert isinstance(instance, EmbedKVCodec)
        assert isinstance(instance, KVCodecABC)

    def test_encode_before_fit_raises(self):
        codec = EmbedKVCodec(tiny_config())
        with pytest.raises(RuntimeError, match="fit"):
            codec.encode(make_cache(1))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"sink_tokens": -1},
            {"token_page_size": 0},
            {"base_step": 0.0},
            {"max_planes": 0},
            {"sensitivity_gamma": 0.0},
            {"recency_band_weights": (1.0,)},
            {"recency_band_weights": (-1.0, 2.0)},
            {"sensitivity_weights": {"k": 0.0}},
        ],
    )
    def test_config_validation(self, overrides):
        with pytest.raises(ValueError):
            EmbedKVCodec(EmbedKVConfig(**overrides))

    def test_fit_rejects_empty_calibration(self):
        codec = EmbedKVCodec(tiny_config())
        with pytest.raises(ValueError):
            codec.fit([])

    def test_fit_rejects_mismatched_layer_indices(self):
        codec = EmbedKVCodec(tiny_config())
        a = make_cache(1, L=2)
        b = {10: make_cache(2, L=1)[0]}
        with pytest.raises(ValueError):
            codec.fit([a, b])


class TestEmbedKVTransformMath:
    @pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
    def test_dct_matrix_is_orthonormal(self, n):
        D = dct_matrix(n)
        assert D.shape == (n, n)
        assert torch.allclose(D @ D.T, torch.eye(n, dtype=D.dtype), atol=1e-10)
        assert torch.allclose(D.T @ D, torch.eye(n, dtype=D.dtype), atol=1e-10)

    def test_dct_band_mapping(self):
        # Full page P=512: dyadic bands {0},{1},{2,3},{4..7},...
        assert _band_for_frequency(0, 512, 512) == 0
        assert _band_for_frequency(1, 512, 512) == 1
        assert _band_for_frequency(2, 512, 512) == 2
        assert _band_for_frequency(3, 512, 512) == 2
        assert _band_for_frequency(4, 512, 512) == 3
        assert _band_for_frequency(511, 512, 512) == 9
        # Partial page r maps frequency k via floor(k*P/r)
        assert _band_for_frequency(0, 2, 4) == 0
        assert _band_for_frequency(1, 2, 4) == 2

    def test_rope_derotate_rerotate_roundtrip(self):
        g = torch.Generator().manual_seed(3)
        H, S, d = 2, 6, 8
        keys = torch.randn(H, S, d, generator=g)
        angles = torch.randn(S, d // 2, generator=g)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
        derot = _derotate_keys(keys, cos, sin)
        assert not torch.allclose(derot, keys)
        back = _rerotate_keys(derot, cos, sin)
        assert torch.allclose(back, keys, atol=1e-6)

    def test_rope_derotate_rerotate_roundtrip_with_rounded_tables(self):
        g = torch.Generator().manual_seed(4)
        H, S, d = 2, 6, 8
        keys = torch.randn(H, S, d, generator=g)
        angles = torch.randn(S, d // 2, generator=g)
        # Simulate a BF16-rounded table that violates cos^2 + sin^2 = 1.
        cos_half = angles.cos().to(torch.bfloat16).to(torch.float32) * 1.07
        sin_half = angles.sin().to(torch.bfloat16).to(torch.float32) * 0.93
        cos = torch.cat([cos_half, cos_half], dim=-1)
        sin = torch.cat([sin_half, sin_half], dim=-1)
        assert not torch.allclose(cos * cos + sin * sin, torch.ones_like(cos), atol=1e-3)

        rotated = _rerotate_keys(keys, cos, sin)
        assert torch.allclose(_derotate_keys(rotated, cos, sin), keys, atol=1e-5)
        derotated = _derotate_keys(keys, cos, sin)
        assert torch.allclose(_rerotate_keys(derotated, cos, sin), keys, atol=1e-5)

    def test_klt_basis_orthonormal_and_variance_ordered(self):
        codec, caches = fitted_codec()
        basis = codec._bases["k"]
        p = basis.shape[0]
        assert basis.shape == (p, p)
        assert torch.allclose(basis.T @ basis, torch.eye(p, dtype=basis.dtype), atol=1e-10)

        # Verify transformed calibration variance is non-increasing.
        x_parts = []
        for cache in caches:
            parts = []
            for layer in sorted(cache):
                k = cache[layer]["k"][0]
                parts.append(k.permute(1, 0, 2).reshape(k.shape[1], -1))
            x_parts.append(torch.cat(parts, dim=-1))
        x = torch.cat(x_parts, dim=0).to(torch.float64)
        mean = x.mean(dim=0)
        centered = x - mean
        cov = centered.T @ centered / centered.shape[0]
        variances = torch.diag(basis.T @ cov @ basis)
        assert torch.all(variances[:-1] >= variances[1:] - 1e-8)


class TestEmbedKVEncodeDecode:
    def test_shapes_dtypes_and_layers_preserved(self, codec_stream):
        codec, cache, stream = codec_stream
        assert isinstance(stream, EmbedKVStream)
        decoded = codec.decode(stream)
        assert sorted(decoded) == sorted(cache)
        for layer in cache:
            for c in ("k", "v"):
                assert decoded[layer][c].shape == cache[layer][c].shape
                assert decoded[layer][c].dtype == cache[layer][c].dtype

    def test_unbatched_3d_tensors_supported(self):
        cfg = tiny_config()
        codec = EmbedKVCodec(cfg)
        cal = [make_cache(i, batch=False) for i in range(3)]
        codec.fit(cal)
        cache = make_cache(55, batch=False)
        decoded = codec.decode(codec.encode(cache))
        for layer in cache:
            assert decoded[layer]["k"].shape == cache[layer]["k"].shape

    def test_full_decode_approximates_cache(self, codec_stream):
        codec, cache, stream = codec_stream
        decoded = codec.decode(stream)
        total_sse = 0.0
        total_elems = 0
        for layer in cache:
            for c in ("k", "v"):
                diff = cache[layer][c] - decoded[layer][c]
                total_sse += float((diff * diff).sum().item())
                total_elems += diff.numel()
        mse = total_sse / total_elems
        assert mse < 1e-4
        assert float((cache[0]["k"] - decoded[0]["k"]).abs().max().item()) < 0.01

    def test_sink_tokens_are_lossless(self, codec_stream):
        codec, cache, stream = codec_stream
        for n_seg in (0, 5, len(stream.segments)):
            decoded = codec.decode(stream, n_segments=n_seg)
            for layer in cache:
                for c in ("k", "v"):
                    sink = codec.config.sink_tokens
                    assert torch.equal(decoded[layer][c][:, :, :sink, :], cache[layer][c][:, :, :sink, :])

    def test_all_sink_context_is_exact(self):
        cfg = tiny_config(sink_tokens=4, token_page_size=4, recency_band_sizes=(2,), recency_band_weights=(1.0,))
        codec, _ = fitted_codec(cfg, caches=[make_cache(i, S=3) for i in range(2)])
        cache = make_cache(7, S=3)
        stream = codec.encode(cache)
        assert stream.units == []
        assert stream.segments == []
        decoded = codec.decode(stream)
        for layer in cache:
            for c in ("k", "v"):
                assert torch.equal(decoded[layer][c], cache[layer][c])
        assert stream.total_rate_bpe() == pytest.approx(16.0)

    def test_stream_prefix_is_embedded_and_improves(self, codec_stream):
        codec, cache, stream = codec_stream
        slopes = [seg.slope for seg in stream.segments]
        assert all(slopes[i] >= slopes[i + 1] - 1e-12 for i in range(len(slopes) - 1))

        bits = [stream.prefix_bits(k) for k in range(len(stream.segments) + 1)]
        assert all(bits[i + 1] >= bits[i] - 1e-9 for i in range(len(bits) - 1))

        dists = [stream.total_distortion(k) for k in range(len(stream.segments) + 1)]
        assert all(dists[i + 1] <= dists[i] + 1e-9 for i in range(len(dists) - 1))
        assert dists[-1] < dists[0]

        sses = []
        for k in (0, len(stream.segments) // 3, 2 * len(stream.segments) // 3, len(stream.segments)):
            decoded = codec.decode(stream, n_segments=k)
            sse = sum(
                float(((cache[layer][c] - decoded[layer][c]) ** 2).sum().item())
                for layer in cache
                for c in ("k", "v")
            )
            sses.append(sse)
        assert sses[-1] < sses[0]
        assert all(sses[i + 1] <= sses[i] + 1e-6 for i in range(len(sses) - 1))

    def test_units_stay_in_plane_order_within_segment_list(self, codec_stream):
        _, _, stream = codec_stream
        last = [-1] * len(stream.units)
        for seg in stream.segments:
            expected_start = 0 if last[seg.unit_idx] == -1 else last[seg.unit_idx]
            assert seg.start_plane == expected_start
            assert seg.end_plane > seg.start_plane
            last[seg.unit_idx] = seg.end_plane

    def test_rate_budget_selects_longest_fitting_prefix(self, codec_stream):
        codec, cache, stream = codec_stream
        for k in (0, 1, 10, len(stream.segments) // 2, len(stream.segments)):
            budget_rate = stream.prefix_rate_bpe(k)
            by_rate = codec.decode(stream, rate_bpe=budget_rate)
            by_segments = codec.decode(stream, n_segments=k)
            for layer in cache:
                for c in ("k", "v"):
                    assert torch.allclose(by_rate[layer][c], by_segments[layer][c])

        zero = codec.decode(stream, rate_bpe=0.0)
        base = codec.decode(stream, n_segments=0)
        for layer in cache:
            for c in ("k", "v"):
                assert torch.equal(zero[layer][c], base[layer][c])

    def test_exact_prefix_rate_selects_that_prefix_with_many_segments(self):
        n = 10000
        segments = [
            EmbedKVSegment(
                unit_idx=0,
                start_plane=i,
                end_plane=i + 1,
                rate_bits=0.1,
                distortion_reduction=1.0,
                slope=1.0,
            )
            for i in range(n)
        ]
        stream = EmbedKVStream(
            config=tiny_config(),
            layer_keys=[0],
            H=1,
            d=1,
            S=1,
            L=1,
            G=1,
            work_dtype=torch.float64,
            device=torch.device("cpu"),
            means={},
            bases={},
            tensor_weights={},
            layout=_Layout(0, 0, 0, 0, 0, [], {}, {}),
            units=[],
            segments=segments,
            base_bits=37.5,
            n_elements=4096,
            sink_k={},
            sink_v={},
            rope_cos=None,
            rope_sin=None,
            had_batch=False,
            original_dtypes={},
        )
        for k in (0, 1, 500, 5000, 7777, n):
            budget = stream.prefix_rate_bpe(k) * stream.n_elements
            assert stream.max_segments_for_bits(budget) == k
        # A budget just below the next segment's cost must not select it.
        full_budget = stream.prefix_bits(5000)
        assert stream.max_segments_for_bits(full_budget - 1e-3) == 4999

    def test_invalid_decode_arguments(self, codec_stream):
        codec, _, stream = codec_stream
        with pytest.raises(ValueError):
            codec.decode(stream, rate_bpe=1.0, n_segments=1)
        with pytest.raises(ValueError):
            codec.decode(stream, rate_bpe=-1.0)
        with pytest.raises(ValueError):
            codec.decode(stream, n_segments=-1)

    def test_orthonormal_full_stream_distortion_matches_cache_sse(self):
        # With no sinks, no recency weighting, and unit channel weights,
        # weighted coefficient distortion equals cache squared error.
        cfg = tiny_config(
            sink_tokens=0,
            token_page_size=4,
            recency_band_sizes=(0,),
            recency_band_weights=(1.0,),
            max_planes=20,
        )
        codec, _ = fitted_codec(cfg)
        cache = make_cache(12)
        stream = codec.encode(cache)
        decoded = codec.decode(stream)
        sse = sum(
            float(((cache[layer][c] - decoded[layer][c]) ** 2).sum().item())
            for layer in cache
            for c in ("k", "v")
        )
        stream_dist = stream.total_distortion(len(stream.segments))
        assert stream_dist == pytest.approx(sse, rel=1e-4, abs=1e-12)

    def test_rope_encode_decode_roundtrip(self):
        codec, _ = fitted_codec()
        cache = make_cache(21)
        S, d = cache[0]["k"].shape[2], cache[0]["k"].shape[3]
        g = torch.Generator().manual_seed(5)
        angles = torch.randn(S, d // 2, generator=g) * 0.5
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
        # Apply RoPE to keys to mimic a real cache, then codec de-rotates/rerotates.
        for layer in cache:
            cache[layer]["k"] = _rerotate_keys(cache[layer]["k"], cos, sin)
        stream = codec.encode(cache, rope_cos=cos, rope_sin=sin)
        decoded = codec.decode(stream)
        for layer in cache:
            diff = cache[layer]["k"] - decoded[layer]["k"]
            assert float((diff * diff).mean().item()) < 1e-4
            assert torch.equal(
                decoded[layer]["k"][:, :, : codec.config.sink_tokens, :],
                cache[layer]["k"][:, :, : codec.config.sink_tokens, :],
            )

    def test_stream_snapshots_config_against_caller_mutation(self, codec_stream):
        codec, cache, stream = codec_stream
        before = codec.decode(stream)
        assert stream.config is not codec.config
        codec.config.base_step = 2.0**-2
        codec.config.recency_band_weights = (1.0, 1.0)
        after = codec.decode(stream)
        for layer in cache:
            for c in ("k", "v"):
                assert torch.equal(before[layer][c], after[layer][c])

    def test_encode_detaches_stored_unit_tensors(self):
        codec, _ = fitted_codec()
        cache = make_cache(41)
        for layer in cache:
            for c in ("k", "v"):
                cache[layer][c] = cache[layer][c].requires_grad_(True)
        stream = codec.encode(cache)
        assert stream.units
        for unit in stream.units:
            assert not unit.sigma.requires_grad
            assert unit.sigma.grad_fn is None
            assert not unit.signs.requires_grad

    def test_float32_saturated_alpha_produces_finite_rates(self):
        # On the float32/MPS work path, exp(-T/sigma) and the 1-1e-12 clamp can
        # round alpha to exactly 1; significance rates must stay finite.
        codec = EmbedKVCodec(tiny_config(base_step=2.0**-30, max_planes=32))
        z = torch.tensor(
            [[1.0, -0.5, 0.25, 0.75], [0.1, -0.2, 0.3, -0.4]], dtype=torch.float32
        )
        unit = codec._encode_unit(
            z,
            tensor_type="k",
            kind="body",
            g=0,
            band=0,
            recency_weight=1.0,
        )
        assert unit.bmax > 0
        for r in unit.plane_rates:
            assert torch.isfinite(torch.tensor(r))
        for r in unit.cum_rates:
            assert torch.isfinite(torch.tensor(r))

    def test_sparse_unit_significance_rate_uses_log_domain_model(self):
        import math

        codec = EmbedKVCodec(tiny_config(base_step=2.0**-10, max_planes=20))
        z = torch.zeros(128, 1, dtype=torch.float64)
        z[0, 0] = 32.0
        unit = codec._encode_unit(
            z,
            tensor_type="k",
            kind="body",
            g=0,
            band=0,
            recency_weight=1.0,
        )
        # sigma_q = 0.25, top-plane T = 32 -> u = 128, alpha = exp(-128).
        # Significant bit + sign costs 128/ln2 + 1 model bits (plus a
        # vanishing log2(1 + alpha) term); no 1e-12 probability floor.
        expected = 128.0 / math.log(2.0) + 1.0
        assert unit.plane_rates[0] == pytest.approx(expected, rel=1e-9, abs=1e-3)
        assert unit.plane_rates[0] > 185.0

    def test_sensitivity_weights_change_rate_allocation(self):
        weights = {"0:k": 8.0, "0:v": 0.5, "1:k": 1.0, "1:v": 2.0}
        cfg = tiny_config(sensitivity_weights=weights, sensitivity_gamma=0.5, normalize_sensitivity=True)
        codec, _ = fitted_codec(cfg)
        eff = codec._effective_tensor_weights([0, 1])
        mean_raw = sum(weights.values()) / len(weights)
        assert eff[(0, "k")] == pytest.approx((8.0 / mean_raw) ** 0.5)
        assert eff[(1, "v")] == pytest.approx((2.0 / mean_raw) ** 0.5)
        cache = make_cache(31)
        stream = codec.encode(cache)
        decoded = codec.decode(stream)
        for layer in cache:
            for c in ("k", "v"):
                assert decoded[layer][c].shape == cache[layer][c].shape
