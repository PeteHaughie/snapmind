import pytest
import torch

import snapmind.models.hybrid  # noqa: F401
from snapmind.core.architecture import ARCHITECTURE
from snapmind.core.config import ModelConfig


def _build_tiny_hybrid(seed: int = 0):
    torch.manual_seed(seed)
    arch = ARCHITECTURE.get("tiny-hybrid")
    cfg = ModelConfig(**arch.default_config)
    return arch.model_cls(cfg), cfg


def _make_manual_kv(model, batch=1):
    param = next(model.parameters())
    kv = {}
    for i, spec in enumerate(model.specs):
        if spec.attention in ("full_attention", "sliding_attention"):
            kv[i] = {"k": None, "v": None}
        elif spec.attention == "linear_attention":
            kv[i] = {"state": model.init_layer_state(i, batch, param.device, param.dtype)}
        else:
            kv[i] = None
    return kv


class TestHybridModel:
    def test_tiny_hybrid_registered_and_builds(self):
        assert "tiny-hybrid" in ARCHITECTURE
        model, cfg = _build_tiny_hybrid()
        assert cfg.layer_types == ("full_attention", "sliding_attention", "linear_attention", "mlp")
        assert len(model.layers) == 4

    def test_layer_kinds_match_spec(self):
        from snapmind.layers.attention.gqa import GroupedQueryAttention
        from snapmind.layers.recurrent.linear_attention import LinearAttentionMixer

        model, _ = _build_tiny_hybrid()
        assert isinstance(model.layers[0].self_attn, GroupedQueryAttention)
        assert isinstance(model.layers[1].self_attn, GroupedQueryAttention)
        assert isinstance(model.layers[2].mixer, LinearAttentionMixer)
        assert model.layers[2].self_attn is None
        assert model.layers[3].self_attn is None
        assert model.layers[3].mixer is None

    def test_full_forward_logits_shape(self):
        model, _ = _build_tiny_hybrid()
        tokens = torch.randint(0, 128, (2, 6))
        logits = model(tokens)
        assert logits.shape == (2, 6, 128)
        assert torch.isfinite(logits).all()

    def test_cached_prefill_and_decode_matches_full_forward(self):
        model, _ = _build_tiny_hybrid(1)
        model.eval()
        tokens = torch.randint(0, 128, (1, 7))
        with torch.no_grad():
            full = model(tokens)
            kv = _make_manual_kv(model)
            prefill = model(tokens[:, :4], kv_cache=kv)
            step_logits = [prefill[:, -1, :]]
            for pos in range(4, 7):
                out = model(tokens[:, pos : pos + 1], kv_cache=kv, position_ids=torch.tensor([pos]))
                step_logits.append(out[:, -1, :])
        assert torch.allclose(prefill, full[:, :4, :], atol=1e-4)
        for i, pos in enumerate(range(4, 7)):
            assert torch.allclose(step_logits[i + 1], full[:, pos, :], atol=1e-4)

    def test_chunked_suffix_prefill_matches_forward(self):
        model, _ = _build_tiny_hybrid(2)
        model.eval()
        tokens = torch.randint(0, 128, (1, 8))
        with torch.no_grad():
            full = model(tokens)
            kv = _make_manual_kv(model)
            model(tokens[:, :3], kv_cache=kv)
            chunk = model(
                tokens[:, 3:6], kv_cache=kv, position_ids=torch.arange(3, 6).unsqueeze(0)
            )
            last = model(tokens[:, 6:7], kv_cache=kv, position_ids=torch.tensor([6]))
        assert torch.allclose(chunk, full[:, 3:6, :], atol=1e-4)
        assert torch.allclose(last, full[:, 6:7, :], atol=1e-4)

    def test_state_layer_changes_state_between_tokens(self):
        model, _ = _build_tiny_hybrid(3)
        kv = _make_manual_kv(model)
        before = kv[2]["state"].clone()
        with torch.no_grad():
            model(torch.randint(0, 128, (1, 3)), kv_cache=kv)
        assert kv[2]["state"].shape == before.shape
        assert not torch.equal(kv[2]["state"], before)


class TestHybridCacheIntegration:
    def test_naive_cache_snapshot_restores_state_layer(self):
        from snapmind.kv_cache.naive import NaiveKVCache

        model, _ = _build_tiny_hybrid(4)
        model.eval()
        cache = NaiveKVCache(max_seq_len=64, n_layers=4, n_heads=4, head_dim=8)
        kv = cache.layer_dicts()
        kv[2] = {"state": model.init_layer_state(2, 1, torch.device("cpu"), torch.float32)}
        kv[3] = None
        tokens = torch.randint(0, 128, (1, 6))
        with torch.no_grad():
            model(tokens[:, :4], kv_cache=kv)
            snap = cache.snapshot()
            saved_state = kv[2]["state"].clone()
            out_a = model(tokens[:, 4:5], kv_cache=kv, position_ids=torch.tensor([4]))
            assert not torch.equal(kv[2]["state"], saved_state)
            cache.restore(snap)
            assert torch.equal(cache.layer_dicts()[2]["state"], saved_state)
            assert cache.layer_dicts()[3] is None
            out_b = model(tokens[:, 4:5], kv_cache=cache.layer_dicts(), position_ids=torch.tensor([4]))
        assert torch.allclose(out_a, out_b, atol=1e-6)

    def test_naive_cache_tentative_advance_aborts_state(self):
        from snapmind.kv_cache.naive import NaiveKVCache

        model, _ = _build_tiny_hybrid(5)
        model.eval()
        cache = NaiveKVCache(max_seq_len=64, n_layers=4, n_heads=4, head_dim=8)
        kv = cache.layer_dicts()
        kv[2] = {"state": model.init_layer_state(2, 1, torch.device("cpu"), torch.float32)}
        kv[3] = None
        tokens = torch.randint(0, 128, (1, 5))
        with torch.no_grad():
            model(tokens[:, :3], kv_cache=kv)
            original = kv[2]["state"].clone()
            advance = cache.advance()
            model(tokens[:, 3:4], kv_cache=kv, position_ids=torch.tensor([3]))
            assert not torch.equal(kv[2]["state"], original)
            advance.abort()
            assert torch.equal(cache.layer_dicts()[2]["state"], original)

    def test_engine_initializes_hybrid_cache_and_generates(self):
        from snapmind.core.config import EngineConfig
        from snapmind.engine.generate import GenerateEngine
        from snapmind.sampling.greedy import GreedySampler

        class StubTokenizer:
            eos_token_id = -1

            def encode(self, text):
                return [1, 2, 3, 4]

            def decode(self, ids):
                return f"<{ids[0]}>"

        model, _ = _build_tiny_hybrid(6)
        tok = StubTokenizer()
        engine = GenerateEngine(model, tok, GreedySampler(), eos_token_id=-1, engine_config=EngineConfig(max_tokens=2))
        kv = engine._make_kv_cache()
        assert kv[3] is None
        assert kv[2]["state"].shape == (1, 4, 8, 8)
        assert kv[0]["k"] is None and kv[1]["v"] is None

        async def run():
            return [t async for t in engine.generate("hello", max_tokens=2, temperature=0.0)]

        import asyncio

        tokens = asyncio.run(run())
        assert len(tokens) == 2

    def test_prefix_cache_rejects_hybrid_model(self):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.kv_cache.prefix import PrefixCache, PrefixCacheUnsupportedError
        from snapmind.sampling.greedy import GreedySampler

        class StubTokenizer:
            eos_token_id = -1

            def encode(self, text):
                return [1, 2]

            def decode(self, ids):
                return "x"

        model, _ = _build_tiny_hybrid(7)
        with pytest.raises(PrefixCacheUnsupportedError):
            GenerateEngine(
                model,
                StubTokenizer(),
                GreedySampler(),
                prefix_cache=PrefixCache(block_size=2, max_blocks=4),
            )

    def test_engine_rejects_cache_without_layer_state_support(self):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.kv_cache.paged import PagedKVCache
        from snapmind.sampling.greedy import GreedySampler

        class StubTokenizer:
            eos_token_id = -1

            def encode(self, text):
                return [1, 2]

            def decode(self, ids):
                return "x"

        model, _ = _build_tiny_hybrid(8)
        cache = PagedKVCache(max_seq_len=64, n_layers=4, n_heads=4, head_dim=8)
        engine = GenerateEngine(model, StubTokenizer(), GreedySampler(), kvcache=cache)
        with pytest.raises(TypeError, match="supports_layer_state"):
            engine._make_kv_cache()


class TestHybridPlanning:
    def test_state_bytes_and_kv_layer_counts(self):
        from snapmind.core.planning import kv_cache_bytes, plan_memory

        arch = ARCHITECTURE.get("tiny-hybrid")
        cfg = ModelConfig(**arch.default_config)
        # Layer 2 is linear_attention: state (1, 4 heads, 8, 8) float32 = 1024 bytes.
        assert kv_cache_bytes(cfg, 8, dtype="float32") == 2 * 2 * 2 * 8 * 8 * 4
        plan = plan_memory(arch, seq_len=8, dtype="float32")
        assert plan.state_bytes == 4 * 8 * 8 * 4
        assert plan.total_bytes == plan.weights_bytes + plan.kv_cache_bytes + plan.state_bytes
        assert any("fixed-state layer memory" in note for note in plan.notes)
        assert any("batch=1 only" in note for note in plan.notes)


class TestHybridGDPModel:
    def test_tiny_hybrid_gdp_registered_and_builds(self):
        from snapmind.layers.recurrent.gdp import GatedDeltaProductMixer

        assert "tiny-hybrid-gdp" in ARCHITECTURE
        arch = ARCHITECTURE.get("tiny-hybrid-gdp")
        cfg = ModelConfig(**arch.default_config)
        model = arch.model_cls(cfg)
        assert len(model.layers) == 3
        assert model.layers[0].self_attn is not None
        assert isinstance(model.layers[1].mixer, GatedDeltaProductMixer)
        assert model.layers[2].self_attn is None and model.layers[2].mixer is None

    def test_gdp_cached_decode_matches_full_forward(self):
        arch = ARCHITECTURE.get("tiny-hybrid-gdp")
        torch.manual_seed(11)
        cfg = ModelConfig(**arch.default_config)
        model = arch.model_cls(cfg)
        model.eval()
        tokens = torch.randint(0, 128, (1, 6))
        param = next(model.parameters())
        kv = {
            0: {"k": None, "v": None},
            1: {"state": model.init_layer_state(1, 1, param.device, param.dtype)},
            2: None,
        }
        with torch.no_grad():
            full = model(tokens)
            prefill = model(tokens[:, :3], kv_cache=kv)
            steps = [
                model(tokens[:, pos : pos + 1], kv_cache=kv, position_ids=torch.tensor([pos]))
                for pos in range(3, 6)
            ]
        assert torch.allclose(prefill, full[:, :3, :], atol=1e-4)
        for i, pos in enumerate(range(3, 6)):
            assert torch.allclose(steps[i], full[:, pos : pos + 1, :], atol=1e-4)

    def test_gdp_plan_memory_counts_gdp_state(self):
        from snapmind.core.planning import kv_cache_bytes, plan_memory

        arch = ARCHITECTURE.get("tiny-hybrid-gdp")
        cfg = ModelConfig(**arch.default_config)
        # Layer 1 GDP state: recurrent 4*8*8=256 + conv 3*160=480 = 736 fp32 elements.
        assert kv_cache_bytes(cfg, 8, dtype="float32") == 2 * 1 * 2 * 8 * 8 * 4
        plan = plan_memory(arch, seq_len=8, dtype="float32")
        assert plan.state_bytes == 736 * 4
        assert plan.total_bytes == plan.weights_bytes + plan.kv_cache_bytes + plan.state_bytes

    def test_gdp_config_round_trip(self):
        from snapmind.core.config import GDPConfig

        cfg = ModelConfig(
            n_layers=2,
            linear_attention_type="gdp",
            gdp=GDPConfig(num_value_heads=8, value_head_dim=16, num_key_heads=4, key_head_dim=8),
            layer_types=("full_attention", "linear_attention"),
        )
        restored = ModelConfig.from_dict(cfg.to_dict())
        assert restored == cfg
        assert restored.gdp.num_householder == 3
