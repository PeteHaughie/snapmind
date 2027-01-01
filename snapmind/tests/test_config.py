class TestModelConfig:
    def test_default_values(self):
        from snapmind.core.config import ModelConfig

        config = ModelConfig()
        assert config.d_model == 4096
        assert config.n_heads == 32
        assert config.n_layers == 32
        assert config.attention_type == "sdpa"
        assert config.pe_type == "rope"

    def test_custom_values(self):
        from snapmind.core.config import ModelConfig

        config = ModelConfig(
            d_model=768,
            n_heads=12,
            n_layers=12,
            vocab_size=50257,
            attention_type="sdpa",
            pe_type="learned",
        )
        assert config.d_model == 768
        assert config.n_heads == 12
        assert config.n_layers == 12

    def test_d_ff_inference(self):
        from snapmind.core.config import ModelConfig

        config = ModelConfig(d_model=768, d_ff=None)
        assert config.d_ff == 3072

    def test_n_kv_heads_defaults_to_n_heads(self):
        from snapmind.core.config import ModelConfig

        config = ModelConfig(n_heads=12, n_kv_heads=None)
        assert config.n_kv_heads == 12

    def test_n_kv_heads_explicit(self):
        from snapmind.core.config import ModelConfig

        config = ModelConfig(n_heads=32, n_kv_heads=8)
        assert config.n_kv_heads == 8

    def test_to_dict(self):
        from snapmind.core.config import ModelConfig

        config = ModelConfig(d_model=768)
        d = config.to_dict()
        assert d["d_model"] == 768
        assert d["model_type"] == "llama"

    def test_from_dict(self):
        from snapmind.core.config import ModelConfig

        d = {"model_type": "gpt2", "d_model": 768, "n_heads": 12}
        config = ModelConfig.from_dict(d)
        assert config.model_type == "gpt2"
        assert config.d_model == 768
        assert config.n_heads == 12

    def test_from_dict_with_defaults(self):
        from snapmind.core.config import ModelConfig

        d = {"model_type": "gpt2"}
        config = ModelConfig.from_dict(d)
        assert config.model_type == "gpt2"
        assert config.d_model == 4096

    def test_round_trip(self):
        from snapmind.core.config import ModelConfig

        original = ModelConfig(d_model=768, n_heads=12, n_layers=12)
        restored = ModelConfig.from_dict(original.to_dict())
        assert restored == original


class TestMoEConfig:
    def test_defaults(self):
        from snapmind.core.config import MoEConfig

        cfg = MoEConfig()
        assert cfg.n_experts == 0
        assert cfg.top_k == 2
        assert cfg.d_expert is None
        assert cfg.router_type == "topk_softmax"
        assert cfg.norm_topk_prob is False
        assert cfg.routed_scaling_factor == 1.0
        assert cfg.shared_experts == 0

    def test_validation(self):
        import pytest

        from snapmind.core.config import MoEConfig

        with pytest.raises(ValueError):
            MoEConfig(n_experts=-1)
        with pytest.raises(ValueError):
            MoEConfig(n_experts=4, top_k=0)
        with pytest.raises(ValueError):
            MoEConfig(n_experts=4, top_k=5)
        with pytest.raises(ValueError):
            MoEConfig(n_experts=4, top_k=2, shared_experts=-1)

    def test_model_config_round_trip_with_moe(self):
        from snapmind.core.config import ModelConfig, MoEConfig

        original = ModelConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            moe=MoEConfig(n_experts=8, top_k=2, d_expert=32),
            feed_forward_type="moe",
        )
        restored = ModelConfig.from_dict(original.to_dict())
        assert restored == original
        assert restored.moe.n_experts == 8
        assert restored.moe.top_k == 2


class TestLayerTypes:
    def test_default_dense_resolution(self):
        from snapmind.core.config import LayerSpec, ModelConfig, resolved_layer_types

        cfg = ModelConfig(n_layers=3)
        assert resolved_layer_types(cfg) == (LayerSpec("full_attention", "dense"),) * 3

    def test_feed_forward_type_moe_sets_default_ffn_kind(self):
        from snapmind.core.config import LayerSpec, ModelConfig, resolved_layer_types

        cfg = ModelConfig(n_layers=2, feed_forward_type="moe")
        assert resolved_layer_types(cfg) == (LayerSpec("full_attention", "moe"),) * 2

    def test_explicit_layer_types_and_shorthands(self):
        from snapmind.core.config import LayerSpec, ModelConfig, layer_has_kv, resolved_layer_types

        cfg = ModelConfig(
            n_layers=4,
            layer_types=("full_attention", "sliding_attention", "mlp", "moe"),
        )
        specs = resolved_layer_types(cfg)
        assert specs == (
            LayerSpec("full_attention", "dense"),
            LayerSpec("sliding_attention", "dense"),
            LayerSpec("none", "dense"),
            LayerSpec("full_attention", "moe"),
        )
        assert [layer_has_kv(spec) for spec in specs] == [True, True, False, True]

    def test_layer_types_validation(self):
        import pytest

        from snapmind.core.config import ModelConfig, resolved_layer_types

        with pytest.raises(ValueError, match="n_layers"):
            resolved_layer_types(ModelConfig(n_layers=2, layer_types=("dense",)))

        with pytest.raises(ValueError, match="unknown layer type"):
            resolved_layer_types(ModelConfig(n_layers=1, layer_types=("bogus",)))

        with pytest.raises(ValueError):
            resolved_layer_types(
                ModelConfig(n_layers=1, layer_types=({"attention": "nope", "ffn": "dense"},))
            )

    def test_layer_types_round_trip(self):
        from snapmind.core.config import LayerSpec, ModelConfig

        original = ModelConfig(
            n_layers=2,
            layer_types=(LayerSpec("linear_attention", "moe"), "mlp"),
        )
        restored = ModelConfig.from_dict(original.to_dict())
        assert restored == original


class TestKVCacheConfig:
    def test_default_values(self):
        from snapmind.core.config import KVCacheConfig

        config = KVCacheConfig()
        assert config.max_seq_len == 8192
        assert config.dtype == "bfloat16"


class TestSamplingConfig:
    def test_default_values(self):
        from snapmind.core.config import SamplingConfig

        config = SamplingConfig()
        assert config.temperature == 1.0
        assert config.max_tokens == 100
        assert config.top_k is None
        assert config.top_p is None

    def test_custom_values(self):
        from snapmind.core.config import SamplingConfig

        config = SamplingConfig(temperature=0.8, max_tokens=200, top_k=50, top_p=0.9)
        assert config.temperature == 0.8
        assert config.max_tokens == 200
        assert config.top_k == 50
        assert config.top_p == 0.9

    def test_mirostat_params(self):
        from snapmind.core.config import SamplingConfig

        config = SamplingConfig(mirostat_tau=3.0, mirostat_learning_rate=0.2)
        assert config.mirostat_tau == 3.0
        assert config.mirostat_learning_rate == 0.2


class TestEngineConfig:
    def test_default_values(self):
        from snapmind.core.config import EngineConfig

        config = EngineConfig()
        assert config.max_batch_tokens == 4096
        assert config.device == "auto"
        assert config.max_tokens == 100
