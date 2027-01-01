# ─── SECTION: SafetensorsLoader Tests ─────────────────────
import tempfile

import pytest

from snapmind.core.config import ModelConfig
from snapmind.core.registry import RegistryError
from snapmind.loaders.safetensors import SafetensorsLoader


class TestSafetensorsLoaderLocal:
    def test_load_from_local_path_returns_expected_keys(self, tiny_gpt2, tiny_config):
        state_dict = {k: v.clone() for k, v in tiny_gpt2.state_dict().items()}
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            from safetensors.torch import save_file

            save_file(state_dict, f.name)
            loader = SafetensorsLoader()
            result = loader.load(f.name, tiny_gpt2, tiny_config)
        assert "missing" in result
        assert "unexpected" in result
        assert "path" in result
        assert result["path"] == f.name

    def test_invalid_path(self, tiny_gpt2, tiny_config):
        loader = SafetensorsLoader()
        with pytest.raises(Exception):
            loader.load("/nonexistent/path/model.safetensors", tiny_gpt2, tiny_config)


class TestSafetensorsLoaderHF:
    def test_raises_for_unknown_model(self, tiny_gpt2):
        unknown_config = ModelConfig(model_type="unknown_model")
        loader = SafetensorsLoader()
        with pytest.raises(RegistryError, match="unknown key 'unknown_model'"):
            loader.load(None, tiny_gpt2, unknown_config)


class TestSafetensorsLoaderContract:
    def test_extends_abc(self):
        from snapmind.loaders.base import WeightLoaderABC

        assert issubclass(SafetensorsLoader, WeightLoaderABC)


class TestOlmoeRemap:
    def _tiny_model_and_hf_state(self):

        from snapmind.core.config import MoEConfig
        from snapmind.models.olmoe import OlmoeModel

        cfg = ModelConfig(
            model_type="olmoe",
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            d_ff=64,
            vocab_size=256,
            max_seq_len=128,
            feed_forward_type="moe",
            qk_norm=True,
            moe=MoEConfig(n_experts=4, top_k=2, d_expert=32, norm_topk_prob=True),
        )
        model = OlmoeModel(cfg)
        local = model.state_dict()
        hf: dict = {
            "model.embed_tokens.weight": local["embed.weight"],
            "model.norm.weight": local["norm.weight"],
            "lm_head.weight": local["lm_head.weight"],
        }
        layer_map = {
            "self_attn.q_proj": "self_attn.q_proj",
            "self_attn.k_proj": "self_attn.k_proj",
            "self_attn.v_proj": "self_attn.v_proj",
            "self_attn.o_proj": "self_attn.out_proj",
            "self_attn.q_norm": "self_attn.q_norm",
            "self_attn.k_norm": "self_attn.k_norm",
            "input_layernorm": "input_layernorm",
            "post_attention_layernorm": "post_attention_layernorm",
        }
        for i in range(cfg.n_layers):
            for hf_name, local_name in layer_map.items():
                hf[f"model.layers.{i}.{hf_name}.weight"] = local[f"layers.{i}.{local_name}.weight"]
            hf[f"model.layers.{i}.mlp.gate.weight"] = local[f"layers.{i}.mlp.router.gate.weight"]
            for proj in ("gate_proj", "up_proj", "down_proj"):
                stacked = local[f"layers.{i}.mlp.experts.{proj}"]
                for j in range(cfg.moe.n_experts):
                    hf[f"model.layers.{i}.mlp.experts.{j}.{proj}.weight"] = stacked[j].clone()
        return cfg, model, hf, local

    def test_loads_stacked_experts_and_router(self):
        import tempfile

        import torch
        from safetensors.torch import save_file

        cfg, model, hf, local = self._tiny_model_and_hf_state()
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(hf, f.name)
            result = SafetensorsLoader().load(f.name, model, cfg)
        # RoPE cos/sin buffers are non-checkpoint state; everything else must map.
        assert all(key.endswith(("cos_cached", "sin_cached")) for key in result["missing"])
        assert result["unexpected"] == []
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, local[name]), name

    def test_partial_expert_set_raises(self):
        cfg, model, hf, _ = self._tiny_model_and_hf_state()
        # Drop one expert of layer 0 gate_proj.
        del hf["model.layers.0.mlp.experts.0.gate_proj.weight"]
        from snapmind.loaders.safetensors import _remap_olmoe

        with pytest.raises(ValueError, match="3/4 experts"):
            _remap_olmoe(hf, model, cfg)


# ─── ENDSECTION: SafetensorsLoader Tests ──────────────────
