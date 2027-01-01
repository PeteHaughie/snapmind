import torch

import snapmind.models.olmoe  # noqa: F401
from snapmind.core.architecture import ARCHITECTURE
from snapmind.core.config import ModelConfig, MoEConfig


def _tiny_olmoe_config():
    return ModelConfig(
        model_type="olmoe",
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        d_ff=64,
        vocab_size=256,
        max_seq_len=128,
        norm_eps=1e-5,
        feed_forward_type="moe",
        qk_norm=True,
        moe=MoEConfig(n_experts=4, top_k=2, d_expert=32, norm_topk_prob=True),
    )


class TestOlmoeModel:
    def test_architectures_registered(self):
        assert "olmoe" in ARCHITECTURE
        assert "tiny-moe" in ARCHITECTURE
        arch = ARCHITECTURE.get("olmoe")
        assert arch.hf_repo == "allenai/OLMoE-1B-7B-0924"
        assert arch.default_config["moe"].n_experts == 64
        assert arch.default_config["moe"].top_k == 8
        assert arch.default_config["feed_forward_type"] == "moe"
        assert arch.default_config["qk_norm"] is True

    def test_tiny_moe_architecture_builds(self):
        arch = ARCHITECTURE.get("tiny-moe")
        model = arch.model_cls(ModelConfig(**arch.default_config))
        assert model.config.model_type == "tiny-moe"
        assert len(model.layers) == 2

    def test_uses_sparse_moe_layers(self):
        from snapmind.layers.moe.sparse_moe import SparseMoE

        model = ARCHITECTURE.get("tiny-moe").model_cls(ModelConfig(**ARCHITECTURE.get("tiny-moe").default_config))
        for layer in model.layers:
            assert isinstance(layer.mlp, SparseMoE)
            assert layer.mlp.n_experts == 4
            assert layer.mlp.top_k == 2

    def test_uses_qk_norm(self):
        model = ARCHITECTURE.get("tiny-moe").model_cls(ModelConfig(**ARCHITECTURE.get("tiny-moe").default_config))
        attn = model.layers[0].self_attn
        assert attn.qk_norm is True
        assert attn.q_norm.weight.shape == (attn.head_dim,)
        assert attn.k_norm.weight.shape == (attn.head_dim,)

    def test_forward_logits_shape_and_finite(self):
        model = ARCHITECTURE.get("tiny-moe").model_cls(ModelConfig(**ARCHITECTURE.get("tiny-moe").default_config))
        tokens = torch.randint(0, 256, (2, 6))
        logits = model(tokens)
        assert logits.shape == (2, 6, 256)
        assert torch.isfinite(logits).all()

    def test_cached_decode_matches_uncached_last_logits(self):
        torch.manual_seed(0)
        cfg = _tiny_olmoe_config()
        model = ARCHITECTURE.get("olmoe").model_cls(cfg)
        model.eval()
        tokens = torch.randint(0, 256, (1, 5))
        with torch.no_grad():
            full = model(tokens)
            kv_cache = {i: {"k": None, "v": None} for i in range(cfg.n_layers)}
            prefill_logits = model(tokens[:, :4], kv_cache=kv_cache)
            last_logits = model(tokens[:, 4:5], kv_cache=kv_cache, position_ids=torch.tensor([4]))
        assert torch.allclose(prefill_logits[:, -1, :], full[:, 3, :], atol=1e-4)
        assert torch.allclose(last_logits[:, -1, :], full[:, 4, :], atol=1e-4)

    def test_plan_memory_counts_moe_weights(self):
        from snapmind.core.planning import estimate_weight_bytes, kv_cache_bytes, plan_memory

        cfg = _tiny_olmoe_config()
        arch = ARCHITECTURE.get("olmoe")
        predicted = estimate_weight_bytes(arch, cfg, dtype="float32")
        model = arch.model_cls(cfg)
        actual = sum(p.numel() * p.element_size() for p in model.parameters())
        assert predicted == actual
        assert kv_cache_bytes(cfg, 8, dtype="float32") == 2 * 2 * 2 * 16 * 8 * 4
        plan = plan_memory(arch, seq_len=8, dtype="float32", config_overrides=cfg.to_dict())
        assert plan.weights_bytes == predicted
        assert any("MoE weights_bytes" in note for note in plan.notes)

    def test_gqa_qk_norm_changes_forward(self):
        from snapmind.layers.attention.gqa import GroupedQueryAttention

        torch.manual_seed(1)
        plain = GroupedQueryAttention(d_model=32, n_heads=4, qk_norm=False)
        normed = GroupedQueryAttention(d_model=32, n_heads=4, qk_norm=True)
        normed.load_state_dict(plain.state_dict(), strict=False)
        x = torch.randn(1, 4, 32)
        out_plain, _ = plain(x)
        out_normed, _ = normed(x)
        assert out_normed.shape == out_plain.shape
        assert not torch.allclose(out_plain, out_normed, atol=1e-5)

    def test_cli_list_shows_moe_models(self, capsys):
        from snapmind.serving.cli import cmd_list

        cmd_list(None)
        out = capsys.readouterr().out
        assert "tiny-moe" in out
        assert "moe (4 experts, top-2)" in out
        assert "olmoe" in out
        assert "moe (64 experts, top-8)" in out
