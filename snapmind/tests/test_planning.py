import pytest
import torch

import snapmind.models.gpt2  # noqa: F401
from snapmind.core.architecture import ARCHITECTURE
from snapmind.core.planning import (
    estimate_weight_bytes,
    format_bytes,
    kv_cache_bytes,
    plan_memory,
)
from snapmind.kv_cache.naive import NaiveKVCache


class TestMemoryPlanning:
    def test_kv_bytes_match_cache_memory_usage(self):
        from snapmind.core.config import ModelConfig

        cfg = ModelConfig(
            model_type="gpt2",
            d_model=32,
            n_heads=4,
            n_kv_heads=4,
            n_layers=2,
            d_ff=128,
            vocab_size=256,
            max_seq_len=64,
            pe_type="learned",
        )
        seq_len = 10
        predicted = kv_cache_bytes(cfg, seq_len, dtype="float32")
        cache = NaiveKVCache(max_seq_len=64, n_layers=2, n_heads=4, head_dim=8)
        k = torch.randn(1, 4, seq_len, 8)
        cache.store(0, k, k, 0)
        cache.store(1, k, k, 0)
        assert cache.memory_usage()["total_bytes"] == predicted

    def test_weight_bytes_match_parameter_count(self):
        arch = ARCHITECTURE.get("gpt2")
        overrides = dict(
            model_type="gpt2",
            d_model=32,
            n_heads=4,
            n_kv_heads=4,
            n_layers=2,
            d_ff=128,
            vocab_size=256,
            max_seq_len=64,
            pe_type="learned",
        )
        from snapmind.core.config import ModelConfig

        cfg = ModelConfig(**overrides)
        predicted = estimate_weight_bytes(arch, cfg, dtype="bfloat16")
        model = arch.model_cls(cfg)
        actual = sum(p.numel() for p in model.parameters()) * 2
        assert predicted == actual

    def test_plan_totals_and_fit(self):
        arch = ARCHITECTURE.get("gpt2")
        overrides = dict(model_type="gpt2", d_model=32, n_heads=4, n_layers=2, vocab_size=256, pe_type="learned")
        plan_no_budget = plan_memory(arch, seq_len=16, dtype="float32", config_overrides=overrides)
        assert plan_no_budget.total_bytes == plan_no_budget.weights_bytes + plan_no_budget.kv_cache_bytes
        assert plan_no_budget.fits is None
        assert any("budget" in note for note in plan_no_budget.notes)

        plan_fits = plan_memory(
            arch,
            seq_len=16,
            dtype="float32",
            budget_bytes=plan_no_budget.total_bytes,
            config_overrides=overrides,
        )
        assert plan_fits.fits is True

        plan_too_small = plan_memory(
            arch,
            seq_len=16,
            dtype="float32",
            budget_bytes=plan_no_budget.total_bytes - 1,
            config_overrides=overrides,
        )
        assert plan_too_small.fits is False

    def test_unsupported_dtype_raises(self):
        arch = ARCHITECTURE.get("gpt2")
        with pytest.raises(ValueError):
            plan_memory(arch, seq_len=8, dtype="int4")

    def test_kv_bytes_scales_linearly_with_seq_len(self):
        arch = ARCHITECTURE.get("gpt2")
        overrides = dict(d_model=32, n_heads=4, n_layers=2, vocab_size=256, pe_type="learned")
        p1 = plan_memory(arch, seq_len=16, config_overrides=overrides)
        p2 = plan_memory(arch, seq_len=32, config_overrides=overrides)
        assert p2.kv_cache_bytes == 2 * p1.kv_cache_bytes

    def test_format_bytes(self):
        assert format_bytes(0) == "0 B"
        assert format_bytes(2048) == "2.00 KiB"
        assert format_bytes(1024 * 1024) == "1.00 MiB"

    def test_kv_bytes_counts_only_kv_layers(self):
        from snapmind.core.config import ModelConfig

        dense = ModelConfig(d_model=32, n_heads=4, n_kv_heads=4, n_layers=4, head_dim=8, pe_type="learned")
        mixed = ModelConfig(
            d_model=32,
            n_heads=4,
            n_kv_heads=4,
            n_layers=4,
            head_dim=8,
            pe_type="learned",
            layer_types=("full_attention", "mlp", "linear_attention", "sliding_attention"),
        )
        assert kv_cache_bytes(dense, 10, dtype="float32") == 2 * 4 * 4 * 8 * 10 * 4
        assert kv_cache_bytes(mixed, 10, dtype="float32") == 2 * 2 * 4 * 8 * 10 * 4

    def test_plan_notes_unmodeled_layer_states(self):
        arch = ARCHITECTURE.get("gpt2")
        overrides = dict(
            d_model=32,
            n_heads=4,
            n_kv_heads=4,
            n_layers=2,
            vocab_size=256,
            pe_type="learned",
            layer_types=("linear_attention", "mlp"),
        )
        plan = plan_memory(arch, seq_len=8, config_overrides=overrides)
        assert plan.kv_cache_bytes == 0
        assert any("fixed-state layer memory" in note for note in plan.notes)
        assert any("attention='none'" in note for note in plan.notes)
