import pytest
import torch

import snapmind.models.olmoe  # noqa: F401
from snapmind.core.architecture import ARCHITECTURE
from snapmind.core.config import ModelConfig
from snapmind.layers.moe.sparse_moe import SparseMoE
from snapmind.layers.moe.trace import RouteRecorder, replay_forward


def _tiny_moe(seed: int = 0):
    torch.manual_seed(seed)
    arch = ARCHITECTURE.get("tiny-moe")
    model = arch.model_cls(ModelConfig(**arch.default_config))
    return model


class TestRouteRecorder:
    def test_records_every_moe_layer_with_counts(self):
        model = _tiny_moe(1)
        tokens = torch.randint(0, 256, (2, 4))
        with RouteRecorder(model) as recorder:
            logits = model(tokens)
        assert logits.shape == (2, 4, 256)
        assert len(recorder.records) == 2
        names = {r.module for r in recorder.records}
        assert names == {"layers.0.mlp", "layers.1.mlp"}
        for record in recorder.records:
            assert record.indices.shape == (8, 2)
            assert record.weights.shape == (8, 2)
            assert int(record.expert_counts.sum()) == 8 * 2
            assert record.tokens == 8
        assert all(not m.record_routing for m in model.modules() if isinstance(m, SparseMoE))

    def test_restores_previous_record_routing_flag(self):
        model = _tiny_moe(2)
        layer = model.layers[0].mlp
        assert isinstance(layer, SparseMoE)
        layer.record_routing = True
        with RouteRecorder(model):
            pass
        assert layer.record_routing is True
        assert model.layers[1].mlp.record_routing is False

    def test_multiple_forward_calls_accumulate_and_last_forward_selects_latest(self):
        model = _tiny_moe(3)
        with RouteRecorder(model) as recorder:
            model(torch.randint(0, 256, (1, 3)))
            model(torch.randint(0, 256, (1, 5)))
        assert len(recorder.records) == 4
        per_layer = recorder.per_layer()
        assert len(per_layer["layers.0.mlp"]) == 2
        assert per_layer["layers.0.mlp"][0].tokens == 3
        assert per_layer["layers.0.mlp"][1].tokens == 5
        latest = recorder.last_forward()
        assert latest["layers.0.mlp"].tokens == 5
        recorder.reset()
        assert recorder.records == []

    def test_replay_reproduces_logits_with_forced_routes(self):
        model = _tiny_moe(4)
        tokens = torch.randint(0, 256, (2, 4))
        with RouteRecorder(model) as recorder:
            logits = model(tokens)
        routes = recorder.last_forward()
        assert set(routes) == {"layers.0.mlp", "layers.1.mlp"}
        torch.manual_seed(99)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, SparseMoE):
                    module.router.gate.weight.copy_(torch.randn_like(module.router.gate.weight))
        replayed = replay_forward(model, routes, tokens)
        assert torch.allclose(logits, replayed, atol=1e-5)
        # Forced routes are one-shot; the next forward uses the perturbed router.
        fresh = model(tokens)
        assert not torch.allclose(logits, fresh, atol=1e-5)

    def test_replay_accepts_plain_dict_routes(self):
        model = _tiny_moe(5)
        tokens = torch.randint(0, 256, (1, 3))
        with RouteRecorder(model) as recorder:
            logits = model(tokens)
        routes = {
            name: {"indices": rec.indices, "weights": rec.weights}
            for name, rec in recorder.last_forward().items()
        }
        assert torch.allclose(replay_forward(model, routes, tokens), logits, atol=1e-6)

    def test_replay_validation(self):
        model = _tiny_moe(6)
        tokens = torch.randint(0, 256, (1, 3))
        with pytest.raises(TypeError, match="not a SparseMoE"):
            replay_forward(model, {"layers.0": {"indices": torch.zeros(3, 2), "weights": torch.ones(3, 2)}}, tokens)
        with pytest.raises(ValueError, match="tokens"):
            replay_forward(
                model,
                {"layers.0.mlp": {"indices": torch.zeros(2, 2, dtype=torch.long), "weights": torch.ones(2, 2)}},
                tokens,
            )
        layer = model.layers[0].mlp
        with pytest.raises(ValueError):
            layer.set_forced_routing(torch.zeros(3, 1, dtype=torch.long), torch.ones(3, 1))
        with pytest.raises(ValueError):
            layer.set_forced_routing(torch.zeros(3, 2), torch.ones(4, 2))

    def test_empty_token_forward_records_empty_routes(self):
        model = _tiny_moe(7)
        with RouteRecorder(model) as recorder:
            model(torch.randint(0, 256, (1, 0)))
        assert len(recorder.records) == 2
        for record in recorder.records:
            assert record.indices.shape == (0, 2)
            assert record.tokens == 0
            assert int(record.expert_counts.sum()) == 0
