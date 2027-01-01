import pytest
import torch

from snapmind.core.state import clone_state_value, state_nbytes


class TestStatefulLayerABC:
    def test_cannot_instantiate_directly(self):
        from snapmind.layers.state import StatefulLayerABC

        with pytest.raises(TypeError):
            StatefulLayerABC()

    def test_minimal_subclass_snapshot_round_trip(self):
        from snapmind.layers.state import StatefulLayerABC

        class Accumulator(StatefulLayerABC):
            def init_state(self, batch_size, device, dtype):
                return torch.zeros(batch_size, 4, device=device, dtype=dtype)

            def forward(self, x, layer_state=None, position_ids=None):
                if layer_state is not None:
                    state = layer_state.get("state")
                    if state is None:
                        state = self.init_state(x.shape[0], x.device, x.dtype)
                    layer_state["state"] = state + x
                return x

        layer = Accumulator()
        state = {"state": layer.init_state(1, torch.device("cpu"), torch.float32)}
        layer(torch.ones(1, 4), layer_state=state)
        handle = layer.snapshot_state(state)
        layer(torch.ones(1, 4) * 5, layer_state=state)
        assert torch.equal(state["state"], torch.full((1, 4), 6.0))
        layer.restore_state(state, handle)
        assert torch.equal(state["state"], torch.ones(1, 4))

    def test_linear_attention_implements_stateful_contract(self):
        from snapmind.layers.recurrent.linear_attention import LinearAttentionMixer
        from snapmind.layers.state import StatefulLayerABC

        mixer = LinearAttentionMixer(d_model=16, n_heads=4)
        assert isinstance(mixer, StatefulLayerABC)
        state = mixer.init_state(2, torch.device("cpu"), torch.float32)
        assert state.shape == (2, 4, 4, 4)


class TestStateHelpers:
    def test_clone_state_value_is_deep_for_tensors(self):
        payload = {"a": torch.ones(2), "b": [torch.zeros(3), {"c": torch.ones(1)}], "n": None}
        cloned = clone_state_value(payload)
        payload["a"].add_(1)
        payload["b"][0].add_(2)
        payload["b"][1]["c"].add_(3)
        assert torch.equal(cloned["a"], torch.ones(2))
        assert torch.equal(cloned["b"][0], torch.zeros(3))
        assert torch.equal(cloned["b"][1]["c"], torch.ones(1))
        assert cloned["n"] is None

    def test_state_nbytes_counts_tensor_leaves(self):
        payload = {"a": torch.zeros(2, 4, dtype=torch.float32), "b": (torch.zeros(3, dtype=torch.float16),)}
        assert state_nbytes(payload) == 2 * 4 * 4 + 3 * 2
        assert state_nbytes(None) == 0
