import pytest
import torch

from snapmind.core.registry import FFN, RegistryError


class TestFFNBase:
    def test_cannot_instantiate_directly(self):
        from snapmind.layers.ffn_base import FFNBase

        with pytest.raises(TypeError):
            FFNBase()

    def test_minimal_subclass_works(self):
        from snapmind.layers.ffn_base import FFNBase

        class MinimalFFN(FFNBase):
            def __init__(self, d_model, d_ff, dropout=0.0):
                super().__init__()
                self.d_model = d_model
                self.d_ff = d_ff

            def forward(self, x):
                return x

        ffn = MinimalFFN(d_model=8, d_ff=16)
        x = torch.randn(2, 4, 8)
        assert ffn(x).shape == (2, 4, 8)


class TestBuiltinFFNs:
    def test_registered_implementations_subclass_base(self):
        from snapmind.layers.feed_forward import FeedForward
        from snapmind.layers.ffn_base import FFNBase
        from snapmind.layers.gated_feed_forward import GatedFeedForward

        assert issubclass(FeedForward, FFNBase)
        assert issubclass(GatedFeedForward, FFNBase)

    def test_registry_dispatch(self):
        from snapmind.layers.feed_forward import FeedForward
        from snapmind.layers.ffn import create_ffn
        from snapmind.layers.gated_feed_forward import GatedFeedForward

        assert "dense" in FFN.list()
        assert "gated" in FFN.list()
        dense = create_ffn("dense", d_model=16, d_ff=32)
        gated = create_ffn("gated", d_model=16, d_ff=32)
        assert isinstance(dense, FeedForward)
        assert isinstance(gated, GatedFeedForward)
        x = torch.randn(2, 4, 16)
        assert dense(x).shape == (2, 4, 16)
        assert gated(x).shape == (2, 4, 16)

    def test_unknown_ffn_key_raises(self):
        from snapmind.layers.ffn import create_ffn

        with pytest.raises(RegistryError):
            create_ffn("not_a_real_ffn", d_model=16, d_ff=32)


class TestBlockFFNDispatch:
    def test_gpt2_block_defaults_to_dense_ffn(self, tiny_config):
        from snapmind.layers.feed_forward import FeedForward
        from snapmind.layers.transformer_block import TransformerBlock

        block = TransformerBlock(tiny_config, layer_idx=0)
        assert isinstance(block.feed_forward, FeedForward)

    def test_gpt2_block_honours_feed_forward_type(self, tiny_config):
        from snapmind.layers.gated_feed_forward import GatedFeedForward
        from snapmind.layers.transformer_block import TransformerBlock

        tiny_config.feed_forward_type = "gated"
        block = TransformerBlock(tiny_config, layer_idx=0)
        assert isinstance(block.feed_forward, GatedFeedForward)

    def test_llama_block_defaults_to_gated_ffn(self):
        from snapmind.core.config import ModelConfig
        from snapmind.layers.gated_feed_forward import GatedFeedForward
        from snapmind.models.llama import LlamaTransformerBlock

        cfg = ModelConfig(d_model=32, n_heads=4, n_kv_heads=2, n_layers=1, d_ff=64, vocab_size=64)
        block = LlamaTransformerBlock(cfg, layer_idx=0, pe=None)
        assert isinstance(block.mlp, GatedFeedForward)

    def test_mistral_block_defaults_to_gated_ffn(self):
        from snapmind.core.config import ModelConfig
        from snapmind.layers.gated_feed_forward import GatedFeedForward
        from snapmind.models.mistral import MistralTransformerBlock

        cfg = ModelConfig(d_model=32, n_heads=4, n_kv_heads=2, n_layers=1, d_ff=64, vocab_size=64)
        block = MistralTransformerBlock(cfg, layer_idx=0, pe=None, window_size=0)
        assert isinstance(block.mlp, GatedFeedForward)
