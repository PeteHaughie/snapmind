# ─── SECTION: Llama Model ───────────────────────────────
import torch
import torch.nn as nn

from snapmind.core.architecture import ARCHITECTURE, SupportedArchitecture
from snapmind.core.config import ModelConfig
from snapmind.layers.attention.gqa import GroupedQueryAttention
from snapmind.layers.ffn import build_ffn
from snapmind.layers.normalization.rms_norm import RMSNorm
from snapmind.layers.positional.lofar import LoFARPositionalEncoding
from snapmind.layers.positional.rope import RotaryPositionalEncoding
from snapmind.models.base import BaseModelABC


# ANCHOR: LlamaTransformerBlock
class LlamaTransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int, pe: RotaryPositionalEncoding | LoFARPositionalEncoding):
        super().__init__()
        self.layer_idx = layer_idx
        d_ff: int = config.d_ff if config.d_ff is not None else config.d_model * 4
        self.self_attn = GroupedQueryAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            dropout=config.dropout,
            bias=False,
            pe=pe,
            head_dim=config.head_dim,
            qk_norm=config.qk_norm,
            norm_eps=config.norm_eps,
        )
        self.input_layernorm = RMSNorm(normalized_shape=config.d_model, eps=config.norm_eps)
        self.post_attention_layernorm = RMSNorm(normalized_shape=config.d_model, eps=config.norm_eps)
        self.mlp = build_ffn(config, d_ff=d_ff, default_type="gated")

    def forward(
        self, x: torch.Tensor, kv_cache: dict | None = None, position_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        from snapmind.layers.attention.sdpa import create_causal_mask, create_suffix_causal_mask

        cached_k = None if kv_cache is None else kv_cache.get("k")
        cached_len = 0 if cached_k is None else int(cached_k.shape[-2])
        is_prefill = cached_len == 0
        if is_prefill:
            mask = create_causal_mask(x.shape[1], x.device)
        elif x.shape[1] > 1:
            mask = create_suffix_causal_mask(x.shape[1], cached_len, x.device)
        else:
            mask = None
        attn_out, _ = self.self_attn(self.input_layernorm(x), kv_cache=kv_cache, mask=mask, position_ids=position_ids)
        x = x + attn_out
        ffn_out = self.mlp(self.post_attention_layernorm(x))
        x = x + ffn_out
        return x


# ENDANCHOR: LlamaTransformerBlock


# ANCHOR: LlamaModel
class LlamaModel(BaseModelABC):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        head_dim = config.head_dim if config.head_dim is not None else config.d_model // config.n_heads
        self.pe: RotaryPositionalEncoding | LoFARPositionalEncoding
        if config.pe_type == "lofar":
            self.pe = LoFARPositionalEncoding(
                dim=head_dim,
                max_seq_len=config.max_seq_len,
                theta=config.rope_theta,
                config=config.lofar_config,
            )
        else:
            self.pe = RotaryPositionalEncoding(
                dim=head_dim,
                max_seq_len=config.max_seq_len,
                theta=config.rope_theta,
            )
        self.layers = nn.ModuleList([LlamaTransformerBlock(config, i, self.pe) for i in range(config.n_layers)])
        self.norm = RMSNorm(normalized_shape=config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        tokens: torch.Tensor,
        kv_cache: dict | None = None,
        position_ids: torch.Tensor | None = None,
        loop_count: int | None = None,
    ) -> torch.Tensor:
        x = self.embed(tokens)
        for i, layer in enumerate(self.layers):
            layer_kv = kv_cache[i] if kv_cache is not None else None
            x = layer(x, kv_cache=layer_kv, position_ids=position_ids)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits


# ENDANCHOR: LlamaModel

ARCHITECTURE.register(
    "tinyllama",
    SupportedArchitecture(
        name="tinyllama",
        model_cls=LlamaModel,
        hf_repo="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        default_config=dict(
            d_model=2048, n_heads=32, n_kv_heads=4, n_layers=22, vocab_size=32000,
            max_seq_len=2048, d_ff=5632, norm_eps=1e-05, rope_theta=10000.0,
            feed_forward_type="gated",
        ),
    ),
)
ARCHITECTURE.register(
    "llama",
    SupportedArchitecture(
        name="llama",
        model_cls=LlamaModel,
        hf_repo=None,
        default_config=dict(
            d_model=4096, n_heads=32, n_kv_heads=8, n_layers=32, vocab_size=32000, max_seq_len=8192,
            feed_forward_type="gated",
        ),
    ),
)
# ─── ENDSECTION: Llama Model ────────────────────────────
