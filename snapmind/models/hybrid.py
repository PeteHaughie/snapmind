# ─── SECTION: Hybrid Model ───────────────────────────────
"""Per-layer hybrid decoder driven by ``ModelConfig.layer_types``.

Each layer resolves to a :class:`LayerSpec`: ``full_attention`` or
``sliding_attention`` layers own a KV cache entry, ``linear_attention`` layers
own fixed state, and ``mlp`` layers carry neither.  Every layer still has its
own FFN selected by the spec's ``ffn`` kind.
"""

import torch
import torch.nn as nn

from snapmind.core.architecture import ARCHITECTURE, SupportedArchitecture
from snapmind.core.config import GDPConfig, LayerSpec, ModelConfig, resolved_layer_types
from snapmind.layers.attention.gqa import GroupedQueryAttention
from snapmind.layers.attention.sdpa import create_causal_mask, create_suffix_causal_mask
from snapmind.layers.ffn import build_ffn
from snapmind.layers.normalization.rms_norm import RMSNorm
from snapmind.layers.positional.lofar import LoFARPositionalEncoding
from snapmind.layers.positional.rope import RotaryPositionalEncoding
from snapmind.layers.recurrent.gdp import GatedDeltaProductMixer
from snapmind.layers.recurrent.linear_attention import LinearAttentionMixer
from snapmind.models.base import BaseModelABC


def _sliding_window_mask(
    seq_len: int, cached_len: int, device: torch.device, window_size: int
) -> torch.Tensor:
    """Causal mask allowing each query to attend at most *window_size* keys (incl. itself)."""
    if window_size <= 0:
        if cached_len == 0:
            return create_causal_mask(seq_len, device)
        return create_suffix_causal_mask(seq_len, cached_len, device)
    total = cached_len + seq_len
    q_pos = torch.arange(cached_len, cached_len + seq_len, device=device).unsqueeze(1)
    k_pos = torch.arange(total, device=device).unsqueeze(0)
    allowed = (k_pos <= q_pos) & (k_pos >= q_pos - window_size + 1)
    mask = torch.zeros((seq_len, total), device=device)
    return mask.masked_fill(~allowed, float("-inf"))


# ANCHOR: HybridBlock
class HybridBlock(nn.Module):
    """One decoder layer whose mixer comes from its :class:`LayerSpec`."""

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        spec: LayerSpec,
        pe: RotaryPositionalEncoding | LoFARPositionalEncoding | None,
        window_size: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.spec = spec
        self.window_size = window_size
        d_ff = config.d_ff if config.d_ff is not None else config.d_model * 4
        self.input_layernorm = RMSNorm(normalized_shape=config.d_model, eps=config.norm_eps)
        self.post_attention_layernorm = RMSNorm(normalized_shape=config.d_model, eps=config.norm_eps)
        self.self_attn: GroupedQueryAttention | None = None
        self.mixer: LinearAttentionMixer | GatedDeltaProductMixer | None = None
        if spec.attention in ("full_attention", "sliding_attention"):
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
        elif spec.attention == "linear_attention":
            if getattr(config, "linear_attention_type", "") == "gdp":
                gdp = config.gdp
                self.mixer = GatedDeltaProductMixer(
                    config.d_model,
                    num_value_heads=gdp.num_value_heads,
                    value_head_dim=gdp.value_head_dim,
                    num_key_heads=gdp.num_key_heads,
                    key_head_dim=gdp.key_head_dim,
                    conv_kernel_dim=gdp.conv_kernel_dim,
                    num_householder=gdp.num_householder,
                    rms_norm_eps=config.norm_eps,
                )
            else:
                self.mixer = LinearAttentionMixer(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    head_dim=config.head_dim,
                )
        self.mlp = build_ffn(config, d_ff=d_ff, default_type="gated", ffn_type=spec.ffn)

    def init_state(self, batch_size: int, device, dtype):
        if self.mixer is not None:
            return self.mixer.init_state(batch_size, device, dtype)
        return None

    def _attention_mask(self, x: torch.Tensor, kv_cache: dict | None) -> torch.Tensor | None:
        cached_k = None if kv_cache is None else kv_cache.get("k")
        cached_len = 0 if cached_k is None else int(cached_k.shape[-2])
        if self.spec.attention == "sliding_attention":
            return _sliding_window_mask(x.shape[1], cached_len, x.device, self.window_size)
        if cached_len == 0:
            return create_causal_mask(x.shape[1], x.device)
        if x.shape[1] > 1:
            return create_suffix_causal_mask(x.shape[1], cached_len, x.device)
        return None

    def forward(
        self, x: torch.Tensor, kv_cache: dict | None = None, position_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.self_attn is not None:
            mask = self._attention_mask(x, kv_cache)
            attn_out, _ = self.self_attn(
                self.input_layernorm(x), kv_cache=kv_cache, mask=mask, position_ids=position_ids
            )
            x = x + attn_out
        elif self.mixer is not None:
            x = x + self.mixer(self.input_layernorm(x), layer_state=kv_cache, position_ids=position_ids)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# ENDANCHOR: HybridBlock


# ANCHOR: HybridModel
class HybridModel(BaseModelABC):
    """Decoder stack mixing full/sliding attention, fixed-state mixers, and MLP-only layers."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.config = config
        self.specs = resolved_layer_types(config)
        self.window_size = getattr(config, "window_size", 0)
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        head_dim = config.head_dim if config.head_dim is not None else config.d_model // config.n_heads
        self.pe: RotaryPositionalEncoding | LoFARPositionalEncoding | None
        if config.pe_type == "lofar":
            self.pe = LoFARPositionalEncoding(
                dim=head_dim,
                max_seq_len=config.max_seq_len,
                theta=config.rope_theta,
                config=config.lofar_config,
            )
        elif config.pe_type == "none":
            self.pe = None
        else:
            self.pe = RotaryPositionalEncoding(
                dim=head_dim,
                max_seq_len=config.max_seq_len,
                theta=config.rope_theta,
            )
        self.layers = nn.ModuleList(
            [HybridBlock(config, i, spec, self.pe, self.window_size) for i, spec in enumerate(self.specs)]
        )
        self.norm = RMSNorm(normalized_shape=config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.embed.weight

    def init_layer_state(self, layer_idx: int, batch_size: int, device, dtype):
        if 0 <= layer_idx < len(self.layers):
            init_fn = getattr(self.layers[layer_idx], "init_state", None)
            if callable(init_fn):
                return init_fn(batch_size, device, dtype)
        return None

    def forward(
        self,
        tokens: torch.Tensor,
        kv_cache: dict | None = None,
        position_ids: torch.Tensor | None = None,
        loop_count: int | None = None,
    ) -> torch.Tensor:
        x = self.embed(tokens)
        for i, layer in enumerate(self.layers):
            if kv_cache is None:
                layer_kv = None
            elif isinstance(kv_cache, dict):
                layer_kv = kv_cache.get(i)
            else:
                layer_kv = kv_cache[i] if i < len(kv_cache) else None
            x = layer(x, kv_cache=layer_kv, position_ids=position_ids)
        x = self.norm(x)
        return self.lm_head(x)


# ENDANCHOR: HybridModel


ARCHITECTURE.register(
    "tiny-hybrid",
    SupportedArchitecture(
        name="tiny-hybrid",
        model_cls=HybridModel,
        hf_repo=None,
        default_config=dict(
            model_type="tiny-hybrid",
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4,
            d_ff=64,
            vocab_size=128,
            max_seq_len=64,
            norm_eps=1e-5,
            rope_theta=10000.0,
            window_size=2,
            pe_type="rope",
            feed_forward_type="gated",
            layer_types=("full_attention", "sliding_attention", "linear_attention", "mlp"),
        ),
    ),
)

ARCHITECTURE.register(
    "tiny-hybrid-gdp",
    SupportedArchitecture(
        name="tiny-hybrid-gdp",
        model_cls=HybridModel,
        hf_repo=None,
        default_config=dict(
            model_type="tiny-hybrid-gdp",
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            n_layers=3,
            d_ff=64,
            vocab_size=128,
            max_seq_len=64,
            norm_eps=1e-5,
            rope_theta=10000.0,
            pe_type="rope",
            feed_forward_type="gated",
            linear_attention_type="gdp",
            layer_types=("full_attention", "linear_attention", "mlp"),
            gdp=GDPConfig(
                num_value_heads=4,
                value_head_dim=8,
                num_key_heads=2,
                key_head_dim=8,
                conv_kernel_dim=4,
                num_householder=3,
            ),
        ),
    ),
)
# ─── ENDSECTION: Hybrid Model ───────────────────────────
