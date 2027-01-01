# ─── SECTION: Dory2 Looped Hybrid Model ─────────────────
"""Dory2.0-style looped hybrid decoder (NVIDIA Nemotron Labs Dory2.0).

One checkpoint serves per-request loop counts ``k``: an input block runs once,
a weight-shared recurrent block runs ``k`` times with adaptive-delta state
updates and loop conditioning, and an output block runs once with the final
conditioning vector.  Layers inside the blocks come from ``layer_types``:
``linear_attention`` (Gated DeltaProduct mixer), ``full_attention`` (NoPE GQA),
or ``mlp`` (squared-ReLU MLP).

Weight names follow the released checkpoint contract
(``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16``): ``model.layers.{i}.norm``,
``model.layers.{i}.mixer.*``, ``model.layers.{i}.loop_conditioning.*``,
``model.loop_conditioner.mlp.*``, ``model.loop_seam.*``,
``model.state_update.*``, ``model.norm_f``, ``embed_tokens``, ``lm_head``.
"""

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from snapmind.core.architecture import ARCHITECTURE, SupportedArchitecture
from snapmind.core.config import GDPConfig, LayerSpec, ModelConfig, resolved_layer_types
from snapmind.layers.attention.sdpa import create_causal_mask, create_suffix_causal_mask
from snapmind.layers.recurrent.gdp import GatedDeltaProductMixer
from snapmind.layers.state import StatefulLayerABC
from snapmind.models.base import BaseModelABC


# ANCHOR: Dory2 RMSNorm
class Dory2RMSNorm(nn.Module):
    """RMSNorm in FP32, cast back to the input dtype, then weight-scaled."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight.to(x.dtype)


# ENDANCHOR: Dory2 RMSNorm


# ANCHOR: Dory2 squared-ReLU MLP
class Dory2MLP(nn.Module):
    """``down_proj(relu(up_proj(x))^2)`` (Dory2's ``hidden_act: relu2``)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


# ENDANCHOR: Dory2 squared-ReLU MLP


# ANCHOR: Dory2 NoPE attention
class Dory2Attention(nn.Module):
    """Grouped-query causal attention without positional embedding.

    Supports last-loop KV caching: with *write_start* given, the current chunk's
    keys/values overwrite that position range instead of appending (used by the
    shared recurrent block across loops).  With ``write_start=None`` keys/values
    append at the end of the cache (input/output blocks).
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: dict | None = None,
        mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        write_start: int | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            cached_k = kv_cache.get("k")
            cached_v = kv_cache.get("v")
            if cached_k is None:
                full_k, full_v = k, v
            else:
                if cached_v is None:
                    raise ValueError("Dory2 KV cache has keys but no values")
                cached_len = int(cached_k.shape[-2])
                if write_start is None or write_start == cached_len:
                    full_k = torch.cat([cached_k, k.to(cached_k.dtype)], dim=-2)
                    full_v = torch.cat([cached_v, v.to(cached_v.dtype)], dim=-2)
                elif write_start + seq_len <= cached_len:
                    full_k = cached_k.clone()
                    full_v = cached_v.clone()
                    full_k[..., write_start : write_start + seq_len, :] = k.to(cached_k.dtype)
                    full_v[..., write_start : write_start + seq_len, :] = v.to(cached_v.dtype)
                else:
                    raise ValueError(
                        f"Dory2 KV write range [{write_start}, {write_start + seq_len}) "
                        f"outside cached length {cached_len}"
                    )
            kv_cache["k"], kv_cache["v"] = full_k, full_v
            k_all, v_all = full_k, full_v
        else:
            k_all, v_all = k, v

        if self.n_rep > 1:
            k_all = k_all.repeat_interleave(self.n_rep, dim=1)
            v_all = v_all.repeat_interleave(self.n_rep, dim=1)

        attn = torch.matmul(q, k_all.transpose(-2, -1)) * (self.head_dim**-0.5)
        if mask is not None:
            attn = attn + mask.to(attn.dtype)
        weights = F.softmax(attn, dim=-1)
        out = torch.matmul(weights.to(v_all.dtype), v_all)
        out = out.transpose(1, 2).reshape(batch, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


# ENDANCHOR: Dory2 NoPE attention


# ANCHOR: Dory2 loop conditioning module
class Dory2LoopConditioning(nn.Module):
    """Per-layer loop-conditioning modulation (Dory2 ``loop_conditioning.*``)."""

    def __init__(self, hidden: int, cond_dim: int, rank: int):
        super().__init__()
        self.gamma_head = nn.Linear(cond_dim, hidden)
        self.beta_head = nn.Linear(cond_dim, hidden)
        self.gate_head = nn.Linear(cond_dim, hidden)
        self.adapter_gate = nn.Linear(cond_dim, rank)
        self.down_proj = nn.Linear(hidden, rank, bias=False)
        self.up_proj = nn.Linear(rank, hidden, bias=False)

    def forward(self, hidden: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = (1 + self.gamma_head(cond)) * hidden + self.beta_head(cond)
        adapter = self.adapter_gate(cond) * self.down_proj(hidden)
        hidden = hidden + self.up_proj(adapter)
        gate = 1 + self.gate_head(cond)
        return hidden, gate


# ENDANCHOR: Dory2 loop conditioning module


# ANCHOR: Dory2 loop conditioner
class Dory2LoopConditioner(nn.Module):
    """``c_i = MLP(concat[sinusoidal(tau_i), sinusoidal(budget)])``."""

    def __init__(self, cond_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.mlp(embedding)


# ENDANCHOR: Dory2 loop conditioner


# ANCHOR: Dory2 loop seam
class Dory2LoopSeam(nn.Module):
    """Entry modulation and exit gate for the recurrent block."""

    def __init__(self, hidden: int, cond_dim: int, eps: float):
        super().__init__()
        self.entry_norm = Dory2RMSNorm(hidden, eps)
        self.entry_gamma = nn.Linear(cond_dim, hidden)
        self.entry_beta = nn.Linear(cond_dim, hidden)
        self.exit_gate = nn.Linear(cond_dim, hidden)
        self.input_mix = nn.Linear(cond_dim, hidden)


# ENDANCHOR: Dory2 loop seam


# ANCHOR: Dory2 state update
class Dory2StateUpdate(nn.Module):
    """Adaptive-delta loop state update parameters (``model.state_update.*``)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.base_alpha_raw = nn.Parameter(torch.zeros(hidden))


# ENDANCHOR: Dory2 state update


def _sinusoidal(value: float, dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float64, device=device) / half)
    angles = value * freqs * 100.0
    return torch.cat([torch.cos(angles), torch.sin(angles)]).to(dtype)


# ANCHOR: Dory2Layer
class Dory2Layer(nn.Module):
    """One Dory2 layer: pre-norm + mixer (GDP / NoPE attention / MLP) + loop conditioning."""

    def __init__(self, config: ModelConfig, layer_idx: int, spec: LayerSpec):
        super().__init__()
        self.layer_idx = layer_idx
        self.spec = spec
        hidden = config.d_model
        self.norm = Dory2RMSNorm(hidden, config.norm_eps)
        if spec.attention == "linear_attention":
            gdp = config.gdp
            self.mixer: nn.Module = GatedDeltaProductMixer(
                hidden,
                num_value_heads=gdp.num_value_heads,
                value_head_dim=gdp.value_head_dim,
                num_key_heads=gdp.num_key_heads,
                key_head_dim=gdp.key_head_dim,
                conv_kernel_dim=gdp.conv_kernel_dim,
                num_householder=gdp.num_householder,
                rms_norm_eps=config.norm_eps,
            )
        elif spec.attention == "full_attention":
            head_dim = config.head_dim if config.head_dim is not None else hidden // config.n_heads
            n_kv_heads = config.n_kv_heads if config.n_kv_heads is not None else config.n_heads
            self.mixer = Dory2Attention(hidden, config.n_heads, n_kv_heads, head_dim)
        else:
            d_ff = config.d_ff if config.d_ff is not None else hidden * 4
            self.mixer = Dory2MLP(hidden, d_ff)
        self.loop_conditioning: Dory2LoopConditioning | None = None
        if layer_idx >= config.n_input_layers and config.loop_conditioning_hidden_size > 0:
            self.loop_conditioning = Dory2LoopConditioning(
                hidden, config.loop_conditioning_hidden_size, config.loop_adapter_rank
            )

    def init_mixer_state(self, batch_size: int, device, dtype):
        if isinstance(self.mixer, StatefulLayerABC):
            return self.mixer.init_state(batch_size, device, dtype)
        return None

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: dict | None = None,
        cond: torch.Tensor | None = None,
        past_len: int | None = None,
        write_start: int | None = None,
    ) -> torch.Tensor:
        hidden = self.norm(x)
        gate = None
        if self.loop_conditioning is not None and cond is not None:
            hidden, gate = self.loop_conditioning(hidden, cond)

        if isinstance(self.mixer, GatedDeltaProductMixer):
            out = self.mixer(hidden, layer_state=kv_cache)
        elif isinstance(self.mixer, Dory2Attention):
            cached_k = None if kv_cache is None else kv_cache.get("k")
            if past_len is None:
                past_len = 0 if cached_k is None else int(cached_k.shape[-2])
            seq_len = hidden.shape[1]
            if past_len == 0:
                mask = create_causal_mask(seq_len, hidden.device)
            else:
                mask = create_suffix_causal_mask(seq_len, past_len, hidden.device)
            out = self.mixer(hidden, kv_cache=kv_cache, mask=mask, write_start=write_start)
        else:
            out = self.mixer(hidden)
        return x + (out if gate is None else out * gate)


# ENDANCHOR: Dory2Layer


# ANCHOR: Dory2Model
class Dory2Model(BaseModelABC):
    """Looped hybrid Dory2 model with per-request loop count and last-loop KV."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.config = config
        if not config.layer_types:
            raise ValueError("dory2 requires explicit layer_types")
        self.specs = resolved_layer_types(config)
        if config.n_input_layers + config.n_recurrent_layers + config.n_output_layers != config.n_layers:
            raise ValueError(
                "n_input_layers + n_recurrent_layers + n_output_layers must equal n_layers"
            )
        if config.n_recurrent_layers <= 0:
            raise ValueError("n_recurrent_layers must be > 0")
        if config.loop_conditioning_hidden_size <= 0 or config.loop_conditioning_hidden_size % 2 != 0:
            raise ValueError("loop_conditioning_hidden_size must be a positive even number")
        if config.loop_adapter_rank <= 0:
            raise ValueError("loop_adapter_rank must be > 0")
        if config.recurrent_kv_cache_mode != "last_loop":
            raise NotImplementedError(
                f"recurrent_kv_cache_mode='{config.recurrent_kv_cache_mode}' is not implemented; "
                "use 'last_loop'"
            )
        self.max_loops = max(1, config.loop_conditioning_max_loops, config.n_recurrent_loops or 1)
        self.default_loop_count = min(
            self.max_loops, max(1, config.n_recurrent_loops or config.loop_conditioning_max_loops or 1)
        )
        self.n_layers = config.n_layers
        self.n_input_layers = config.n_input_layers
        self.n_recurrent_layers = config.n_recurrent_layers

        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [Dory2Layer(config, i, spec) for i, spec in enumerate(self.specs)]
        )
        self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.loop_seam = Dory2LoopSeam(config.d_model, config.loop_conditioning_hidden_size, config.norm_eps)
        self.state_update = Dory2StateUpdate(config.d_model)
        self.norm_f = Dory2RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.embed.weight

    def _is_recurrent(self, layer_idx: int) -> bool:
        return self.n_input_layers <= layer_idx < self.n_input_layers + self.n_recurrent_layers

    def init_layer_state(self, layer_idx: int, batch_size: int, device, dtype):
        layer: Any = self.layers[layer_idx]
        if not isinstance(layer.mixer, StatefulLayerABC):
            return None
        init_fn = getattr(layer, "init_mixer_state")
        if self._is_recurrent(layer_idx):
            return {"loops": [init_fn(batch_size, device, dtype) for _ in range(self.max_loops)]}
        return init_fn(batch_size, device, dtype)

    def _resolve_loop_count(self, loop_count: int | None) -> int:
        loops = self.default_loop_count if loop_count is None else int(loop_count)
        if not (1 <= loops <= self.max_loops):
            raise ValueError(f"loop_count must be in [1, {self.max_loops}]; got {loops}")
        return loops

    def _compute_conds(self, loops: int, dtype: torch.dtype, device: torch.device) -> list[torch.Tensor]:
        dim = self.config.loop_conditioning_hidden_size
        max_loops = max(1, self.config.loop_conditioning_max_loops, loops)
        budget = min(loops, max_loops) / max_loops
        conds = []
        for step in range(loops + 1):
            tau = min((step + 1) / loops, 1.0)
            embedding = torch.cat(
                [_sinusoidal(tau, dim, dtype, device), _sinusoidal(budget, dim, dtype, device)]
            )
            conds.append(self.loop_conditioner(embedding))
        return conds

    def _layer_kv(self, kv_cache: dict | None, layer_idx: int):
        if kv_cache is None:
            return None
        if isinstance(kv_cache, dict):
            return kv_cache.get(layer_idx)
        return kv_cache[layer_idx]

    def _run_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        kv_cache: dict | None,
        *,
        cond: torch.Tensor | None,
        past_len: int,
        write_start: int | None,
        loop_index: int | None,
    ) -> torch.Tensor:
        layer: Any = self.layers[layer_idx]
        layer_kv = self._layer_kv(kv_cache, layer_idx)
        if isinstance(layer.mixer, StatefulLayerABC):
            if self._is_recurrent(layer_idx) and loop_index is not None:
                if layer_kv is None:
                    return layer(
                        x, kv_cache=None, cond=cond, past_len=past_len, write_start=write_start
                    )
                payload = layer_kv.get("state")
                if not isinstance(payload, dict) or "loops" not in payload:
                    payload = {"loops": []}
                    layer_kv["state"] = payload
                loops_list = payload["loops"]
                while len(loops_list) <= loop_index:
                    loops_list.append(layer.init_mixer_state(x.shape[0], x.device, x.dtype))
                proxy = {"state": loops_list[loop_index]}
                out = layer(x, kv_cache=proxy, cond=cond, past_len=past_len, write_start=write_start)
                loops_list[loop_index] = proxy["state"]
                return out
            return layer(x, kv_cache=layer_kv, cond=cond, past_len=past_len, write_start=write_start)
        return layer(x, kv_cache=layer_kv, cond=cond, past_len=past_len, write_start=write_start)

    def forward(
        self,
        tokens: torch.Tensor,
        kv_cache: dict | None = None,
        position_ids: torch.Tensor | None = None,
        loop_count: int | None = None,
    ) -> torch.Tensor:
        loops = self._resolve_loop_count(loop_count)
        conds = self._compute_conds(loops, self.embed.weight.dtype, tokens.device)

        past_lens: dict[int, int] = {}
        if kv_cache is not None:
            for i, spec in enumerate(self.specs):
                if spec.attention != "full_attention":
                    continue
                layer_kv = self._layer_kv(kv_cache, i)
                k = layer_kv.get("k") if isinstance(layer_kv, dict) else None
                past_lens[i] = 0 if k is None else int(k.shape[-2])

        x = self.embed(tokens)
        for i in range(self.n_input_layers):
            x = self._run_layer(
                i,
                x,
                kv_cache,
                cond=None,
                past_len=past_lens.get(i, 0),
                write_start=None,
                loop_index=None,
            )
        input_h = x
        state = x
        seam = self.loop_seam
        for loop in range(loops):
            c_loop = conds[loop]
            loop_input = state + input_h
            x = loop_input
            if loop > 0:
                x = (
                    (1 + seam.entry_gamma(c_loop)) * seam.entry_norm(loop_input)
                    + seam.entry_beta(c_loop)
                    + seam.input_mix(c_loop) * input_h
                )
            for i in range(self.n_input_layers, self.n_input_layers + self.n_recurrent_layers):
                base = past_lens.get(i, 0)
                x = self._run_layer(
                    i,
                    x,
                    kv_cache,
                    cond=c_loop,
                    past_len=base,
                    write_start=base,
                    loop_index=loop,
                )
            step = torch.sigmoid(self.state_update.proj(loop_input))
            new_state = state + step * F.softplus(self.state_update.base_alpha_raw) * (x - state)
            exit_gate = (1.0 if loop == 0 else 0.0) + seam.exit_gate(c_loop)
            state = state + exit_gate * (new_state - state)
        x = state
        for i in range(self.n_input_layers + self.n_recurrent_layers, self.n_layers):
            x = self._run_layer(
                i,
                x,
                kv_cache,
                cond=conds[loops],
                past_len=past_lens.get(i, 0),
                write_start=None,
                loop_index=None,
            )
        x = self.norm_f(x)
        return self.lm_head(x)


# ENDANCHOR: Dory2Model


_DORY2_REAL_LAYER_TYPES = (
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
    "full_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
    "mlp", "linear_attention", "mlp",
)

ARCHITECTURE.register(
    "dory2",
    SupportedArchitecture(
        name="dory2",
        model_cls=Dory2Model,
        hf_repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        default_config=dict(
            model_type="dory2",
            d_model=3072,
            n_heads=24,
            n_kv_heads=8,
            head_dim=128,
            n_layers=52,
            d_ff=12288,
            vocab_size=131072,
            max_seq_len=262144,
            norm_eps=1e-5,
            tie_word_embeddings=False,
            layer_types=_DORY2_REAL_LAYER_TYPES,
            n_input_layers=14,
            n_recurrent_layers=24,
            n_output_layers=14,
            n_recurrent_loops=4,
            loop_conditioning_hidden_size=256,
            loop_conditioning_max_loops=4,
            loop_adapter_rank=256,
            loop_input_mixing=True,
            recurrent_kv_cache_mode="last_loop",
            linear_attention_type="gdp",
            gdp=GDPConfig(
                num_value_heads=96,
                value_head_dim=32,
                num_key_heads=8,
                key_head_dim=64,
                conv_kernel_dim=4,
                num_householder=3,
            ),
        ),
    ),
)

ARCHITECTURE.register(
    "tiny-dory2",
    SupportedArchitecture(
        name="tiny-dory2",
        model_cls=Dory2Model,
        hf_repo=None,
        default_config=dict(
            model_type="tiny-dory2",
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            n_layers=9,
            d_ff=48,
            vocab_size=64,
            max_seq_len=64,
            norm_eps=1e-5,
            tie_word_embeddings=False,
            layer_types=("linear_attention", "full_attention", "mlp") * 3,
            n_input_layers=3,
            n_recurrent_layers=3,
            n_output_layers=3,
            n_recurrent_loops=3,
            loop_conditioning_hidden_size=16,
            loop_conditioning_max_loops=4,
            loop_adapter_rank=8,
            loop_input_mixing=True,
            recurrent_kv_cache_mode="last_loop",
            linear_attention_type="gdp",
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
# ─── ENDSECTION: Dory2 Looped Hybrid Model ──────────────
