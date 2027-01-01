# ─── SECTION: Safetensors Loader ────────────────────────
import json
from collections.abc import Callable

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from safetensors.torch import load_file

from snapmind.core.architecture import ARCHITECTURE
from snapmind.core.config import ModelConfig
from snapmind.core.registry import LOADER, RegistryError
from snapmind.loaders.base import WeightLoaderABC


def _load_safetensors_state_dict(repo_id: str, filename: str) -> dict:
    try:
        path = hf_hub_download(repo_id=repo_id, filename=filename)
        return load_file(path, device="cpu")
    except EntryNotFoundError:
        pass
    index_filename = filename.replace(".safetensors", ".safetensors.index.json")
    index_path = hf_hub_download(repo_id=repo_id, filename=index_filename)
    with open(index_path) as f:
        index = json.load(f)
    weight_map = index.get("weight_map", {})
    shard_paths: dict[str, str] = {}
    for shard in set(weight_map.values()):
        shard_paths[shard] = hf_hub_download(repo_id=repo_id, filename=shard)
    state_dict = {}
    for shard, local_path in shard_paths.items():
        shard_dict = load_file(local_path, device="cpu")
        state_dict.update(shard_dict)
    return state_dict


_REMAP_FN: dict[str, Callable] = {}


def _register_remap(name: str) -> Callable:
    def wrapper(fn: Callable) -> Callable:
        _REMAP_FN[name] = fn
        return fn

    return wrapper


@_register_remap("gpt2")
def _remap_gpt2(state_dict: dict, model: nn.Module, config: ModelConfig) -> dict:
    mapping = {
        "wte.weight": "embed.weight",
        "ln_f.weight": "ln_f.weight",
        "ln_f.bias": "ln_f.bias",
    }
    block_map = {
        "ln_1": ("ln1", False),
        "ln_2": ("ln2", False),
        "attn.c_proj": ("self_attn.out_proj", True),
        "mlp.c_fc": ("feed_forward.gate_proj", True),
        "mlp.c_proj": ("feed_forward.down_proj", True),
    }
    new_state = {}
    for hf_key, local_key in mapping.items():
        if hf_key in state_dict:
            new_state[local_key] = state_dict[hf_key]

    for i in range(config.n_layers):
        for hf_part, (local_part, is_conv1d) in block_map.items():
            hf_key = f"h.{i}.{hf_part}.weight"
            local_key = f"layers.{i}.{local_part}.weight"
            if hf_key in state_dict:
                t = state_dict[hf_key]
                if is_conv1d:
                    t = t.t()
                new_state[local_key] = t
            hf_bias = f"h.{i}.{hf_part}.bias"
            local_bias = f"layers.{i}.{local_part}.bias"
            if hf_bias in state_dict:
                new_state[local_bias] = state_dict[hf_bias]

        c_attn_w = f"h.{i}.attn.c_attn.weight"
        c_attn_b = f"h.{i}.attn.c_attn.bias"
        if c_attn_w in state_dict:
            combined_w = state_dict[c_attn_w].t()
            d = config.d_model
            new_state[f"layers.{i}.self_attn.q_proj.weight"] = combined_w[:d]
            new_state[f"layers.{i}.self_attn.k_proj.weight"] = combined_w[d : 2 * d]
            new_state[f"layers.{i}.self_attn.v_proj.weight"] = combined_w[2 * d :]
            if c_attn_b in state_dict:
                b = state_dict[c_attn_b]
                new_state[f"layers.{i}.self_attn.q_proj.bias"] = b[:d]
                new_state[f"layers.{i}.self_attn.k_proj.bias"] = b[d : 2 * d]
                new_state[f"layers.{i}.self_attn.v_proj.bias"] = b[2 * d :]

    if "wpe.weight" in state_dict and hasattr(model, "pe") and hasattr(model.pe, "pe"):
        new_state["pe.pe.weight"] = state_dict["wpe.weight"]

    return new_state


@_register_remap("tinyllama")
def _remap_llama(state_dict: dict, model: nn.Module, config: ModelConfig) -> dict:
    new_state = {}
    top = {
        "model.embed_tokens.weight": "embed.weight",
        "model.norm.weight": "norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for hf_key, local_key in top.items():
        if hf_key in state_dict:
            new_state[local_key] = state_dict[hf_key]

    hf_to_local = {
        "self_attn.q_proj": "self_attn.q_proj",
        "self_attn.k_proj": "self_attn.k_proj",
        "self_attn.v_proj": "self_attn.v_proj",
        "self_attn.o_proj": "self_attn.out_proj",
        "input_layernorm": "input_layernorm",
        "post_attention_layernorm": "post_attention_layernorm",
        "mlp.gate_proj": "mlp.gate_proj",
        "mlp.up_proj": "mlp.up_proj",
        "mlp.down_proj": "mlp.down_proj",
    }
    for i in range(config.n_layers):
        for hf_name, local_name in hf_to_local.items():
            key = f"model.layers.{i}.{hf_name}.weight"
            if key in state_dict:
                new_state[f"layers.{i}.{local_name}.weight"] = state_dict[key]

    return new_state


@_register_remap("mistral")
def _remap_mistral(state_dict: dict, model: nn.Module, config: ModelConfig) -> dict:
    return _remap_llama(state_dict, model, config)


@_register_remap("dory2")
def _remap_dory2(state_dict: dict, model: nn.Module, config: ModelConfig) -> dict:
    new_state: dict = {}
    for key, tensor in state_dict.items():
        if key == "model.embed_tokens.weight":
            new_state["embed.weight"] = tensor
        elif key.startswith("model.layers."):
            new_state[key[len("model.") :]] = tensor
        elif key.startswith("model.loop_conditioner."):
            new_state[key[len("model.") :]] = tensor
        elif key.startswith("model.loop_seam."):
            new_state[key[len("model.") :]] = tensor
        elif key.startswith("model.state_update."):
            new_state[key[len("model.") :]] = tensor
        elif key == "model.norm_f.weight":
            new_state["norm_f.weight"] = tensor
        elif key.startswith("lm_head."):
            new_state[key] = tensor
        else:
            new_state[key] = tensor
    return new_state


@_register_remap("olmoe")
def _remap_olmoe(state_dict: dict, model: nn.Module, config: ModelConfig) -> dict:
    new_state: dict = {}
    top = {
        "model.embed_tokens.weight": "embed.weight",
        "model.norm.weight": "norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for hf_key, local_key in top.items():
        if hf_key in state_dict:
            new_state[local_key] = state_dict[hf_key]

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
    n_experts = config.moe.n_experts
    for i in range(config.n_layers):
        for hf_name, local_name in layer_map.items():
            hf_key = f"model.layers.{i}.{hf_name}.weight"
            if hf_key in state_dict:
                new_state[f"layers.{i}.{local_name}.weight"] = state_dict[hf_key]
        gate_key = f"model.layers.{i}.mlp.gate.weight"
        if gate_key in state_dict:
            new_state[f"layers.{i}.mlp.router.gate.weight"] = state_dict[gate_key]
        for local_name in ("gate_proj", "up_proj", "down_proj"):
            parts = []
            for j in range(n_experts):
                key = f"model.layers.{i}.mlp.experts.{j}.{local_name}.weight"
                if key in state_dict:
                    parts.append(state_dict[key])
            if len(parts) == n_experts:
                new_state[f"layers.{i}.mlp.experts.{local_name}"] = torch.stack(parts, dim=0)
            elif parts:
                raise ValueError(
                    f"olmoe checkpoint has {len(parts)}/{n_experts} experts for "
                    f"layer {i} {local_name}; expected all or none"
                )
    return new_state


@_register_remap("ministral-3-3b")
def _remap_ministral3(state_dict: dict, model: nn.Module, config: ModelConfig) -> dict:
    new_state: dict = {
        "embed.weight": state_dict["tok_embeddings.weight"],
        "norm.weight": state_dict["norm.weight"],
    }
    hf_to_local = {
        "attention.wq": "self_attn.q_proj",
        "attention.wk": "self_attn.k_proj",
        "attention.wv": "self_attn.v_proj",
        "attention.wo": "self_attn.out_proj",
        "attention_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm",
        "feed_forward.w1": "mlp.gate_proj",
        "feed_forward.w2": "mlp.down_proj",
        "feed_forward.w3": "mlp.up_proj",
    }
    for i in range(config.n_layers):
        for hf_part, local_part in hf_to_local.items():
            key = f"layers.{i}.{hf_part}.weight"
            if key in state_dict:
                new_state[f"layers.{i}.{local_part}.weight"] = state_dict[key]
    return new_state


# ANCHOR: SafetensorsLoader
@LOADER.register("safetensors")
class SafetensorsLoader(WeightLoaderABC):
    def load(self, path: str | None, model: nn.Module, config: ModelConfig) -> dict:
        arch = ARCHITECTURE.get(config.model_type)
        if arch.hf_repo is None:
            return {"missing": [], "unexpected": [], "path": None}

        remap_fn = _REMAP_FN.get(config.model_type)
        if remap_fn is None:
            raise RegistryError(f"unknown model_type '{config.model_type}' — no weight remap function")

        repo_id: str = arch.hf_repo
        filename: str = arch.hf_filename
        if path is not None:
            state_dict = load_file(path, device="cpu")
        else:
            state_dict = _load_safetensors_state_dict(repo_id, filename)
        mapped = remap_fn(state_dict, model, config)
        missing, unexpected = model.load_state_dict(mapped, strict=False)
        return {"missing": missing, "unexpected": unexpected, "path": path or repo_id}


# ENDANCHOR: SafetensorsLoader
# ─── ENDSECTION: Safetensors Loader ─────────────────────
