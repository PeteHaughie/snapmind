import math

import pytest
import torch
import torch.nn.functional as F

import snapmind.models.dory2  # noqa: F401
from snapmind.core.architecture import ARCHITECTURE
from snapmind.core.config import ModelConfig
from snapmind.models.dory2 import Dory2Model


def _tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    arch = ARCHITECTURE.get("tiny-dory2")
    cfg = ModelConfig(**arch.default_config)
    return Dory2Model(cfg), cfg


def _sin(value, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float64) / half)
    angles = value * freqs * 100.0
    return torch.cat([torch.cos(angles), torch.sin(angles)]).float()


def _reference_forward(model: Dory2Model, ids: torch.Tensor, loops: int) -> torch.Tensor:
    """Functional transcription of the Dory2 forward equations using model weights."""
    cfg = model.config
    dim = cfg.loop_conditioning_hidden_size
    max_loops = max(cfg.loop_conditioning_max_loops, loops)
    budget = min(loops, max_loops) / max_loops
    conds = []
    for step in range(loops + 1):
        tau = min((step + 1) / loops, 1.0)
        emb = torch.cat([_sin(tau, dim), _sin(budget, dim)])
        hidden = F.silu(F.linear(emb, model.loop_conditioner.mlp[0].weight, model.loop_conditioner.mlp[0].bias))
        conds.append(F.linear(hidden, model.loop_conditioner.mlp[2].weight, model.loop_conditioner.mlp[2].bias))

    def attention(layer, h):
        m = layer.mixer
        batch, seq, _ = h.shape
        q = m.q_proj(h).view(batch, seq, m.n_heads, m.head_dim).transpose(1, 2)
        k = m.k_proj(h).view(batch, seq, m.n_kv_heads, m.head_dim).transpose(1, 2)
        v = m.v_proj(h).view(batch, seq, m.n_kv_heads, m.head_dim).transpose(1, 2)
        if m.n_rep > 1:
            k = k.repeat_interleave(m.n_rep, dim=1)
            v = v.repeat_interleave(m.n_rep, dim=1)
        scores = q @ k.transpose(-2, -1) * (m.head_dim**-0.5)
        mask = torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
        weights = torch.softmax(scores + mask, dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(batch, seq, m.n_heads * m.head_dim)
        return m.o_proj(out)

    def layer_forward(idx, x, cond):
        layer = model.layers[idx]
        h = layer.norm(x)
        gate = None
        lc = layer.loop_conditioning
        if lc is not None and cond is not None:
            h = (1 + F.linear(cond, lc.gamma_head.weight, lc.gamma_head.bias)) * h
            h = h + F.linear(cond, lc.beta_head.weight, lc.beta_head.bias)
            adapter = F.linear(cond, lc.adapter_gate.weight, lc.adapter_gate.bias) * (
                h @ lc.down_proj.weight.T
            )
            h = h + adapter @ lc.up_proj.weight.T
            gate = 1 + F.linear(cond, lc.gate_head.weight, lc.gate_head.bias)
        if layer.spec.attention == "linear_attention":
            out = layer.mixer(h)
        elif layer.spec.attention == "full_attention":
            out = attention(layer, h)
        else:
            out = layer.mixer(h)
        return x + (out if gate is None else out * gate)

    x = model.embed(ids)
    for i in range(cfg.n_input_layers):
        x = layer_forward(i, x, None)
    input_h = x
    state = x
    seam = model.loop_seam
    for loop in range(loops):
        c_loop = conds[loop]
        loop_input = state + input_h
        x = loop_input
        if loop > 0:
            normed = loop_input.float() * torch.rsqrt(
                loop_input.float().square().mean(-1, keepdim=True) + cfg.norm_eps
            )
            normed = normed.to(loop_input.dtype) * seam.entry_norm.weight.to(loop_input.dtype)
            x = (
                (1 + F.linear(c_loop, seam.entry_gamma.weight, seam.entry_gamma.bias)) * normed
                + F.linear(c_loop, seam.entry_beta.weight, seam.entry_beta.bias)
                + F.linear(c_loop, seam.input_mix.weight, seam.input_mix.bias) * input_h
            )
        for i in range(cfg.n_input_layers, cfg.n_input_layers + cfg.n_recurrent_layers):
            x = layer_forward(i, x, c_loop)
        step = torch.sigmoid(
            F.linear(loop_input, model.state_update.proj.weight, model.state_update.proj.bias)
        )
        new_state = state + step * F.softplus(model.state_update.base_alpha_raw) * (x - state)
        exit_gate = (1.0 if loop == 0 else 0.0) + F.linear(
            c_loop, seam.exit_gate.weight, seam.exit_gate.bias
        )
        state = state + exit_gate * (new_state - state)
    x = state
    for i in range(cfg.n_input_layers + cfg.n_recurrent_layers, cfg.n_layers):
        x = layer_forward(i, x, conds[loops])
    xf = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + cfg.norm_eps)
    x = xf.to(x.dtype) * model.norm_f.weight.to(x.dtype)
    return model.lm_head(x)


def _make_engine_kv(model, max_seq_len=32):
    from snapmind.engine.layer_cache import init_layer_cache_entries
    from snapmind.kv_cache.naive import NaiveKVCache

    cfg = model.config
    cache = NaiveKVCache(
        max_seq_len=max_seq_len,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        head_dim=cfg.head_dim,
    )
    return cache, init_layer_cache_entries(model, cache.layer_dicts())


class TestDory2Model:
    def test_architectures_registered(self):
        assert "dory2" in ARCHITECTURE
        assert "tiny-dory2" in ARCHITECTURE
        real = ARCHITECTURE.get("dory2").default_config
        assert real["n_layers"] == 52
        assert len(real["layer_types"]) == 52
        assert real["layer_types"].count("full_attention") == 6
        assert real["n_input_layers"] == 14
        assert real["n_recurrent_layers"] == 24
        assert real["n_output_layers"] == 14
        assert real["gdp"].num_value_heads == 96

    def test_forward_matches_reference_for_loop_counts(self):
        model, _ = _tiny_model(1)
        model.eval()
        tokens = torch.randint(0, 64, (1, 5))
        with torch.no_grad():
            for loops in (1, 2, 3, 4):
                out = model(tokens, loop_count=loops)
                ref = _reference_forward(model, tokens, loops)
                assert torch.allclose(out, ref, atol=1e-4), loops

    def test_default_loop_count_used(self):
        model, _ = _tiny_model(2)
        model.eval()
        tokens = torch.randint(0, 64, (1, 3))
        with torch.no_grad():
            assert torch.allclose(
                model(tokens), model(tokens, loop_count=model.default_loop_count), atol=1e-6
            )

    def test_loop_count_validation(self):
        model, _ = _tiny_model(3)
        tokens = torch.randint(0, 64, (1, 2))
        with pytest.raises(ValueError, match="loop_count"):
            model(tokens, loop_count=0)
        with pytest.raises(ValueError, match="loop_count"):
            model(tokens, loop_count=model.max_loops + 1)

    def test_different_loop_counts_change_logits(self):
        model, _ = _tiny_model(4)
        model.eval()
        tokens = torch.randint(0, 64, (1, 4))
        with torch.no_grad():
            a = model(tokens, loop_count=1)
            b = model(tokens, loop_count=3)
        assert not torch.allclose(a, b, atol=1e-6)

    def test_prefill_matches_full_forward_all_loop_counts(self):
        model, _ = _tiny_model(5)
        model.eval()
        tokens = torch.randint(0, 64, (1, 5))
        for loops in (1, 2, 3):
            with torch.no_grad():
                full = model(tokens, loop_count=loops)
                cache, kv = _make_engine_kv(model)
                prefilled = model(tokens, kv_cache=kv, loop_count=loops)
            assert torch.allclose(prefilled, full, atol=1e-4), loops

    def test_cached_decode_matches_full_forward_single_loop(self):
        model, _ = _tiny_model(6)
        model.eval()
        tokens = torch.randint(0, 64, (1, 6))
        with torch.no_grad():
            full = model(tokens, loop_count=1)
            cache, kv = _make_engine_kv(model)
            prefill = model(tokens[:, :3], kv_cache=kv, loop_count=1)
            decoded = [
                model(tokens[:, pos : pos + 1], kv_cache=kv, position_ids=torch.tensor([pos]), loop_count=1)
                for pos in range(3, 6)
            ]
        assert torch.allclose(prefill, full[:, :3, :], atol=1e-4)
        for i, pos in enumerate(range(3, 6)):
            assert torch.allclose(decoded[i], full[:, pos : pos + 1, :], atol=1e-4)

    def test_multi_loop_decode_runs_and_is_deterministic(self):
        model, _ = _tiny_model(7)
        model.eval()
        tokens = torch.randint(0, 64, (1, 5))

        def run():
            cache, kv = _make_engine_kv(model)
            with torch.no_grad():
                out = model(tokens[:, :2], kv_cache=kv, loop_count=3)
                logits = model(tokens[:, 2:3], kv_cache=kv, position_ids=torch.tensor([2]), loop_count=3)
            return out, logits, kv

        a_out, a_logits, kv = run()
        b_out, b_logits, _ = run()
        assert torch.isfinite(a_logits).all()
        assert torch.allclose(a_out, b_out, atol=1e-6)
        assert torch.allclose(a_logits, b_logits, atol=1e-6)

    def test_last_loop_kv_length_independent_of_loops(self):
        model, _ = _tiny_model(8)
        model.eval()
        tokens = torch.randint(0, 64, (1, 4))
        lengths = {}
        for loops in (1, 2, 3):
            cache, kv = _make_engine_kv(model)
            with torch.no_grad():
                model(tokens, kv_cache=kv, loop_count=loops)
            lengths[loops] = {
                i: int(kv[i]["k"].shape[-2])
                for i in range(model.config.n_layers)
                if isinstance(kv[i], dict) and kv[i].get("k") is not None
            }
        assert lengths[1] == lengths[2] == lengths[3]
        assert all(length == 4 for length in lengths[1].values())
        # Full-attention layers only: input, recurrent, output.
        assert set(lengths[1]) == {1, 4, 7}

    def test_per_loop_gdp_state_initialized_and_updated(self):
        model, _ = _tiny_model(9)
        model.eval()
        cache, kv = _make_engine_kv(model)
        # Layer 3 is the recurrent GDP layer (3 -> 4 full -> 5 mlp).
        assert model.layers[3].spec.attention == "linear_attention"
        payload = kv[3]["state"]
        assert "loops" in payload
        assert len(payload["loops"]) == model.max_loops
        before = payload["loops"][0]["recurrent"].clone()
        with torch.no_grad():
            model(torch.randint(0, 64, (1, 2)), kv_cache=kv, loop_count=2)
        assert not torch.equal(kv[3]["state"]["loops"][0]["recurrent"], before)
        assert kv[3]["state"]["loops"][2]["recurrent"].abs().sum() == 0

    def test_naive_snapshot_restores_looped_state(self):
        model, _ = _tiny_model(10)
        model.eval()
        cache, kv = _make_engine_kv(model)
        tokens = torch.randint(0, 64, (1, 5))
        with torch.no_grad():
            model(tokens[:, :3], kv_cache=kv, loop_count=2)
            snap = cache.snapshot()
            saved_gdp = kv[3]["state"]["loops"][0]["recurrent"].clone()
            a = model(tokens[:, 3:4], kv_cache=kv, position_ids=torch.tensor([3]), loop_count=2)
            assert not torch.equal(kv[3]["state"]["loops"][0]["recurrent"], saved_gdp)
            cache.restore(snap)
            kv = cache.layer_dicts()
            assert torch.equal(kv[3]["state"]["loops"][0]["recurrent"], saved_gdp)
            b = model(tokens[:, 3:4], kv_cache=kv, position_ids=torch.tensor([3]), loop_count=2)
        assert torch.allclose(a, b, atol=1e-6)

    def test_squared_relu_mlp(self):
        model, _ = _tiny_model(11)
        layer = model.layers[2]  # mlp layer in input block
        x = torch.randn(2, 3, 32)
        with torch.no_grad():
            out = layer.mixer(x)
            expected = layer.mixer.down_proj(F.relu(layer.mixer.up_proj(x)).square())
        assert torch.allclose(out, expected, atol=1e-6)

    def test_invalid_config_raises(self):
        cfg = ModelConfig(**ARCHITECTURE.get("tiny-dory2").default_config)
        bad = ModelConfig.from_dict({**cfg.to_dict(), "n_output_layers": 4})
        with pytest.raises(ValueError):
            Dory2Model(bad)
        bad_mode = ModelConfig.from_dict({**cfg.to_dict(), "recurrent_kv_cache_mode": "per_loop"})
        with pytest.raises(NotImplementedError):
            Dory2Model(bad_mode)
        no_layers = ModelConfig.from_dict({**cfg.to_dict(), "layer_types": ()})
        with pytest.raises(ValueError):
            Dory2Model(no_layers)


class TestDory2LoopConditioning:
    def test_zero_conditioning_heads_are_identity(self):
        from snapmind.models.dory2 import Dory2LoopConditioning

        cond = Dory2LoopConditioning(hidden=16, cond_dim=8, rank=4)
        for param in cond.parameters():
            torch.nn.init.zeros_(param)
        hidden = torch.randn(2, 3, 16)
        c = torch.randn(8)
        out, gate = cond(hidden, c)
        assert torch.allclose(out, hidden)
        assert torch.allclose(gate, torch.ones_like(gate))

    def test_conditioning_module_changes_output_with_weights(self):
        torch.manual_seed(12)
        from snapmind.models.dory2 import Dory2LoopConditioning

        cond = Dory2LoopConditioning(hidden=16, cond_dim=8, rank=4)
        hidden = torch.randn(2, 3, 16)
        out, gate = cond(hidden, torch.randn(8))
        assert out.shape == hidden.shape
        assert gate.shape == (16,)
        assert (out * gate).shape == hidden.shape
        assert not torch.allclose(out, hidden)


class TestDory2Planning:
    def test_state_bytes_count_loop_states(self):
        from snapmind.core.planning import kv_cache_bytes, plan_memory

        arch = ARCHITECTURE.get("tiny-dory2")
        cfg = ModelConfig(**arch.default_config)
        # Full attention layers 1 (input), 4 (recurrent), 7 (output).
        assert kv_cache_bytes(cfg, 8, dtype="float32") == 2 * 3 * 2 * 8 * 8 * 4
        plan = plan_memory(arch, seq_len=8, dtype="float32")
        # GDP state per layer = 736 elements: input(1) + output(1) + recurrent loops(4).
        assert plan.state_bytes == 736 * 6 * 4
        assert plan.total_bytes == plan.weights_bytes + plan.kv_cache_bytes + plan.state_bytes


class TestDory2LoaderAndSpeculator:
    def _hf_state_from_local(self, local):
        hf = {}
        for key, tensor in local.items():
            if key == "embed.weight":
                hf["model.embed_tokens.weight"] = tensor
            elif key == "norm_f.weight":
                hf["model.norm_f.weight"] = tensor
            elif key.startswith("lm_head."):
                hf[key] = tensor
            elif key.startswith(("layers.", "loop_conditioner.", "loop_seam.", "state_update.")):
                hf["model." + key] = tensor
            else:
                hf[key] = tensor
        return hf

    def test_loader_remap_round_trip(self):
        import tempfile

        from safetensors.torch import save_file

        from snapmind.loaders.safetensors import SafetensorsLoader

        model, cfg = _tiny_model(13)
        cfg.model_type = "dory2"
        local = model.state_dict()
        hf = self._hf_state_from_local(local)
        fresh = Dory2Model(cfg)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(hf, f.name)
            result = SafetensorsLoader().load(f.name, fresh, cfg)
        assert result["missing"] == []
        assert result["unexpected"] == []
        for name, tensor in fresh.state_dict().items():
            assert torch.equal(tensor, local[name]), name

    def test_loop_speculator_proposes_greedy_tokens(self):
        from snapmind.engine.speculative import LoopSpeculator

        model, _ = _tiny_model(14)
        model.eval()
        spec = LoopSpeculator(model, draft_loops=1)
        context = [1, 2, 3]
        drafts = spec.propose(context, 3)
        assert len(drafts) == 3
        # Plain greedy decode at draft_loops=1 should produce the same tokens.
        cache, kv = _make_engine_kv(model)
        with torch.no_grad():
            logits = model(torch.tensor([context]), kv_cache=kv, loop_count=1)
            expected = []
            pos = len(context)
            for i in range(3):
                tok = int(logits[0, -1, :].argmax().item())
                expected.append(tok)
                if i < 2:
                    logits = model(
                        torch.tensor([[tok]]),
                        kv_cache=kv,
                        position_ids=torch.tensor([pos]),
                        loop_count=1,
                    )
                    pos += 1
        assert drafts == expected

    def test_speculative_generation_matches_baseline_single_loop(self):
        import asyncio

        from snapmind.engine.generate import GenerateEngine
        from snapmind.engine.speculative import LoopSpeculator
        from snapmind.sampling.greedy import GreedySampler

        class StubTokenizer:
            eos_token_id = -1

            def encode(self, text):
                return [1, 2, 3, 4]

            def decode(self, ids):
                return f"<{ids[0]}>"

        model, _ = _tiny_model(15)
        tok = StubTokenizer()
        baseline = GenerateEngine(model, tok, GreedySampler(), eos_token_id=-1)
        speculative = GenerateEngine(
            model,
            tok,
            GreedySampler(),
            eos_token_id=-1,
            speculator=LoopSpeculator(model, draft_loops=1),
            speculative_tokens=2,
        )

        async def run(engine):
            return [t async for t in engine.generate("hi", max_tokens=5, temperature=0.0, loop_count=1)]

        assert asyncio.run(run(baseline)) == asyncio.run(run(speculative))

    def test_engine_generate_accepts_loop_count(self):
        import asyncio

        from snapmind.engine.generate import GenerateEngine
        from snapmind.sampling.greedy import GreedySampler

        class StubTokenizer:
            eos_token_id = -1

            def encode(self, text):
                return [1, 2, 3]

            def decode(self, ids):
                return f"<{ids[0]}>"

        model, _ = _tiny_model(16)
        engine = GenerateEngine(model, StubTokenizer(), GreedySampler(), eos_token_id=-1)

        async def run(loops):
            return [t async for t in engine.generate("hi", max_tokens=3, temperature=0.0, loop_count=loops)]

        one = asyncio.run(run(1))
        three = asyncio.run(run(3))
        assert len(one) == 3 and len(three) == 3
