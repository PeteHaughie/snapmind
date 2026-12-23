import pytest
import torch

from snapmind.core.config import JITDrafterConfig, ModelConfig
from snapmind.layers.attention.sdpa import create_suffix_causal_mask
from snapmind.models.gpt2 import GPT2Model
from snapmind.models.llama import LlamaModel
from snapmind.speculative.engine import (
    draft_chain,
    forward_with_hidden,
    speculative_generate_tokens,
    speculative_verify,
    trim_kv_cache,
)
from snapmind.speculative.kernel_ridge import JITDrafter


def make_tiny_gpt2(vocab=64, d_model=32, layers=2):
    torch.manual_seed(0)
    cfg = ModelConfig(
        model_type="gpt2",
        d_model=d_model,
        n_heads=4,
        n_kv_heads=4,
        n_layers=layers,
        d_ff=64,
        vocab_size=vocab,
        max_seq_len=128,
        norm_eps=1e-5,
        attention_type="sdpa",
        pe_type="learned",
        norm_type="layernorm",
        activation_type="gelu",
        kv_cache_type="naive",
    )
    return GPT2Model(cfg).eval(), cfg


def make_tiny_llama(vocab=64, d_model=32, layers=2):
    torch.manual_seed(1)
    cfg = ModelConfig(
        model_type="llama",
        d_model=d_model,
        n_heads=4,
        n_kv_heads=2,
        n_layers=layers,
        d_ff=64,
        vocab_size=vocab,
        max_seq_len=128,
        norm_eps=1e-5,
        attention_type="gqa",
        pe_type="rope",
        norm_type="rmsnorm",
        activation_type="silu",
        kv_cache_type="naive",
    )
    return LlamaModel(cfg).eval(), cfg


def greedy_sequential(model, prompt, max_new):
    device = next(model.parameters()).device
    kv = {i: {"k": None, "v": None} for i in range(model.config.n_layers)}
    inp = torch.tensor([prompt], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(inp, kv_cache=kv)
    tok = int(logits[0, -1].argmax())
    out = []
    seq_len = len(prompt)
    for _ in range(max_new):
        out.append(tok)
        if len(out) >= max_new:
            break
        with torch.no_grad():
            logits = model(
                torch.tensor([[tok]], dtype=torch.long, device=device),
                kv_cache=kv,
                position_ids=torch.tensor([[seq_len]], dtype=torch.long, device=device),
            )
        seq_len += 1
        tok = int(logits[0, -1].argmax())
    return out


class TestSuffixMask:
    def test_suffix_mask_shape_and_values(self):
        mask = create_suffix_causal_mask(seq_len=3, cached_len=2)
        assert mask.shape == (3, 5)
        # query 0 (global pos 2) attends keys 0..2
        assert (mask[0, :3] == 0).all()
        assert torch.isinf(mask[0, 3:]).all() and (mask[0, 3:] < 0).all()
        # query 1 (global pos 3) attends keys 0..3
        assert (mask[1, :4] == 0).all()
        assert (mask[1, 4:] < 0).all()
        # query 2 attends all 5
        assert (mask[2] == 0).all()

    def test_invalid_mask_args(self):
        # seq_len/ cached_len negative are nonsensical; shape still constructed; ensure empty sequence works
        mask = create_suffix_causal_mask(seq_len=0, cached_len=3)
        assert mask.shape == (0, 3)


class TestModelFeatureExtraction:
    @pytest.mark.parametrize("model_kind", ["gpt2", "llama"])
    def test_forward_with_hidden_matches_lm_head(self, model_kind):
        model, _ = make_tiny_gpt2() if model_kind == "gpt2" else make_tiny_llama()
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.no_grad():
            logits, hidden = forward_with_hidden(model, tokens)
        assert hidden.shape == (1, 4, model.config.d_model)
        assert logits.shape == (1, 4, model.config.vocab_size)
        assert torch.allclose(model.lm_head(hidden), logits, atol=1e-6)

    @pytest.mark.parametrize("model_kind", ["gpt2", "llama"])
    def test_multi_token_suffix_with_cache_matches_sequential(self, model_kind):
        model, _ = make_tiny_gpt2() if model_kind == "gpt2" else make_tiny_llama()
        device = next(model.parameters()).device
        prompt = [1, 2, 3, 4, 5]
        suffix = [6, 7, 8, 9]
        kv_batch = {i: {"k": None, "v": None} for i in range(model.config.n_layers)}
        kv_seq = {i: {"k": None, "v": None} for i in range(model.config.n_layers)}
        with torch.no_grad():
            model(torch.tensor([prompt], device=device), kv_cache=kv_batch)
            model(torch.tensor([prompt], device=device), kv_cache=kv_seq)
            pos = torch.arange(len(prompt), len(prompt) + len(suffix), device=device).unsqueeze(0)
            logits_batch = model(torch.tensor([suffix], device=device), kv_cache=kv_batch, position_ids=pos)
            logits_seq = []
            for i, tok in enumerate(suffix):
                p = torch.tensor([[len(prompt) + i]], device=device)
                out = model(torch.tensor([[tok]], device=device), kv_cache=kv_seq, position_ids=p)
                logits_seq.append(out[0, -1])
            logits_seq_t = torch.stack(logits_seq, dim=0).unsqueeze(0)
        assert torch.allclose(logits_batch, logits_seq_t, atol=1e-5)

    def test_trim_kv_cache(self):
        kv = {
            0: {"k": torch.randn(1, 2, 8, 4), "v": torch.randn(1, 2, 8, 4)},
            1: {"k": torch.randn(1, 2, 8, 4), "v": None},
        }
        trim_kv_cache(kv, 3)
        assert kv[0]["k"].shape[-2] == 3
        assert kv[0]["v"].shape[-2] == 3
        assert kv[1]["k"].shape[-2] == 3
        assert kv[1]["v"] is None
        with pytest.raises(ValueError):
            trim_kv_cache(kv, -1)

    def test_forward_with_hidden_requires_lm_head(self):
        class NoHead(torch.nn.Module):
            pass

        with pytest.raises(ValueError, match="lm_head"):
            forward_with_hidden(NoHead(), torch.tensor([[1]]))


class TestVerification:
    def test_greedy_verify_accepts_prefix_and_returns_correction(self):
        vocab = 5
        logits = torch.full((4, vocab), -10.0)
        # row 0 target argmax 2, row 1 target argmax 3, row 2 argmax 1, row 3 bonus argmax 4
        logits[0, 2] = 10
        logits[1, 3] = 10
        logits[2, 1] = 10
        logits[3, 4] = 10
        # drafts: [2, 3, 0] -> first two accepted, third rejected, corrected=1
        accepted, corrected = speculative_verify(logits, [2, 3, 0], [None, None, None], temperature=0.0)
        assert accepted == 2
        assert corrected == 1
        # all accepted -> bonus from row 3
        accepted, corrected = speculative_verify(logits, [2, 3, 1], [None, None, None], temperature=0.0)
        assert accepted == 3
        assert corrected == 4
        # first rejected -> corrected from row 0
        accepted, corrected = speculative_verify(logits, [4, 3, 1], [None, None, None], temperature=0.0)
        assert accepted == 0
        assert corrected == 2

    def test_greedy_verify_zero_drafts_returns_bonus(self):
        logits = torch.tensor([[0.0, 5.0, 0.0]])
        accepted, corrected = speculative_verify(logits, [], [], temperature=0.0)
        assert accepted == 0
        assert corrected == 1

    def test_verify_validation(self):
        with pytest.raises(ValueError):
            speculative_verify(torch.zeros(2, 3), [1, 2], [None, None], temperature=0.0)
        with pytest.raises(ValueError):
            speculative_verify(torch.zeros(2, 3), [1], [], temperature=0.0)
        with pytest.raises(ValueError):
            speculative_verify(torch.zeros(2, 3), [1], [None], temperature=1.0)

    def test_stochastic_speculative_sampling_preserves_target_distribution(self):
        torch.manual_seed(0)
        gen = torch.Generator().manual_seed(123)
        p = torch.tensor([0.65, 0.25, 0.10])
        q = torch.tensor([0.10, 0.60, 0.30])
        target_logits = torch.log(p).unsqueeze(0).repeat(2, 1)
        counts = torch.zeros(3)
        n = 2500
        for _ in range(n):
            draft = int(torch.multinomial(q, 1, generator=gen).item())
            accepted, corrected = speculative_verify(
                target_logits, [draft], [q], temperature=1.0, generator=gen
            )
            emitted = draft if accepted == 1 else corrected
            counts[emitted] += 1
        empirical = counts / n
        assert torch.allclose(empirical, p, atol=0.05)


class TestSpeculativeGeneration:
    def test_greedy_speculative_matches_sequential_on_gpt2(self):
        model, cfg = make_tiny_gpt2(vocab=64)
        prompt = [1, 2, 3, 4, 5, 6, 7]
        expected = greedy_sequential(model, prompt, 16)
        for gamma in (0, 1, 3, 6):
            drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=max(1, gamma)), device="cpu")
            out = speculative_generate_tokens(model, prompt, 16, drafter, temperature=0.0, max_draft_len=gamma)
            assert out == expected

    def test_greedy_speculative_matches_sequential_on_llama(self):
        model, cfg = make_tiny_llama(vocab=64)
        prompt = [2, 5, 7, 11, 13]
        expected = greedy_sequential(model, prompt, 12)
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=4), device="cpu")
        out = speculative_generate_tokens(model, prompt, 12, drafter, temperature=0.0, max_draft_len=4)
        assert out == expected

    def test_output_last_token_only_even_if_drafts_accepted(self):
        model, cfg = make_tiny_gpt2(vocab=32)
        prompt = [1, 2, 3, 4]
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=4), device="cpu")
        out = speculative_generate_tokens(model, prompt, 1, drafter, temperature=0.0, max_draft_len=4)
        expected = greedy_sequential(model, prompt, 1)
        assert out == expected
        assert len(out) == 1

    def test_validation_and_zero_generation(self):
        model, cfg = make_tiny_gpt2(vocab=32)
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=2), device="cpu")
        assert speculative_generate_tokens(model, [1, 2, 3], 0, drafter) == []
        with pytest.raises(ValueError):
            speculative_generate_tokens(model, [1], 3, drafter)
        with pytest.raises(ValueError):
            speculative_generate_tokens(model, [1, 2, 3], -1, drafter)

    def test_temperature_speculative_runs_and_valid_tokens(self):
        model, cfg = make_tiny_gpt2(vocab=32)
        generator = torch.Generator().manual_seed(42)
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=2), device="cpu")
        out = speculative_generate_tokens(
            model, [1, 2, 3, 4], 8, drafter, temperature=0.8, generator=generator, max_draft_len=2
        )
        assert len(out) == 8
        assert all(0 <= t < 32 for t in out)

    def test_draft_chain_shapes_and_greedy_choice(self):
        model, cfg = make_tiny_gpt2(vocab=32)
        prompt = [1, 2, 3, 4]
        device = next(model.parameters()).device
        kv = {i: {"k": None, "v": None} for i in range(model.config.n_layers)}
        with torch.no_grad():
            logits, hidden = forward_with_hidden(model, torch.tensor([prompt], device=device), kv)
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=3), device="cpu")
        drafter.calibrate_prompt(hidden[0], prompt, model.embed.weight.detach())
        tokens, probs = draft_chain(drafter, hidden[0, -1], 5, 3, model.lm_head, temperature=0.0)
        assert len(tokens) == 3 and len(probs) == 3
        assert all(p is None for p in probs)
        # Draft tokens should equal repeated greedy head outputs on predicted features
        feats = drafter.predict_features(hidden[0, -1], 5)
        with torch.no_grad():
            expected_first = int(model.lm_head(feats.to(model.lm_head.weight.dtype)).argmax().item())
        assert tokens[0] == expected_first
        tokens_empty, probs_empty = draft_chain(drafter, hidden[0, -1], 5, 0, model.lm_head)
        assert tokens_empty == [] and probs_empty == []
