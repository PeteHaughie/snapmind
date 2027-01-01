import re

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from snapmind.sampling.constrained import ConstrainedSampler
from snapmind.sampling.grammar import BooleanGrammar, GrammarABC, RegexGrammar
from snapmind.sampling.greedy import GreedySampler
from snapmind.sampling.top_p import TopPSampler


class FakeTokenizer:
    def __init__(self, tokens: list[str], eos_token_id: int | None = None):
        self.tokens = tokens
        self.eos_token_id = eos_token_id

    def decode(self, ids) -> str:
        return "".join(self.tokens[i] for i in ids)

    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        ids = []
        for ch in text:
            if ch not in self.tokens:
                raise ValueError(f"unknown char {ch!r}")
            ids.append(self.tokens.index(ch))
        return ids


def accepts(grammar: GrammarABC, text: str) -> bool:
    state = grammar.initial_state()
    for ch in text:
        state = grammar.advance(state, ch)
        if state is None:
            return False
    return grammar.is_complete(state)


class TestRegexGrammar:
    def test_registered(self):
        from snapmind.core.registry import GRAMMAR

        assert "regex" in GRAMMAR
        assert "boolean" in GRAMMAR
        g = GRAMMAR.create("boolean")
        assert isinstance(g, BooleanGrammar)

    @pytest.mark.parametrize(
        "pattern,text,expected",
        [
            ("a", "a", True),
            ("a", "aa", False),
            ("a", "", False),
            ("ab|c", "ab", True),
            ("ab|c", "c", True),
            ("ab|c", "a", False),
            ("(ab)+", "abab", True),
            ("(ab)+", "", False),
            ("a*", "", True),
            ("a*", "aaa", True),
            ("a?", "", True),
            ("a?", "aa", False),
            ("[a-c]+", "abc", True),
            ("[a-c]+", "abd", False),
            ("[^a]+", "bcd", True),
            ("[^a]+", "bad", False),
            (r"\d+", "123", True),
            (r"\d+", "12a", False),
            ("true|false", "false", True),
            ("true|false", "tru", False),
            ("[0-9]+(\\.[0-9]+)?", "12.34", True),
            ("[0-9]+(\\.[0-9]+)?", "12.", False),
            ("^a$", "a", True),
        ],
    )
    def test_language_membership(self, pattern, text, expected):
        grammar = RegexGrammar(pattern)
        assert accepts(grammar, text) is expected

    def test_incremental_partial_state(self):
        g = RegexGrammar("true|false")
        s = g.initial_state()
        assert not g.is_complete(s)
        s = g.advance(s, "tr")
        assert s is not None and not g.is_complete(s)
        s = g.advance(s, "ue")
        assert s is not None and g.is_complete(s)
        assert g.advance(s, "x") is None
        assert g.advance(g.initial_state(), "xyz") is None

    def test_invalid_regex_raises(self):
        with pytest.raises(ValueError):
            RegexGrammar("(ab")
        with pytest.raises(ValueError):
            RegexGrammar("[abc")

    @given(
        pattern=st.sampled_from(
            [
                "a",
                "ab",
                "a|b",
                "a*",
                "a+",
                "a?",
                "(ab)+",
                "[abc]+",
                "[^a]+",
                "(a|bc)*",
                r"\d+",
                "(yes|no)!?",
                "[a-c0-1]+(x|y)?",
            ]
        ),
        text=st.text(alphabet="abc01xy!nox", max_size=6),
    )
    @settings(max_examples=60)
    def test_matches_python_re_fullmatch(self, pattern, text):
        grammar = RegexGrammar(pattern)
        expected = re.fullmatch(pattern, text) is not None
        assert accepts(grammar, text) is expected


class TestConstrainedSampler:
    def test_masks_invalid_tokens_and_stops_when_complete(self):
        tok = FakeTokenizer(["yes", "no", "maybe", " ", "<eos>"], eos_token_id=4)
        inner = GreedySampler()
        sampler = ConstrainedSampler(inner, RegexGrammar("yes|no"), tok, eos_token_id=4)
        logits = torch.tensor([1.0, 5.0, 100.0, 100.0, 100.0])
        first = int(sampler.sample(logits).item())
        assert first == 1  # "no": "maybe"/" " masked out, eos disallowed before completion
        second = int(sampler.sample(logits).item())
        assert second == 4  # complete -> forced eos

    def test_reset_restarts_state(self):
        tok = FakeTokenizer(["yes", "no", "<eos>"], eos_token_id=2)
        sampler = ConstrainedSampler(GreedySampler(), RegexGrammar("yes|no"), tok, eos_token_id=2)
        logits = torch.tensor([10.0, 1.0, 100.0])
        assert int(sampler.sample(logits).item()) == 0
        assert int(sampler.sample(logits).item()) == 2
        sampler.reset()
        assert int(sampler.sample(logits).item()) == 0

    def test_never_picks_invalid_token_random_sampling(self):
        torch.manual_seed(0)
        tok = FakeTokenizer(["a", "b", "c", "<eos>"], eos_token_id=3)
        sampler = ConstrainedSampler(TopPSampler(), RegexGrammar("a+b"), tok, eos_token_id=3)
        out = []
        for _ in range(20):
            sampler.reset()
            text = ""
            for _step in range(10):
                logits = torch.randn(4) * 5
                token = int(sampler.sample(logits, temperature=1.0, top_p=0.9).item())
                if token == 3:
                    break
                assert token in (0, 1)  # "c" is never allowed
                text += tok.tokens[token]
            assert re.fullmatch("a+b", text) is not None
            out.append(text)
        assert out

    def test_complete_without_eos_raises_when_no_continuation(self):
        tok = FakeTokenizer(["a", "b"])
        sampler = ConstrainedSampler(GreedySampler(), RegexGrammar("a"), tok, eos_token_id=None)
        assert int(sampler.sample(torch.tensor([1.0, 5.0])).item()) == 0
        with pytest.raises(RuntimeError):
            sampler.sample(torch.tensor([1.0, 5.0]))

    def test_batch_size_one_supported(self):
        tok = FakeTokenizer(["yes", "no", "<eos>"], eos_token_id=2)
        sampler = ConstrainedSampler(GreedySampler(), RegexGrammar("yes|no"), tok, eos_token_id=2)
        out = sampler.sample(torch.tensor([[1.0, 5.0, 100.0]]))
        assert out.shape == (1,)
        assert int(out.item()) == 1

    def test_batch_greater_than_one_raises(self):
        tok = FakeTokenizer(["yes", "no", "<eos>"], eos_token_id=2)
        sampler = ConstrainedSampler(GreedySampler(), RegexGrammar("yes|no"), tok, eos_token_id=2)
        with pytest.raises(ValueError):
            sampler.sample(torch.zeros(2, 3))


class TestConstrainedGeneration:
    def test_engine_output_satisfies_grammar(self):
        from snapmind.core.config import ModelConfig
        from snapmind.engine.generate import GenerateEngine
        from snapmind.models.gpt2 import GPT2Model

        vocab = list("abcdefghijklmnopqrstuvwxyz") + ["true", "false", "<eos>"]
        tok = FakeTokenizer(vocab, eos_token_id=len(vocab) - 1)
        cfg = ModelConfig(
            model_type="gpt2",
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            vocab_size=len(vocab),
            max_seq_len=32,
            norm_eps=1e-5,
            attention_type="sdpa",
            pe_type="learned",
            norm_type="layernorm",
            activation_type="gelu",
        )
        torch.manual_seed(0)
        model = GPT2Model(cfg)
        sampler = ConstrainedSampler(GreedySampler(), RegexGrammar("true|false"), tok, eos_token_id=tok.eos_token_id)
        engine = GenerateEngine(model, tok, sampler, eos_token_id=tok.eos_token_id)

        import asyncio

        async def run():
            return "".join([t async for t in engine.generate("abc", max_tokens=10, temperature=0.0)])

        for _ in range(2):  # sampler state is reset per generate call
            assert asyncio.run(run()) in ("true", "false")
