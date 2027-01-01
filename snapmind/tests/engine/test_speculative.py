import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from snapmind.engine.speculative import ModelSpeculator, SpeculatorABC, accept_prefix
from snapmind.sampling.top_p import TopPSampler

PROMPT = "Hello world, this is a test."


def collect(engine, prompt=PROMPT, max_tokens=7):
    async def run():
        return [token async for token in engine.generate(prompt, max_tokens=max_tokens, temperature=0.0)]

    return asyncio.run(run())


class WrongSpeculator(SpeculatorABC):
    """Proposes tokens guaranteed to differ from greedy target tokens."""

    def __init__(self, draft_model):
        self._inner = ModelSpeculator(draft_model)

    def propose(self, context_ids, count):
        proposals = self._inner.propose(context_ids, count)
        return [(t + 1) % 1000 for t in proposals]


class MixedSpeculator(SpeculatorABC):
    """First draft token is correct, remaining proposals are wrong."""

    def __init__(self, draft_model):
        self._inner = ModelSpeculator(draft_model)

    def propose(self, context_ids, count):
        proposals = self._inner.propose(context_ids, count)
        if not proposals:
            return []
        return proposals[:1] + [(t + 1) % 1000 for t in proposals[1:]]


class TestAcceptPrefix:
    def test_accepts_matching_prefix(self):
        assert accept_prefix([1, 2, 3], [1, 2, 3]) == 3
        assert accept_prefix([1, 2, 3], [1, 9, 3]) == 1
        assert accept_prefix([1, 2, 3], [9, 2, 3]) == 0
        assert accept_prefix([], []) == 0

    def test_stop_token_is_never_accepted(self):
        assert accept_prefix([1, 2, 3], [1, 2, 3], stop_token_ids={2}) == 1
        assert accept_prefix([1], [1], stop_token_ids={1}) == 0

    def test_zip_stops_at_shorter_sequence(self):
        assert accept_prefix([1, 2], [1, 2, 3]) == 2

    @given(
        proposal=st.lists(st.integers(0, 3), max_size=6),
        target=st.lists(st.integers(0, 3), max_size=6),
        stops=st.sets(st.integers(0, 3), max_size=2),
    )
    @settings(max_examples=50)
    def test_accepted_prefix_invariants(self, proposal, target, stops):
        n = accept_prefix(proposal, target, stop_token_ids=stops)
        assert 0 <= n <= min(len(proposal), len(target))
        for i in range(n):
            assert proposal[i] == target[i]
            assert proposal[i] not in stops
        if n < min(len(proposal), len(target)):
            assert proposal[n] != target[n] or proposal[n] in stops


class TestSpeculativeEngine:
    def test_model_speculator_registered(self):
        from snapmind.core.registry import SPECULATOR

        assert "model" in SPECULATOR

    def test_model_speculator_proposes_requested_count(self, mini_gpt2):
        spec = ModelSpeculator(mini_gpt2)
        drafts = spec.propose([1, 2, 3], 3)
        assert len(drafts) == 3
        assert all(isinstance(t, int) for t in drafts)
        assert spec.propose([1, 2, 3], 0) == []

    def test_perfect_draft_matches_baseline(self, mini_gpt2):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.sampling.greedy import GreedySampler
        from snapmind.tokenizer.hf import HFTokenizer

        tok = HFTokenizer()
        baseline = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1)
        spec_engine = GenerateEngine(
            mini_gpt2,
            tok,
            GreedySampler(),
            eos_token_id=-1,
            speculator=ModelSpeculator(mini_gpt2),
            speculative_tokens=3,
        )
        assert collect(spec_engine) == collect(baseline)

    def test_wrong_draft_matches_baseline(self, mini_gpt2):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.sampling.greedy import GreedySampler
        from snapmind.tokenizer.hf import HFTokenizer

        tok = HFTokenizer()
        baseline = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1)
        spec_engine = GenerateEngine(
            mini_gpt2,
            tok,
            GreedySampler(),
            eos_token_id=-1,
            speculator=WrongSpeculator(mini_gpt2),
            speculative_tokens=3,
        )
        assert collect(spec_engine) == collect(baseline)

    def test_partial_accept_matches_baseline(self, mini_gpt2):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.sampling.greedy import GreedySampler
        from snapmind.tokenizer.hf import HFTokenizer

        tok = HFTokenizer()
        baseline = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1)
        spec_engine = GenerateEngine(
            mini_gpt2,
            tok,
            GreedySampler(),
            eos_token_id=-1,
            speculator=MixedSpeculator(mini_gpt2),
            speculative_tokens=4,
        )
        assert collect(spec_engine) == collect(baseline)

    def test_speculation_with_prefix_cache_matches_baseline(self, mini_gpt2):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.kv_cache.prefix import PrefixCache
        from snapmind.sampling.greedy import GreedySampler
        from snapmind.tokenizer.hf import HFTokenizer

        tok = HFTokenizer()
        baseline = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1)
        cache = PrefixCache(block_size=4, max_blocks=32)
        spec_engine = GenerateEngine(
            mini_gpt2,
            tok,
            GreedySampler(),
            eos_token_id=-1,
            prefix_cache=cache,
            speculator=ModelSpeculator(mini_gpt2),
            speculative_tokens=2,
        )
        first = collect(spec_engine, PROMPT)
        second = collect(spec_engine, PROMPT + " Again.")
        assert first == collect(baseline, PROMPT)
        assert second == collect(baseline, PROMPT + " Again.")
        assert cache.stats()["hits"] >= 1

    def test_non_greedy_sampler_rejected(self, mini_gpt2):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.tokenizer.hf import HFTokenizer

        tok = HFTokenizer()
        with pytest.raises(ValueError, match="GreedySampler"):
            GenerateEngine(
                mini_gpt2,
                tok,
                TopPSampler(),
                eos_token_id=-1,
                speculator=ModelSpeculator(mini_gpt2),
            )

    def test_non_naive_cache_rejected(self, mini_gpt2):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.kv_cache.paged import PagedKVCache
        from snapmind.sampling.greedy import GreedySampler
        from snapmind.tokenizer.hf import HFTokenizer

        tok = HFTokenizer()
        cache = PagedKVCache(max_seq_len=64, n_layers=2, n_heads=4, head_dim=8, block_size=4)
        with pytest.raises(ValueError, match="NaiveKVCache"):
            GenerateEngine(
                mini_gpt2,
                tok,
                GreedySampler(),
                eos_token_id=-1,
                kvcache=cache,
                speculator=ModelSpeculator(mini_gpt2),
            )

    def test_empty_proposal_falls_back_to_target(self, mini_gpt2):
        from snapmind.engine.generate import GenerateEngine
        from snapmind.sampling.greedy import GreedySampler
        from snapmind.tokenizer.hf import HFTokenizer

        class EmptySpeculator(SpeculatorABC):
            def propose(self, context_ids, count):
                return []

        tok = HFTokenizer()
        baseline = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1)
        spec_engine = GenerateEngine(
            mini_gpt2,
            tok,
            GreedySampler(),
            eos_token_id=-1,
            speculator=EmptySpeculator(),
            speculative_tokens=3,
        )
        assert collect(spec_engine, max_tokens=5) == collect(baseline, max_tokens=5)
