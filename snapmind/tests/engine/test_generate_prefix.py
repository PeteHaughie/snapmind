import asyncio

from snapmind.engine.generate import GenerateEngine
from snapmind.kv_cache.prefix import PrefixCache
from snapmind.sampling.greedy import GreedySampler
from snapmind.tokenizer.hf import HFTokenizer

PROMPT_A = "The quick brown fox jumps over the lazy dog. " * 2
PROMPT_B = PROMPT_A + "Again, hello there."


def collect(engine, prompt, max_tokens=6):
    async def run():
        return [token async for token in engine.generate(prompt, max_tokens=max_tokens, temperature=0.0)]

    return asyncio.run(run())


class TestGenerateWithPrefixCache:
    def test_cached_generation_matches_uncached(self, mini_gpt2):
        tok = HFTokenizer()
        baseline_engine = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1)
        cache = PrefixCache(block_size=4, max_blocks=64)
        cached_engine = GenerateEngine(
            mini_gpt2, tok, GreedySampler(), eos_token_id=-1, prefix_cache=cache
        )

        # Warm the cache with prompt A, then run prompt B which shares a long prefix.
        first = collect(cached_engine, PROMPT_A)
        baseline_first = collect(baseline_engine, PROMPT_A)
        assert first == baseline_first

        second = collect(cached_engine, PROMPT_B)
        baseline_second = collect(baseline_engine, PROMPT_B)
        assert second == baseline_second

        stats = cache.stats()
        assert stats["hits"] >= 1
        assert stats["saved_tokens"] > 0

    def test_exact_repeat_still_produces_same_tokens(self, mini_gpt2):
        tok = HFTokenizer()
        baseline_engine = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1)
        cache = PrefixCache(block_size=4, max_blocks=64)
        cached_engine = GenerateEngine(
            mini_gpt2, tok, GreedySampler(), eos_token_id=-1, prefix_cache=cache
        )

        out1 = collect(cached_engine, PROMPT_A)
        out2 = collect(cached_engine, PROMPT_A)
        assert out1 == out2 == collect(baseline_engine, PROMPT_A)
        assert cache.stats()["hits"] == 1
        # At least one token is always re-run to obtain next-token logits.
        n_tokens = len(tok.encode(PROMPT_A))
        assert cache.saved_tokens <= n_tokens - 1

    def test_different_prompt_gets_no_hit(self, mini_gpt2):
        tok = HFTokenizer()
        cache = PrefixCache(block_size=4, max_blocks=16)
        engine = GenerateEngine(mini_gpt2, tok, GreedySampler(), eos_token_id=-1, prefix_cache=cache)
        collect(engine, PROMPT_A)
        collect(engine, "Completely unrelated text about something else entirely.")
        assert cache.stats()["saved_tokens"] == 0
