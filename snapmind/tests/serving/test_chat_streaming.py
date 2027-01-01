import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from snapmind.serving.chat import PreparedChat, StopMatcher, parse_chat_stream


class FakeEngine:
    def __init__(self, tokens):
        self.tokens = tokens
        self.calls = 0

    async def generate(self, prompt, max_tokens=100, temperature=1.0, **kw):
        self.calls += 1
        for token in self.tokens:
            yield token


class FakeTokenizer:
    def __init__(self, tokens, eos_token_id=None):
        self.tokens = tokens
        self.eos_token_id = eos_token_id

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)

    def vocab_size(self):
        return len(self.tokens)

    def encode(self, text):
        return [self.tokens.index(ch) for ch in text]


def run_matcher(stops, chunks):
    m = StopMatcher(stops)
    out = []
    for chunk in chunks:
        out.append(m.feed(chunk))
    out.append(m.flush())
    return "".join(out), m.stopped, m.matched


class TestStopMatcher:
    def test_no_stops_emits_immediately(self):
        m = StopMatcher([])
        assert m.feed("hello") == "hello"
        assert m.feed(" world") == " world"
        assert m.flush() == ""
        assert not m.stopped

    def test_stop_across_chunks(self):
        out, stopped, matched = run_matcher(["</s>"], ["hello<", "/s", ">tail"])
        assert out == "hello"
        assert stopped and matched == "</s>"

    def test_stop_within_single_chunk(self):
        out, stopped, matched = run_matcher(["END"], ["helloENDtail"])
        assert out == "hello"
        assert stopped and matched == "END"

    def test_earliest_stop_wins(self):
        out, stopped, matched = run_matcher(["ZZ", "END"], ["abcENDxxZZ"])
        assert out == "abc"
        assert stopped and matched == "END"

    def test_lookbehind_is_bounded(self):
        m = StopMatcher(["STOP"])
        emitted = m.feed("abcdef")
        assert emitted == "abc"
        assert len(m._buffer) <= 3

    @given(
        chunks=st.lists(st.text(alphabet="END</s>x", max_size=5), max_size=8),
    )
    @settings(max_examples=60)
    def test_output_invariant_to_chunking(self, chunks):
        text = "".join(chunks)
        whole = run_matcher(["END", "</s>"], [text])
        split = run_matcher(["END", "</s>"], chunks)
        assert split == whole


class TestParseChatStream:
    @pytest.mark.asyncio
    async def test_stop_spanning_tokens_and_usage_counts_accepted_tokens(self):
        prepared = PreparedChat(prompt="hi", model="gpt2", max_tokens=10, temperature=0.0, stop_strings=("END",))
        engine = FakeEngine(["hel", "loEN", "Dtail", "never-seen"])
        events = [e async for e in parse_chat_stream(prepared, engine)]
        deltas = [e for e in events if e.type == "delta"]
        finish = [e for e in events if e.type == "finish"][0]
        assert "".join(d.content for d in deltas) == "hello"
        assert finish.finish_reason == "stop"
        assert finish.completion_tokens == 3  # token containing stop is counted; later tokens are not
        assert engine.calls == 1

    @pytest.mark.asyncio
    async def test_chunk_boundaries_do_not_change_content(self):
        splits = [["helloENDtail"], ["hel", "loEN", "Dtail"], ["h", "e", "l", "l", "o", "E", "N", "D", "t"]]
        results = []
        for tokens in splits:
            prepared = PreparedChat(prompt="hi", model="gpt2", max_tokens=20, temperature=0.0, stop_strings=("END",))
            events = [e async for e in parse_chat_stream(prepared, FakeEngine(tokens))]
            deltas = [e for e in events if e.type == "delta"]
            finish = [e for e in events if e.type == "finish"][0]
            results.append(("".join(d.content for d in deltas), finish.finish_reason))
        assert results == [("hello", "stop")] * len(splits)

    @pytest.mark.asyncio
    async def test_truncation_reports_length(self):
        prepared = PreparedChat(prompt="hi", model="gpt2", max_tokens=2, temperature=0.0)
        events = [e async for e in parse_chat_stream(prepared, FakeEngine(["a", "b"]))]
        content = "".join(e.content for e in events if e.type == "delta")
        finish = [e for e in events if e.type == "finish"][0]
        assert content == "ab"
        assert finish.finish_reason == "length"
        assert finish.completion_tokens == 2

    @pytest.mark.asyncio
    async def test_natural_stop_without_stop_string(self):
        prepared = PreparedChat(prompt="hi", model="gpt2", max_tokens=10, temperature=0.0)
        events = [e async for e in parse_chat_stream(prepared, FakeEngine(["ok"]))]
        finish = [e for e in events if e.type == "finish"][0]
        assert finish.finish_reason == "stop"
        assert finish.completion_tokens == 1

    @pytest.mark.asyncio
    async def test_tail_flushed_when_no_stop(self):
        prepared = PreparedChat(prompt="hi", model="gpt2", max_tokens=10, temperature=0.0, stop_strings=("END",))
        events = [e async for e in parse_chat_stream(prepared, FakeEngine(["abc"]))]
        content = "".join(e.content for e in events if e.type == "delta")
        assert content == "abc"


class TestPreparedChatApi:
    def test_stop_normalization(self):
        from snapmind.serving.openai_api import ChatRequest

        assert ChatRequest(messages=[], stop="END").stop_strings() == ("END",)
        assert ChatRequest(messages=[], stop=["A", "", "B"]).stop_strings() == ("A", "B")
        assert ChatRequest(messages=[]).stop_strings() == ()

    def test_prepare_owns_prompt_stops_and_grammar(self):
        from snapmind.sampling.constrained import ConstrainedSampler
        from snapmind.serving.openai_api import ChatRequest, prepare_chat_request

        tok = FakeTokenizer(["yes", "no", "<eos>"], eos_token_id=2)
        req = ChatRequest(
            messages=[{"role": "user", "content": "say yes or no"}],
            max_tokens=5,
            temperature=1.0,
            stop=["END"],
            grammar="yes|no",
        )
        prepared = prepare_chat_request(req, tok)
        assert prepared.prompt == "say yes or no"
        assert prepared.stop_strings == ("END",)
        assert prepared.max_tokens == 5
        assert isinstance(prepared.sampler, ConstrainedSampler)

    def test_prepare_grammar_requires_tokenizer(self):
        from snapmind.serving.openai_api import ChatRequest, prepare_chat_request

        req = ChatRequest(messages=[{"role": "user", "content": "hi"}], grammar="yes|no")
        with pytest.raises(ValueError, match="tokenizer"):
            prepare_chat_request(req)

    @pytest.mark.asyncio
    async def test_complete_prepared_chat_uses_stop_and_length(self):
        from snapmind.serving.openai_api import complete_prepared_chat

        prepared = PreparedChat(
            prompt="hi", model="gpt2", max_tokens=10, temperature=0.0, stop_strings=("END",)
        )
        result = await complete_prepared_chat(FakeEngine(["hello", " world", "END", "ignored"]), prepared)
        assert result["choices"][0]["message"]["content"] == "hello world"
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"] == {"prompt_tokens": 0, "completion_tokens": 3, "total_tokens": 3}

        truncated = PreparedChat(prompt="hi", model="gpt2", max_tokens=2, temperature=0.0)
        result2 = await complete_prepared_chat(FakeEngine(["a", "b"]), truncated)
        assert result2["choices"][0]["finish_reason"] == "length"

    @pytest.mark.asyncio
    async def test_stream_prepared_chat_reports_finish_reason(self):
        from snapmind.serving.openai_api import stream_prepared_chat

        prepared = PreparedChat(
            prompt="hi", model="gpt2", max_tokens=10, temperature=0.0, stop_strings=("END",)
        )
        chunks = [c async for c in stream_prepared_chat(FakeEngine(["ok", "END", "x"]), prepared)]
        events = [json.loads(c.replace("data: ", "")) for c in chunks[:-1]]
        finish_chunks = [e for e in events if e["choices"][0]["finish_reason"] is not None]
        assert finish_chunks[0]["choices"][0]["finish_reason"] == "stop"
        assert finish_chunks[0]["usage"]["completion_tokens"] == 2
        assert chunks[-1] == "data: [DONE]\n\n"
