# ─── SECTION: Chat Request Preparation and Streaming ────
"""Prepared chat requests, stop-string matching, and chunk-invariant stream events."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any


# ANCHOR: PreparedChat
@dataclass
class PreparedChat:
    """Everything a chat request needs before generation starts."""

    prompt: str
    model: str
    max_tokens: int
    temperature: float
    sampler_kwargs: dict = field(default_factory=dict)
    stop_strings: tuple[str, ...] = ()
    stream: bool = False
    sampler: Any = None
    prompt_tokens: int = 0
    loop_count: int | None = None


# ENDANCHOR: PreparedChat


# ANCHOR: ChatStreamEvent
@dataclass
class ChatStreamEvent:
    type: str  # "delta" | "finish"
    content: str = ""
    finish_reason: str | None = None
    completion_tokens: int = 0


# ENDANCHOR: ChatStreamEvent


# ANCHOR: StopMatcher
class StopMatcher:
    """Find stop strings across arbitrary chunk boundaries with bounded lookbehind.

    Text that cannot be part of a stop string is emitted immediately; at most
    ``max_stop_len - 1`` characters are held back.  Output is invariant to how
    the input is split into chunks.
    """

    def __init__(self, stop_strings: Sequence[str] = ()):
        self.stop_strings = tuple(s for s in stop_strings if s)
        self.max_stop_len = max((len(s) for s in self.stop_strings), default=0)
        self._buffer = ""
        self.matched: str | None = None

    @property
    def stopped(self) -> bool:
        return self.matched is not None

    def _find_stop(self) -> tuple[int, str] | None:
        best: tuple[int, str] | None = None
        for stop in self.stop_strings:
            idx = self._buffer.find(stop)
            if idx == -1:
                continue
            if best is None or idx < best[0] or (idx == best[0] and len(stop) > len(best[1])):
                best = (idx, stop)
        return best

    def feed(self, text: str) -> str:
        if self.matched is not None:
            return ""
        self._buffer += text
        found = self._find_stop()
        if found is not None:
            idx, stop = found
            out = self._buffer[:idx]
            self.matched = stop
            self._buffer = ""
            return out
        keep = max(0, self.max_stop_len - 1)
        if len(self._buffer) > keep:
            cut = len(self._buffer) - keep
            out = self._buffer[:cut]
            self._buffer = self._buffer[cut:]
            return out
        return ""

    def flush(self) -> str:
        if self.matched is not None:
            return ""
        out = self._buffer
        self._buffer = ""
        return out


# ENDANCHOR: StopMatcher


# ANCHOR: parse_chat_stream
async def parse_chat_stream(prepared: PreparedChat, engine: Any) -> AsyncIterator[ChatStreamEvent]:
    """Yield normalized content deltas and one final finish event.

    Parsing is independent of how the engine splits tokens: stop matching can
    span chunks, usage counts accepted tokens, and truncation at *max_tokens*
    is reported as ``finish_reason="length"``.
    """
    matcher = StopMatcher(prepared.stop_strings)
    tokens = engine.generate(
        prepared.prompt,
        max_tokens=prepared.max_tokens,
        temperature=prepared.temperature,
        loop_count=prepared.loop_count,
        **prepared.sampler_kwargs,
    )
    token_count = 0
    try:
        async for token in tokens:
            token_count += 1
            text = matcher.feed(token)
            if text:
                yield ChatStreamEvent(type="delta", content=text)
            if matcher.stopped:
                break
    finally:
        aclose = getattr(tokens, "aclose", None)
        if callable(aclose):
            await aclose()

    if not matcher.stopped:
        tail = matcher.flush()
        if tail:
            yield ChatStreamEvent(type="delta", content=tail)

    if matcher.stopped:
        finish_reason = "stop"
    elif token_count >= prepared.max_tokens:
        finish_reason = "length"
    else:
        finish_reason = "stop"
    yield ChatStreamEvent(type="finish", finish_reason=finish_reason, completion_tokens=token_count)


# ENDANCHOR: parse_chat_stream
# ─── ENDSECTION: Chat Request Preparation and Streaming ─
