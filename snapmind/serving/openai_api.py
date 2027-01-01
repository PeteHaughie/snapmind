# ─── SECTION: OpenAI API ─────────────────────────────────
import json
import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

import snapmind.sampling.greedy  # noqa: F401
import snapmind.sampling.temperature  # noqa: F401
import snapmind.sampling.top_k  # noqa: F401
import snapmind.sampling.top_p  # noqa: F401
import snapmind.tokenizer.hf  # noqa: F401
from snapmind.core.config import ModelConfig
from snapmind.core.registry import SAMPLER, TOKENIZER
from snapmind.engine.generate import GenerateEngine
from snapmind.models.base import BaseModelABC
from snapmind.sampling.mirostat import MirostatSampler
from snapmind.serving.chat import PreparedChat, parse_chat_stream


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = "gpt2"
    messages: list[ChatMessage]
    stream: bool = False
    max_tokens: int = 100
    temperature: float = 0.7
    top_p: float | None = None
    top_k: int | None = None
    mirostat_tau: float | None = None
    mirostat_learning_rate: float | None = None
    stop: list[str] | str | None = None
    grammar: str | None = None
    loop_count: int | None = None

    def stop_strings(self) -> tuple[str, ...]:
        if self.stop is None:
            return ()
        if isinstance(self.stop, str):
            return (self.stop,) if self.stop else ()
        return tuple(s for s in self.stop if s)

    @property
    def sampling_config(self):
        from snapmind.core.config import SamplingConfig

        return SamplingConfig(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_k=self.top_k,
            top_p=self.top_p,
            mirostat_tau=self.mirostat_tau,
            mirostat_learning_rate=self.mirostat_learning_rate,
        )


def resolve_sampler(req: ChatRequest) -> tuple:
    sampler_kwargs: dict = {}

    if req.mirostat_tau is not None:
        tau = req.mirostat_tau
        lr = req.mirostat_learning_rate if req.mirostat_learning_rate is not None else 0.1
        return MirostatSampler(tau=tau, learning_rate=lr), sampler_kwargs

    if req.top_k is not None:
        sampler_kwargs["top_k"] = req.top_k
        return SAMPLER.create("top_k"), sampler_kwargs

    if req.top_p is not None:
        sampler_kwargs["top_p"] = req.top_p
        return SAMPLER.create("top_p"), sampler_kwargs

    if req.temperature != 1.0:
        return SAMPLER.create("temperature"), sampler_kwargs

    return SAMPLER.create("greedy"), sampler_kwargs


# ANCHOR: prepare_chat_request
def prepare_chat_request(req: ChatRequest, tokenizer: Any = None) -> PreparedChat:
    """Own everything a request needs before generation: prompt, sampler, grammar, stops, limits."""
    prompt = req.messages[-1].content if req.messages else ""
    sampler, sampler_kwargs = resolve_sampler(req)
    if req.grammar:
        if tokenizer is None:
            raise ValueError("grammar requires a tokenizer to compute the token mask")
        from snapmind.sampling.constrained import ConstrainedSampler
        from snapmind.sampling.grammar import RegexGrammar

        sampler = ConstrainedSampler(
            sampler,
            RegexGrammar(req.grammar),
            tokenizer,
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
    return PreparedChat(
        prompt=prompt,
        model=req.model,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        sampler_kwargs=sampler_kwargs,
        stop_strings=req.stop_strings(),
        stream=req.stream,
        sampler=sampler,
        loop_count=req.loop_count,
    )


# ENDANCHOR: prepare_chat_request


# ANCHOR: create_app
def create_app(model: BaseModelABC, config: ModelConfig, model_name: str) -> FastAPI:
    app = FastAPI(title="snapmind", version="0.1.0")
    tok = TOKENIZER.create("hf", model_name=model_name)

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "created": int(time.time()), "owned_by": "user"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest):
        if not req.messages:
            raise HTTPException(400, "messages is required")

        prepared = prepare_chat_request(req, tok)
        engine = GenerateEngine(model, tok, prepared.sampler)

        if prepared.stream:
            return StreamingResponse(
                stream_prepared_chat(engine, prepared),
                media_type="text/event-stream",
            )

        return await complete_prepared_chat(engine, prepared)

    return app


# ENDANCHOR: create_app


def _legacy_prepared(
    prompt: str,
    model_name: str,
    max_tokens: int,
    temperature: float,
    sampler_kwargs: dict,
    stop_strings: tuple[str, ...] = (),
) -> PreparedChat:
    return PreparedChat(
        prompt=prompt,
        model=model_name,
        max_tokens=max_tokens,
        temperature=temperature,
        sampler_kwargs=dict(sampler_kwargs),
        stop_strings=stop_strings,
    )


# ANCHOR: complete_prepared_chat
async def complete_prepared_chat(engine: Any, prepared: PreparedChat) -> dict:
    pieces: list[str] = []
    finish_reason = "stop"
    completion_tokens = 0
    async for event in parse_chat_stream(prepared, engine):
        if event.type == "delta":
            pieces.append(event.content)
        elif event.type == "finish":
            finish_reason = event.finish_reason or "stop"
            completion_tokens = event.completion_tokens

    content = "".join(pieces)
    prompt_tokens = prepared.prompt_tokens
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": prepared.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ENDANCHOR: complete_prepared_chat


# ANCHOR: complete_chat
async def complete_chat(
    engine: GenerateEngine, prompt: str, model_name: str, max_tokens: int, temperature: float, sampler_kwargs: dict
) -> dict:
    return await complete_prepared_chat(
        engine, _legacy_prepared(prompt, model_name, max_tokens, temperature, sampler_kwargs)
    )


# ENDANCHOR: complete_chat


# ANCHOR: stream_prepared_chat
async def stream_prepared_chat(engine: Any, prepared: PreparedChat) -> AsyncGenerator[str, None]:
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    model_name = prepared.model

    yield (
        "data: "
        + json.dumps(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )
        + "\n\n"
    )

    finish_reason = "stop"
    completion_tokens = 0
    async for event in parse_chat_stream(prepared, engine):
        if event.type == "delta" and event.content:
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": event.content}, "finish_reason": None}],
                    }
                )
                + "\n\n"
            )
        elif event.type == "finish":
            finish_reason = event.finish_reason or "stop"
            completion_tokens = event.completion_tokens

    prompt_tokens = prepared.prompt_tokens
    yield (
        "data: "
        + json.dumps(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )
        + "\n\n"
    )
    yield "data: [DONE]\n\n"


# ENDANCHOR: stream_prepared_chat


# ANCHOR: stream_chat
async def stream_chat(
    engine: GenerateEngine, prompt: str, model_name: str, max_tokens: int, temperature: float, sampler_kwargs: dict
) -> AsyncGenerator[str, None]:
    prepared = _legacy_prepared(prompt, model_name, max_tokens, temperature, sampler_kwargs)
    async for chunk in stream_prepared_chat(engine, prepared):
        yield chunk


# ENDANCHOR: stream_chat
# ─── ENDSECTION: OpenAI API ──────────────────────────────
