# ADR 017: Grammar-Constrained Sampling and Chunk-Invariant Chat Streaming

## Status

Accepted (experimental)

## Context

SnapMind's server had no structured-output constraint, no stop-string handling across token
chunks, always reported `finish_reason="stop"`, and parsed content by concatenating raw token
strings. Streaming correctness depended on where token boundaries happened to fall, and usage was
not tied to accepted tokens.

## Decision

- `GrammarABC` and the `GRAMMAR` registry (`snapmind/sampling/grammar.py`) model an incremental
  language: `initial_state`, `advance(state, text) -> state | None`, `is_complete(state)`.
  - `RegexGrammar` (`"regex"`) compiles a practical regex subset (literals, `.`, classes/ranges,
    `\d \w \s`, groups, `|`, `* + ?`, anchors ignored) to an epsilon-NFA in pure Python.
  - `BooleanGrammar` (`"boolean"`) is the `true|false` preset.
- `ConstrainedSampler` (`snapmind/sampling/constrained.py`) decorates any `SamplerABC`, masks
  logits to tokens whose decoded text advances the grammar, disallows EOS before completion, and
  forces EOS once complete when configured. It is stateful and resets via `reset()`;
  `GenerateEngine.generate()` calls `reset()` when present. It supports single-sequence and
  batch-1 logits; token text is obtained from `tokenizer.decode([id])`.
- `snapmind/serving/chat.py`:
  - `PreparedChat` owns prompt, model, sampler/kwargs, stop strings, limits, and stream flag;
    `prepare_chat_request(req, tokenizer)` builds it (including optional regex `grammar` on
    `ChatRequest`).
  - `StopMatcher` finds stop strings across arbitrary chunk boundaries with a bounded lookbehind
    (holds at most `max_stop_len - 1` characters) and reports the matched stop.
  - `parse_chat_stream(prepared, engine)` yields normalized `ChatStreamEvent` deltas and one finish
    event; parsing is independent of token chunking. `finish_reason` is `"stop"` when a stop string
    matches or generation ends naturally, and `"length"` when `max_tokens` is reached.
    `completion_tokens` counts tokens consumed up to and including the token that triggers a stop.

## Invariants

- `RegexGrammar` membership for the supported subset matches Python `re.fullmatch`.
- The constrained sampler never selects a token that leaves the grammar language, and a completed
  grammar forces EOS when `eos_token_id`/`stop_at_complete` is configured.
- Concatenated streamed content and `finish_reason` are invariant to how the same token text is
  chunked across tokens; a stop string split across chunks is still found.
- No more than `max_stop_len - 1` characters are held in the stop lookbehind.
- Usage `completion_tokens` equals accepted tokens consumed, not decoded bytes or token pieces;
  truncation is reported as `finish_reason="length"`.

## Consequences

- Regex subset only (no GBNF/Lark grammar compiler, no general JSON-schema recursion yet).
- `ConstrainedSampler` builds a mask by scanning vocabulary token texts; acceptable for tests and
  small vocabularies, slower for large BPE vocabularies. Context-dependent byte-BPE boundaries can
  be approximated; documented in the class docstring.
- Tool/function calling remains unimplemented, so the "truncation never fabricates a completed
  tool call" rule is preserved vacuously and must be enforced when tools are added.
- Server messages still use the last message's content as the prompt (pre-existing behavior).

## References

- Magnitude: `inference/docs/engine/chat.md`, `inference/engine/grammar/src/lib.rs`,
  `inference/engine/serving/src/chat.rs`, `inference/docs/api/endpoints.mdx`
- `docs/research/magnitude.md` — Idea 4
- `docs/experiments/grammar-constrained-decoding/`
