# Grammar-Constrained Decoding and Chunk-Invariant Streaming

## Reference

- Magnitude engine: `inference/docs/engine/chat.md`, `inference/engine/grammar/src/lib.rs`,
  `inference/engine/serving/src/chat.rs` (inspected at commit `d80e275`)
- Research note: [`docs/research/magnitude.md`](../../research/magnitude.md) — Idea 4
- ADR: [`docs/adr/017-grammar-and-chunk-invariant-chat.md`](../../adr/017-grammar-and-chunk-invariant-chat.md)

## Goal

Constrain sampling with a swappable grammar mask and make OpenAI-compatible chat parsing
independent of token chunk boundaries, with honest finish reasons and token-based usage.

## Implementation

- `GrammarABC` + `GRAMMAR` registry; pure-Python NFA `RegexGrammar` (`"regex"`) and
  `BooleanGrammar` (`"boolean"`).
- `ConstrainedSampler` decorator masks logits per step, disallows early EOS, forces EOS at
  completion; `GenerateEngine.generate()` resets stateful samplers.
- `PreparedChat` + `prepare_chat_request` own prompt, sampler/grammar, stops, and limits.
- `StopMatcher` bounded-lookbehind stream filter; `parse_chat_stream` emits chunk-invariant delta
  and finish events; `finish_reason` distinguishes `stop` vs `length`; usage counts accepted tokens.

## Results

| Experiment | Before | After | Conditions |
|---|---|---|---|
| Regex grammar vs Python `re.fullmatch` | n/a | 0 mismatches | Hypothesis 60 examples across 13 patterns |
| Invalid token selected under constraint | not supported | 0 | unit + random TopP sampling tests |
| Streamed content/finish under different chunkings | chunk-dependent | identical | 3 chunkings incl. split stop string |
| Truncated generation finish_reason | `stop` | `length` | max_tokens=2 test |

## What this does not show

- No benchmark of constrained-generation overhead; token masking scans vocabulary strings, which is
  slower on large BPE vocabularies.
- Regex subset only; no GBNF/Lark/JSON-schema grammar compiler and no tool/function calling.
- Byte-level BPE tokens that decode context-dependently may have imprecise boundary handling.

## Status

experimental
