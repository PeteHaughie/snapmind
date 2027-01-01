# Grammar-Constrained Decoding — Notes

- 2026-12-23: Added grammar ABC/registry, NFA-based regex grammar, constrained sampler decorator,
  prepared chat request object, bounded-lookbehind stop matcher, and chunk-invariant stream parser.
- ChatRequest gained `stop` (string or list) and optional `grammar` regex. Stream final chunks
  include usage; `finish_reason` is `length` when max_tokens is reached without a stop string.
- Tests: regex vs Python re (Hypothesis), sampler masking/early-EOS/complete-EOS/batch handling,
  engine constrained generation with tiny GPT-2, stop matcher chunking property, stream event
  contract and usage accounting.
- Limitations to revisit: tool calls (never fabricate completed tool call on truncation),
  JSON-schema/Lark grammars, faster grammar mask caching.
