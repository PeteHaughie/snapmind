# snapmind

A modular, pure-Python framework for local transformer inference. Every component — attention, KV cache, positional encoding, normalization, activation, sampling — is a hot-swappable plugin registered by string key.

## Why snapmind?

Existing inference engines (vLLM, llama.cpp, TensorRT-LLM, SGLang) are performance-optimized monoliths with compiled C++/CUDA kernels. Novel research ideas — new KV cache eviction policies, attention variants, positional encodings — require waiting for upstream support or hacking inside a complex codebase.

snapmind is the opposite: **everything is a plugin**. Want to test a sentence-level KV cache eviction strategy? Write one file, register it, swap it in via config. No other code changes.

## Status

Phase 4 complete (serving + polish). Lookahead Sparse Attention (FlashMemory-style) implemented and trained. EmbedKV embedded KV-cache codec, JIT speculative drafter, PEND concurrent verifier, SIEVE sparse KV index, LoFaR RoPE extension, prefix cache, checkpointable KV caches, speculative decoding, grammar-constrained sampling, chunk-invariant chat streaming, and memory-fit planner added (experimental unless noted). Non-dense groundwork started: FFN registry, `MoEConfig`/`layer_types` config, experimental MoE (top-k router + sparse stacked-expert FFN, OLMoE family/loader, QK-norm GQA), hybrid per-layer stacks with a fixed-state layer contract (`tiny-hybrid`), a Gated DeltaProduct (GDP) fixed-state mixer (`tiny-hybrid-gdp`), looped weight-shared models with per-request loop count (`dory2`, `tiny-dory2`, last-loop KV caching, loop drafting), plus MoE routing trace/replay and an expert-cache policy prototype; plan in [`docs/plans/non-dense-models.md`](docs/plans/non-dense-models.md). 890 tests (including property-based), clean lint + type check.

## Features

- **Pure Python** — no compiled extensions required. PyTorch-powered.
- **Pluggable everything** — attention (SDPA, GQA, MLA), KV cache (naive, sliding window, paged, tiered, embed_kv codec), positional encoding (learned, RoPE, none), normalization (LayerNorm, RMSNorm), activation (GELU, SiLU), feed-forward (`FFN` registry: `dense`, `gated` via `feed_forward_type`), sampler (greedy, temperature, top-p, top-k, mirostat), tokenizer (HF). All via string-key registries.
- **Non-dense model groundwork** — `MoEConfig` (experts, top-k, shared experts) and per-layer `layer_types` (`LayerSpec`, `resolved_layer_types`) in config; planner counts KV layers from the resolved layer types. See the phased plan for MoE, hybrid, fixed-state, and looped models in [`docs/plans/non-dense-models.md`](docs/plans/non-dense-models.md).
- **MoE support (experimental)** — `ROUTER` registry (`topk_softmax`) and `SparseMoE` FFN (`FFN` key `"moe"`) with stacked per-expert weights and active-expert sparse dispatch; optional shared experts and opt-in routing counts. OLMoE architectures (`olmoe`, `tiny-moe`) reuse the Llama stack plus per-head Q/K RMSNorm (`qk_norm`), and the safetensors loader stacks per-expert checkpoint keys. See [`docs/experiments/moe-ffn/`](docs/experiments/moe-ffn/README.md).
- **Hybrid layer stacks & layer-state contract (experimental)** — per-layer `layer_types` select `full_attention`, `sliding_attention`, `linear_attention` (fixed state), or MLP-only layers, each with its own FFN kind. `StatefulLayerABC` + `LinearAttentionMixer` carry fixed per-layer state in the cache dict (`{"state": ...}`) alongside KV entries; `NaiveKVCache` snapshots/restores opaque state, `HybridModel` (`tiny-hybrid`) runs mixed stacks, planner counts state bytes, and `PrefixCache` rejects non-full-attention models. See [`docs/experiments/hybrid-layer-state/`](docs/experiments/hybrid-layer-state/README.md).
- **Gated DeltaProduct mixer (experimental)** — `GatedDeltaProductMixer` (`linear_attention_type="gdp"`, `GDPConfig`) implements Dory2.0's fixed-state GDP layer: stateful causal conv, Householder delta-rule updates (`num_householder` per token), gated group RMSNorm, and Dory2-compatible parameter names/shapes. `tiny-hybrid-gdp` exercises it inside `HybridModel`. See [`docs/experiments/gdp-mixer/`](docs/experiments/gdp-mixer/README.md).
- **Looped models (experimental)** — Dory2-style `Dory2Model` (`dory2`, `tiny-dory2`): input block → weight-shared recurrent block × per-request `loop_count` with adaptive-delta state updates and loop conditioning → output block; NoPE GQA with last-loop KV caching, per-loop GDP state, loop seam/conditioner modules, `_remap_dory2` loader, `LoopSpeculator` (`SPECULATOR["loop"]`), and `loop_count` threaded through engine/CLI/OpenAI requests. See [`docs/experiments/looped-inference/`](docs/experiments/looped-inference/README.md).
- **MoE routing trace & expert-cache policy (experimental)** — `RouteRecorder` hooks `SparseMoE` layers to record `(indices, weights, counts)` and `replay_forward` forces recorded routes for one forward; `LeasedExpertCache` + `DemandFrequencyPolicy` prototype demand-frequency admission with epoch aging, lease-pinned eviction, prefetch excluded from demand, and hit/miss/byte stats on an in-memory tier. See [`docs/experiments/moe-routing-trace/`](docs/experiments/moe-routing-trace/README.md) and [`docs/experiments/expert-cache-policy/`](docs/experiments/expert-cache-policy/README.md).
- **Per-file model architectures** — one file per model family (`llama.py`, `gpt2.py`, `mistral.py`).
- **Real model weights** — load from safetensors and PyTorch state dicts.
- **Async-native API** — streaming generation out of the box. OpenAI-compatible server dispatches samplers via registry (ADR 007).
- **MPS/GPU support** — auto-detects Metal, CUDA, or falls back to CPU; bf16 conversion for memory-constrained devices.
- **Paged KV cache** — block-based allocation with eviction, pure Python reimplementation of PagedAttention.
- **MLA attention** — DeepSeek-style MultiHeadLatentAttention with compressed KV cache.
- **Tiered KV cache** — fixed-size GPU pool with CPU backing, chunk-based eviction, sink+window pinning.
- **JIT speculative drafter (experimental)** — registry-based online kernel-ridge drafter (`DRAFTER`, key `jit_kernel`) with closed-form add/forget updates and chain speculative verification helpers.
- **EmbedKV codec (experimental)** — registry-based offline KV codec (`KV_CODEC`, key `embed_kv`): cross-layer KLT + token DCT + sensitivity/recency weights + embedded RD-slope-ordered bit planes with prefix decode.
- **LoFaR RoPE extension (experimental)** — `PE` key `lofar`: training-free near/far band-aware RoPE logits with low-frequency far bands and sink-pivot rescaling.
- **PEND concurrent verifier (experimental)** — registry-based relaxed speculative verifier (`VERIFIER`, key `pend`) with target-relative admission, confidence-weighted shared evidence, concurrent pending mismatches, and bounded-window early rejection.
- **Lookahead Sparse Indexer** — dual-encoder neural memory indexer (FlashMemory-style) with decoupled training on PG-19; sigmoid-gated matching scores for KV chunk selection.
- **SIEVE sparse KV index (experimental)** — registry-based cluster index (`KV_INDEX`, key `sieve`) with query-induced robust metric, target-weighted Lloyd clustering, CG centroids, and estimate-aware sparse attention.
- **Prefix cache (opt-in)** — path-keyed shared KV blocks with exact-block hits, reference-sharing, and worth-based eviction (`PrefixCache` passed to `GenerateEngine`).
- **Checkpointable KV caches** — optional `CheckpointableKVCacheABC` with snapshot/restore/fork and tentative `advance()` commit/abort (naive + paged implemented).
- **Speculative decoding (experimental)** — swappable `SpeculatorABC` drafter plugin, single `accept_prefix` rule, greedy-only tentative verification on `NaiveKVCache`, and suffix causal masks for correct multi-token cached forwards.
- **Grammar-constrained sampling (experimental)** — `GrammarABC` registry with pure-Python regex NFA base, `ConstrainedSampler` decorator, and optional `grammar` request field.
- **Chunk-invariant chat streaming** — prepared requests own prompt/sampler/grammar/stops/limits; bounded-lookbehind stop matching; `stop` vs `length` finish reasons; token-based usage.
- **Memory-fit planner** — `snapmind plan` estimates weights + KV cache bytes from config on a meta device, no weight loading.
- **Property-based tests** — Hypothesis tests fuzzing samplers, config, registry, attention masks, prefix sharing, and KV cache invariants.
- **Benchmark corpus** — hash-locked prompt corpus and runner with provenance columns, plus alternating-round A/B comparison that reports sub-noise deltas as `below noise` (TTFT, decode throughput, memory).

## Quick Start

```bash
# Generate text from a prompt using any known model
uv run python -m snapmind.serving.cli generate --model mistral --prompt "What is attention?" --max-tokens 50

# Start an OpenAI-compatible API server
uv run python -m snapmind.serving.cli serve --model llama --port 8000

# List available models
uv run python -m snapmind.serving.cli list

# Estimate memory fit without loading weights
uv run python -m snapmind.serving.cli plan --model gpt2 --dtype bfloat16 --budget-mb 1024
```

Or in Python:

```python
import asyncio
from snapmind.models.llama import LlamaModel
from snapmind.core.config import ModelConfig
from snapmind.engine.generate import GenerateEngine
from snapmind.sampling.greedy import GreedySampler
from snapmind.tokenizer.hf import HFTokenizer

config = ModelConfig(model_type="llama", d_model=2048, n_heads=32, n_kv_heads=4, n_layers=22)
model = LlamaModel(config)
tok = HFTokenizer(model_name="tinyllama")
engine = GenerateEngine(model, tok, GreedySampler())

async def run():
    async for token in engine.generate("What is attention?", max_tokens=50):
        print(token, end="", flush=True)

asyncio.run(run())
```

## Adding a Custom Component

```python
from snapmind.core.registry import KV_CACHE
from snapmind.kv_cache.base import KVCacheABC

@KV_CACHE.register("sentence_eviction")
class SentenceEvictionKVCache(KVCacheABC):
    def store(self, layer_idx, key, value, seq_pos): ...
    def fetch(self, layer_idx): ...
    def evict(self, tokens_to_keep): ...

config = ModelConfig(kv_cache_type="sentence_eviction")
```

## Inspirations

snapmind's architecture draws from several projects:

- **FlexiTransformers** — modular transformer construction with a pluggable positional encoding registry (`register_pe`). The registry-and-ABC pattern used throughout snapmind is a generalization of this design.
- **HuggingFace Transformers** — per-file model definitions and the `register_model` pattern. snapmind adopts the same approach of one file per architecture family.
- **Karpathy's llama2.py / nanoGPT** — the philosophy that understanding inference shouldn't require navigating a 200K-line codebase. snapmind aims to keep its core ~5K lines.
- **vLLM PagedAttention** — snapmind's `PagedKVCache` is an independent reimplementation of the same idea, but as a swappable plugin rather than a hard-coded kernel.
- **Modular (MAX + Mojo)** — the [Modular Platform](https://github.com/modular/modular) demonstrated three patterns that influenced snapmind's evolution: (1) a `SupportedArchitecture` dataclass pattern that separates architecture metadata from model implementation, keeping registration concerns cleanly decoupled; (2) a composite config model that auto-routes CLI flags to sub-configs (sampling, runtime, profiling); and (3) per-architecture weight format adapters for loading from multiple checkpoint formats.
- **Comment Anchors (VSCode)** — SECTION/ANCHOR markers for AI-navigable source code, inspired by VSCode comment anchor extensions.
- **CLAUDE.md / MADR** — Memory files, agent configuration, and Architecture Decision Records for persistent agent context and structured decision logging.
- **Magnitude** — Its local inference engine (path-keyed prefix cache, logical-vs-physical KV state, speculative seam, prepared chat contracts, measurement discipline) informed SnapMind's `PrefixCache`, checkpointable KV caches, speculative decoding seam, grammar/stream parser contracts, and benchmark provenance/A-B tooling; see [`docs/research/magnitude.md`](docs/research/magnitude.md).

## AI Collaboration

snapmind is designed for AI-assisted engineering. The codebase uses structured markers and conventions that make it easy for coding agents to navigate:

- **SECTION/ENDSECTION markers** — agents can `grep` for `SECTION: Attention` to find relevant code without reading entire files
- **ANCHOR/ENDANCHOR markers** — key decision points (class defs, plugin hooks) are explicitly tagged
- **`docs/adr/`** — Architecture Decision Records prevent contradictory decisions across sessions
- **`docs/experiments/`** — Every paper-based implementation logged with status, results, and rejection reason
- **`docs/benchmarks/`** — Standardised prompt corpus, runner, and per-model results for KV cache performance measurement
- **`docs/research/`** — Primary-source notes on external projects (ranked borrowables + what not to copy)
- **`.agents/`** — Tool-specific instructions for AI coding agents
- **`MEMORY.md`** — Persistent session context so agents don't lose focus between invocations

## Project Structure

```
snapmind/
├── .agents/       # AI agent configuration and memory
├── core/          # Foundation: registries, configs
├── models/        # One file per architecture (llama.py, gpt2.py, ...)
├── layers/        # Primitive building blocks (attention, PE, norm, activations)
├── kv_cache/      # Pluggable KV cache strategies
├── tokenizer/     # Pluggable tokenization
├── sampling/      # Pluggable sampling strategies
├── engine/        # Prefill, decode, generate pipeline
├── loaders/       # Weight format loaders
├── serving/       # CLI and HTTP server
├── docs/
│   ├── adr/       # Architecture Decision Records (with Invariants)
│   ├── plans/     # Multi-phase implementation plans
│   ├── experiments/  # One folder per tested paper/idea
│   ├── research/     # Primary-source notes on external projects
│   └── benchmarks/   # Corpus, runner, and results for KV cache measurement
└── MEMORY.md      # Session-persistent agent context
```

## License

MIT
