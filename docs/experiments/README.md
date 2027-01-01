# Experiments

One folder per paper, idea, or component implementation tested.

## Directory Structure

```
docs/experiments/<short-descriptive-name>/
├── README.md          # Paper reference, status, results, rejection reason, what this does not show
├── notes.md           # Freeform implementation diary
└── results.tsv        # experiment / metric_before / metric_after / conditions / status
```

`conditions` states the measurement setup (model, dtype, device, sample counts) or points to the
README section that does. Older experiment TSVs predate the `conditions` column; leave them as
historical records. Every experiment README should state what the result does **not** show.

## Status Values

| Status | Meaning |
|---|---|
| `accepted` | Merged into the framework. Component is available by default. |
| `experimental` | Implemented but not merged. Needs more testing or review. |
| `rejected` | Tested and discarded. README says why. |
| `pending` | Planned or in progress. |

## Index

| Experiment | Status | Description |
|---|---|---|
| [Paged KV Cache](paged-kv-cache/README.md) | pending | vLLM-style page-based key/value cache to eliminate fragmentation |
| [Sliding Window KV Cache](sliding-window-kv-cache/README.md) | pending | Mistral-style fixed-size circular buffer for bounded memory |
| [MLA](mla-attention/README.md) | pending | DeepSeek-V2 Multi-head Latent Attention for compressed KV cache |
| [Lookahead Sparse Attention](lookahead-sparse-attention/README.md) | experimental | FlashMemory-style tiered KV cache + neural memory indexer for ultra-long context |
| [Just-in-Time Speculative Decoding](just-in-time-speculative/README.md) | experimental | Online kernel-ridge drafter with closed-form add/forget updates |
| [PEND Concurrent Verifier](pend-concurrent-verifier/README.md) | experimental | Concurrent relaxed speculative verification with pending mismatch states |
| [EmbedKV](embed-kv/README.md) | experimental | Embedded transform KV cache codec (KLT + token DCT + RD bit planes) |
| [LoFaR RoPE Extension](lofar-rope-extension/README.md) | experimental | Training-free low-frequency far-field RoPE with sink-pivot calibration |
| [SIEVE Sparse KV Index](sieve-sparse-kv-index/README.md) | experimental | Query-induced target-weighted clustering index for sparse attention |
| [Prefix Cache](prefix-cache/README.md) | experimental | Path-keyed shared KV prefix cache with worth-based eviction (opt-in in `GenerateEngine`) |
| [Checkpointable KV Cache](checkpointable-kv-cache/README.md) | experimental | Tentative advances, snapshots, and forks for naive + paged caches |
| [Speculative Decoding](speculative-decoding/README.md) | experimental | Greedy speculative seam with drafter plugin, acceptance rule, and tentative verification |
| [Grammar-Constrained Decoding](grammar-constrained-decoding/README.md) | experimental | Regex NFA grammar masking, prepared chat requests, chunk-invariant stop streaming |
| [MoE FFN](moe-ffn/README.md) | experimental | Top-k softmax MoE router + sparse stacked-expert FFN, OLMoE family/loader, QK-norm GQA |
| [Hybrid Layer State](hybrid-layer-state/README.md) | experimental | Per-layer `layer_types`, fixed-state layer contract, hybrid block/model, planner state bytes |
| [GDP Mixer](gdp-mixer/README.md) | experimental | Dory2-style Gated DeltaProduct fixed-state mixer, `GDPConfig`, `tiny-hybrid-gdp` |
| [Looped Inference](looped-inference/README.md) | experimental | Dory2-style looped model, per-request `loop_count`, last-loop KV caching, per-loop GDP state, `LoopSpeculator` |
| [MoE Routing Trace](moe-routing-trace/README.md) | experimental | Record per-layer expert routes and replay them as forced one-shot routing |
| [Expert Cache Policy](expert-cache-policy/README.md) | experimental | Pure-Python demand-frequency admission with epoch aging, leases, prefetch-only-free admission (in-memory tier) |
