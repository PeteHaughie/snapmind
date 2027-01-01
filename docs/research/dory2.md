# NVIDIA Nemotron Labs Dory2.0 4B (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-*`) — findings for SnapMind

> **Convention.** One Markdown file per external project, written from primary sources only
> (landing page, arXiv paper, Hugging Face configs/weight maps/model cards), ending in ranked,
> concrete things SnapMind could borrow and explicit things not to copy.
>
> Inspected 2026-12-23. Primary sources: landing page
> <https://research.nvidia.com/labs/nemotron/dory2.0/> (published 2026-12-22), arXiv
> `2610.12582v1` *One Model to Loop Them All: Elastic Latent Recurrence for Language Models*
> (submitted 2026-10-08; HTML/abstract), and the three HF repos at commit
> `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be` (BF16),
> `f022d0a377748caa0442ee6b008d2b7f1113a7d2` (NVFP4), and
> `a08b6fd522cfca5b2a5d63cb075073da944125c9` (GGUF). All paths below are relative to a repo's
> root; SnapMind paths are relative to this repo's root.
>
> **What was not available:** none of the three HF repos contains `modeling_*.py`,
> `configuration_*.py`, or any other Python source — only `config.json`,
> `generation_config.json`, tokenizer/chat templates, safetensors/GGUF weights, model cards, and
> docs. The file tree API confirms zero `.py` files. The paper describes the architecture
> equations and training; the HF config + safetensors weight names are the concrete checkpoint
> contract. SnapMind modeling must follow the paper equations and those names, not copied HF code.

## TL;DR

- **Dory2.0 4B is a looped hybrid GDP + full-attention language model.** 52 unique layers =
  23 Gated DeltaProduct (GDP) layers + 6 full-attention layers + 23 MLP layers, split 14 input /
  24 shared recurrent / 14 output. A request with loop count `k ∈ {1,2,3,4}` runs the input and
  output blocks once and the recurrent block `k` times, so effective depth is
  `D_eff(k) = 28 + 24k` (52 at `k=1`, 124 at `k=4`) at fixed parameter count.
- **The loop is not just "run layers twice."** It uses an adaptive-delta state update, injects the
  input-block output `h_in` on every loop, and conditions every recurrent/output layer on
  progress `τ_i = i/k` and budget `κ = k/K` via a sinusoidal MLP. Conditioning is zero-initialized,
  so adding it to a one-loop checkpoint is initially the identity.
- **Three inference features matter to SnapMind:** (1) loop count is a per-request runtime knob;
  (2) **last-loop KV caching** keeps attention KV memory at one-loop size across loop counts
  (~1.4-point average accuracy cost at `k=4` in the release figure); (3) **self-speculative
  decoding** drafts at 1 loop and verifies at the request's loop count with the same checkpoint
  (up to 1.73×/1.78× decode throughput at batch 1; rejection sampling preserves distribution).
- **GDP layers are fixed-state linear-attention-like layers** (DeltaProduct/Householder delta
  recurrence, config `linear_num_householder: 3`), so cost and state memory do not grow with
  context. SnapMind has no equivalent; its KV-cache plugins (naive, sliding-window, paged,
  tiered, MLA, lookahead) are all attention-cache strategies, not fixed-state recurrence.
- **Top borrowables, ranked:** (1) loop count as a per-request parameter + looped-model seam;
  (2) last-loop KV caching semantics (overwrite-by-position / shared cache across loops);
  (3) same-checkpoint loop-count speculation on the existing `SpeculatorABC` seam;
  (4) loop conditioning + zero-init identity property as a small module; (5) looped-model
  memory/latency fixture in `docs/benchmarks/`; (6) GDP as model-internal mixer (exploratory,
  not an `AttentionABC` plugin).
- **Do not copy:** CUDA/vLLM/llama.cpp kernels, NVFP4/MXFP8 quantization, the 256K context
  training/config prescription, the Megatron/NeMo RL/GRPO/depth-distillation training stack,
  MoE route replay (Dory2.0 dense weights do not have MoE), or the benchmark claims. Training
  recipes are out of scope for SnapMind; they only inform serving and fixtures.

## 1. What Dory2.0 actually is

| Area | Evidence |
|---|---|
| Release | "Dory2.0 4B: A Looped Language Model That Teaches Itself", published 2026-12-22; weights in BF16, NVFP4, GGUF (`research.nvidia.com/labs/nemotron/dory2.0/`, HF repos). Paper: arXiv `2610.12582v1` describes **ELR** and the post-trained model **Koi-4B**; Dory2.0 landing page applies the same architecture and adds a depth-distillation highlight. |
| Size / type | 4B dense hybrid, 52 unique layers: 23 GDP + 6 attention + 23 MLP, split 14 input / 24 recurrent / 14 output (`dory2.0` Architecture; paper Table 4, §4.1; BF16 `config.json`). |
| Effective depth | `D_eff(k) = 14 + 24k + 14 = 28 + 24k`; 52 at `k=1`, 124 at `k=4` (`dory2.0` Architecture; paper Eq. 1). |
| Config fields (BF16 + NVFP4 identical except quantization fields) | `architectures: ["Dory2ForCausalLM"]`, `model_type: "dory2"`, `hidden_size: 3072`, `num_hidden_layers: 52`, `num_attention_heads: 24`, `num_key_value_heads: 8`, `head_dim: 128`, `intermediate_size: 12288`, `hidden_act: "relu2"`, `vocab_size: 131072`, `rms_norm_eps: 1e-5`, `max_position_embeddings: 262144`, `tie_word_embeddings: false`, `n_input_layers: 14`, `n_recurrent_layers: 24`, `n_output_layers: 14`, `n_recurrent_loops: 4`, `loop_conditioning_hidden_size: 256`, `loop_conditioning_max_loops: 4`, `loop_adapter_rank: 256`, `loop_input_mixing: true`, `layer_types` (52 entries). NVFP4 adds `recurrent_kv_cache_mode: "per_loop"` and a `per_tensor_quantization` block. |
| Layer order | `layer_types` is 23 `linear_attention`, 6 `full_attention`, 23 `mlp`. Attention indices are 5, 12 (input), 19, 26, 33 (recurrent), 42 (output) — exactly 3 in the recurrent block. Pattern matches the paper's `GFGFGAFGFGFGAF | GFGFGAFGFGFGAFGFGFGAFGFG | FGFGAFGFGFGFGF` (paper §A.1). |
| GDP config | `linear_num_value_heads: 96`, `linear_value_head_dim: 32`, `linear_num_key_heads: 8`, `linear_key_head_dim: 64`, `linear_conv_kernel_dim: 4`, `linear_num_householder: 3` (BF16/NVFP4 `config.json`; paper Table 4 lists 96 value heads / 32 value head dim / 64 state dim). |
| Pretrained behavior | Up to 256K context (`config.json`, model cards); English; generation defaults `temperature: 1.0`, `top_p: 0.95`, EOS `[2, 11]` (`generation_config.json`). |
| Serving support | Model cards point to in-review vLLM PR `vllm-project/vllm#69214` / branch `fladhak/vllm@dory2-rebase-20261103` (per-request loop counts, last-loop KV caching, `loop_draft` self-speculation, prefix caching) and llama.cpp PR `ggml-org/llama.cpp#32766` / branch `shan18/llama.cpp@c7a2009584dce855eb7dece379010e89f1ceb521` (GGUF). |
| Checkpoint weight contract | `model.safetensors.index.json` has 774 tensor names: `model.embed_tokens.weight`, `lm_head.weight`, `model.norm_f.weight`; per-layer `model.layers.{i}.norm.weight` and `mixer.*`; global `model.state_update.{proj.weight,proj.bias,base_alpha_raw}`, `model.loop_conditioner.mlp.{0,2}.{weight,bias}`, `model.loop_seam.{input_mix,entry_beta,entry_gamma,entry_norm,exit_gate}.*`; and `loop_conditioning.{gamma_head,beta_head,gate_head,adapter_gate,down_proj,up_proj}` present on all 38 layers 14–51 only (not on input layers 0–13). |

## 2. Loop mechanics (paper Eqs. 2–4, §3.1–3.3; `dory2.0` Architecture)

Let `h_in = I(Emb(x))` from the input block, and initialize the recurrent state `s_0 = h_in`.

- **Re-injection:** every loop `i = 1..k` computes `s̃_i = s_{i-1} + h_in` and passes the result
  (with conditioning) through the shared recurrent block `R_θ` to get `r_i`.
- **Adaptive-delta update:**
  `s_i = s_{i-1} + (π_i + g_exit(c_i)) ⊙ β_i ⊙ (r_i - s_{i-1})`, where
  `β_i = σ(W_β s̃_i + b_β) ⊙ softplus(γ)`, `π_1 = 1`, `π_{i>1} = 0`.
  `W_β`, `b_β`, `γ` are shared across loops (`model.state_update.*`); the gate is computed from
  the unmodulated `s̃_i`. Paper initialization: `W_β = 0`, `b_β = 0`, `γ = 0`, giving initial
  step size ≈ 0.35. The paper's ablation calls adaptive-delta the only update rule that matches
  the non-recurrent baseline at `k=1` (§6.1); parameter-free "replace" and "residual" perform
  worse.
- **Loop conditioning:** `τ_i = i/k`, `κ = k/K` (training maximum `K=4`),
  `c_i = MLP(concat[φ(τ_i), φ(κ)])` with sinusoidal `φ` and 256-d hidden conditioning.
  Input block is unconditioned; recurrent layers receive `c_i`; output block receives `c_k`.
- **Per-layer modulation:** each recurrent/output layer has its own conditioning weights
  (shared across loops), giving
  `x̃ = (1 + λ(c_i)) ⊙ RMSNorm(x) + μ(c_i)`,
  `x̂ = x̃ + A(g(c_i) ⊙ B x̃)`,
  `y = x + (1 + ω(c_i)) ⊙ f(x̂)`.
  Here `λ, μ, ω, g` are linear heads of `c_i`; `B`, `A` are low-rank projections of rank
  `loop_adapter_rank = 256` (`down_proj`, `up_proj`; heads `gamma_head`, `beta_head`,
  `gate_head`, `adapter_gate` in the weight map).
- **Entry / exit modulation:** from loop 2 onward, entry modulation renormalizes
  `z_i = (1 + λ_e(c_i)) ⊙ RMSNorm(s̃_i) + μ_e(c_i) + η(c_i) ⊙ h_in` (`loop_seam.entry_*`,
  `loop_seam.input_mix`), while `z_1 = s̃_1 = 2 h_in`. At exit, the loop-dependent exit gate
  `g_exit(c_i)` (`loop_seam.exit_gate`) scales the adaptive-delta step.
- **Shared vs per-loop weights:** block weights, gate weights, and conditioning-modulation
  weights are shared across loops; only `c_i` (hence head outputs) changes per loop. Looping adds
  no parameters. Conditioning adds 155.6M params = 3.94% of the Koi-4B backbone (paper §A.4).
  The paper notes `c_i` depends only on `(i, k)`, so conditioning vectors and derived head
  outputs can be precomputed at inference.
- **Zero-init identity:** conditioning heads are zero-initialized when introduced at the
  mixed-depth switch, so layer modulation is the identity, loop 1 reproduces the one-loop
  checkpoint update, and later loops leave the state unchanged via zero exit factors (exact
  arithmetic). This is the property to test if SnapMind implements a looped model.

## 3. Inference-specific features

**(a) Last-loop KV caching.**
Default `per_loop` keeps a separate attention KV cache for each loop, so recurrent attention
layers multiply KV memory by `k` (2.5× at `k=4` for the 3 recurrent attention layers; 7.5 GiB vs
3.0 GiB per 128K-token request in BF16 — paper §5.3). `last_loop` keeps one cache per recurrent
attention layer; each loop overwrites the current token's keys/values, and later tokens attend to
earlier tokens through their **final-loop** keys/values. Attention KV memory stays at the
one-loop footprint for any `k` with no retraining. Cost: about 1.4 points average over the 10
benchmarks at `k=4` per the landing page figure; paper §5.3 says score reductions range 0–3% and
output tokens fall on 9/10 benchmarks. GDP layers still keep one fixed-size state per loop, which
does not grow with context (paper: <25 MiB per request at `k=4`). Model card: works with both
per-loop and last-loop modes; prefix-cache entries are kept separate per loop count.

**(b) Self-speculative decoding.**
Same checkpoint for drafter and verifier: draft tokens one at a time at 1 loop, verify them in
one pass at the request's loop count (4 in the landing example). The input block is unconditioned
and computes the same result at every loop count, so the verifier reads the drafter's input-block
KV caches instead of keeping its own (slower, separate only by `draft_loops < n_recurrent_loops`;
model card `--speculative-config '{"method": "loop_draft", "num_speculative_tokens": 3,
"draft_loops": 1}'`). Landing page reports ~4 tokens yielded per pass on average (including the
verifier's own token), 1.73× decode throughput vs 4-loop without speculation at batch 1 for 1K
prompts and 1.78× for 8K prompts (shrinking to 1.29×/1.45× at batch 64), with rejection sampling
preserving the four-loop output distribution. Note a small source discrepancy: landing prose says
"drafts four tokens" while the vLLM example sets `num_speculative_tokens: 3` (3 drafts + 1 bonus
= 4 tokens); mark the exact draft count as source-dependent.

**(c) Elastic inference compute per request.**
Loop count is chosen per request from `{1,2,3,4}` against one checkpoint; model cards recommend
2 as a default starting point, 1 for minimum per-token compute, 4 for accuracy. Higher loops also
reduce generated tokens (landing: 34% fewer at 2 loops, 42% at 3, 44% at 4 vs 1; paper Koi-4B:
21.8%/29.5%/32.7% relative output-token reduction). The config field is `n_recurrent_loops` (and
vLLM overrides it per server/request; llama.cpp exposes `dory2.num_loops` and
`dory2.recurrent_kv_cache_mode` as KV overrides).

## 4. Gated DeltaProduct (GDP) layers

At a primitive level a GDP layer is a **linear-attention / gated delta-rule recurrent mixer**:
it maintains a fixed-size state per head and updates it token by token with a gated delta
(Householder-product) transition, emitting an output from the current state and input. It is
not dot-product attention over a growing key/value sequence: cost per token and state memory are
constant with context length (landing Architecture; paper §4.1 cites Siems et al. 2025,
*DeltaProduct: improving state-tracking in linear RNNs via Householder products*). In Dory2.0
each GDP mixer has projections `q_proj`, `k_proj`, `v_proj`, `z_proj` (output gate), `a_proj`,
`b_proj`, `conv1d`, `dt_bias`, `A_log`, `norm`, `out_proj`, with `linear_num_householder: 3`
and config dimensions above (`config.json`, weight map). The paper says GDP replaces Mamba-2
layers in the Nemotron 3 Nano hybrid layout; Dory1.0 instead used sliding-window + full
attention (`dory2.0` "What's New").

How it relates to SnapMind:

- SnapMind has **attention-cache** mechanisms: `GQA`, `MLA` (`snapmind/layers/attention/`),
  `SlidingWindowKVCache` (`snapmind/kv_cache/sliding_window.py`), `PagedKVCache`, `TieredPagedKVCache`
  and lookahead sparse indexer (`snapmind/kv_cache/tiered.py`, `snapmind/layers/indexer/lookahead.py`).
  All store per-token KV state (possibly compressed/windowed/tiered); none is a fixed-size
  recurrent state.
- `AttentionABC` (`snapmind/layers/attention/base.py`) returns `(output, attn_weights)` and takes
  a `kv_cache` dict (`{"k", "v"}` live tensors). `TransformerBlock`/`LlamaTransformerBlock` build
  causal masks from cached `k` length. GDP has no per-token KV tensor and no attention weights,
  and needs a per-loop recurrent state, so forcing it into `AttentionABC`/`KVCacheABC` would be
  invasive and misleading. If added, it belongs as a model-internal mixer (or a small new
  `MixerABC` / recurrent-state contract) rather than an attention plugin.

## 5. Training recipe parts relevant to an inference framework

All of this is **training**, out of scope for SnapMind's inference core (SnapMind has no training
loop, optimizer, or gradient code). It is relevant only to explain checkpoint behavior and to
choose serving fixtures.

| Recipe part | What the sources say | In scope for SnapMind? |
|---|---|---|
| Delayed mixed depth | Pretrain one loop for first 3.5T of 7T tokens, then mix `k∈{1..4}` for the remaining 3.5T (landing); paper Koi-4B switches at 50%, estimated 1.31× layer-execution cost (paper §A.4). Conditioning added at the switch with zero init. | No. Serving only needs `k` support; mention in model note/fixture conditions. |
| One-loop rank override | Rotating 10% of data-parallel ranks run `k=1` every microbatch; nominal `p1=0.325`, mean `k=2.35` (`dory2.0` Training; paper §3.2, Eq. 3). | No. Explains why `k=1` is near parity; do not claim SnapMind can reproduce it. |
| Loop curriculum | RLVR rolls out prompts split `k=1,2,3,4` in 4:1:1:1 ratio, biasing harder prompts to more loops via `ρ_j = α q_j + (1-α)u_j`, `α=0.3` (landing). | No. Training-only. |
| Depth distillation | Landing only: on-policy distillation from the same model at higher loop count `k'=k+1` (depth ladder `k=1,2,3` taught by `2,3,4`; `k'=4` frozen), using `δ_t = log p^(k')(y_t|...) - log p^(k)(y_t|...)`; one-loop 13-benchmark average 38.5→43.3, gap 1→4 loops 19.6→15.3. Paper v1 (ELR/Koi-4B) does not contain a depth-distillation section. | No. Training-only; useful only to know a checkpoint's loop behavior may be deliberately narrowed at low loops. |
| MoE route replay | Reuse first-loop expert routes on later loops; 11.7% faster mixed-depth updates (paper §3.4, §4.3). | No. Dory2.0 4B is dense (no MoE layers). |
| Long-context / RL stack | 7T tokens, 50B context extension to 256K, SFT 4 epochs, 200 steps asynchronous GRPO in NeMo RL, 215 datasets (landing; model cards). | No. Do not import training/RL dependencies or attempt to reproduce. |

## 6. Ideas SnapMind could pull from, ranked

### 1. Per-request loop count + looped-model seam — **High value, medium effort**

**What Dory2.0 does.** One checkpoint serves `k ∈ {1..4}`; loop count is selected per request
(model card vLLM section; `config.json` `n_recurrent_loops`; llama.cpp `dory2.num_loops`). The
model executes input block once, recurrent block `k` times, output block once, with state
update/conditioning between loops (paper §3).

**Why SnapMind.** SnapMind has no model family with repeated blocks: every model in
`snapmind/models/` (`gpt2.py`, `llama.py`, `mistral.py`) runs a flat `nn.ModuleList` once, and
`GenerateEngine.generate(prompt, max_tokens, temperature, **sampler_kwargs)`
(`snapmind/engine/generate.py`) has no per-request model controls beyond sampling; the OpenAI
request (`snapmind/serving/openai_api.py: ChatRequest`) has no loop/compute field. But SnapMind's
"per-file model architecture" convention (ADR 002) and `BaseModelABC` are a natural home for a
`models/dory2.py` (or a generic `LoopedModel` wrapper) with optional loop count.

**Adaptation.**
- Extend `BaseModelABC.forward(tokens, kv_cache=None, position_ids=None)` usage compatibly:
  looped model accepts an optional `loop_count: int | None = None` (default from config or
  request); `GenerateEngine.generate(..., loop_count=None)` passes it through prefill/decode
  and speculative verification. Do **not** stuff it into `**sampler_kwargs` (those go to
  `SamplerABC.sample`). Add it to `ChatRequest` as an optional field in `openai_api.py`.
- Add looped fields to `ModelConfig` (`snapmind/core/config.py`) with defaults so existing
  configs are unaffected: `n_input_layers`, `n_recurrent_layers`, `n_output_layers`,
  `n_recurrent_loops`, `loop_conditioning_hidden_size`, `loop_conditioning_max_loops`,
  `loop_adapter_rank`, `loop_input_mixing`, `layer_types`, `recurrent_kv_cache_mode`.
  `ModelConfig` is already the single flat dataclass flowing through the system; keep optional
  fields minimal and validate `n_layers == n_input+n_recurrent+n_output` for looped models.
- Register a `dory2` `SupportedArchitecture` entry in the new model file with `hf_repo` and a
  `_remap_dory2` in `snapmind/loaders/safetensors.py` matching the weight names in §1
  (`SafetensorsLoader` already handles sharded `model.safetensors.index.json`). The HF repos
  have no model code, so equations come from paper §3; weight map comes from the index JSON.
- **Risk / cost:** actual Dory2.0 weights require GDP layers (below) and 4B BF16 memory; a
  random-weight tiny looped fixture is still useful to test `k` plumbing, memory scaling, and
  equivalence properties. Do not claim any accuracy benefit without real weights. Resolve
  `loop_count` per request in the server/CLI (not only a global setting), validate against
  `n_recurrent_loops` (1..4), and add a `loop_count` column to benchmark provenance
  (`scripts/benchmark.py`) so results from different `k` are not mixed.

### 2. Last-loop KV caching — **High value, medium-high effort; needs a cache-capability decision**

**What Dory2.0 does.** One attention KV cache per recurrent layer shared by all loops; each loop
overwrites the current token's keys/values, so later tokens attend to earlier tokens' final-loop
KV (paper §3.4, §5.3; landing; model card `recurrent_kv_cache_mode: "last_loop"`). Keeps
attention KV memory at one-loop size; ~1.4-point average cost at `k=4` in release figure.

**Why SnapMind.** `KVCacheABC` (`snapmind/kv_cache/base.py`) has
`store(layer_idx, key, value, seq_pos)`, `fetch(layer_idx)`, `evict`, `reset`, `layer_dicts`.
- `NaiveKVCache.store` **ignores `seq_pos`** and always concatenates (`snapmind/kv_cache/naive.py`);
  `PagedKVCache.store` appends at `self._slot_counts[layer_idx]` and assigns fresh slots
  (`snapmind/kv_cache/paged.py`); `SlidingWindowKVCache` also appends and trims.
  `TieredPagedKVCache.store` appends per `seq_pos` into chunks but does not overwrite existing
  slots.
- Worse for naive reuse: `GQA.forward` and `MLA.forward` do not call `store/fetch` at all in the
  current engine path; they read `kv_cache["k"]/["v"]` and write back concat results, because
  `GenerateEngine._make_kv_cache()` returns live `layer_dicts()` (`generate.py`). So last-loop
  behavior is not just "call store twice" — it changes how layer wiring reuses the same live
  dict across loops and overwrites positions.
- `PrefixCache` (`snapmind/kv_cache/prefix.py`) keys only the token path (`_chain_hash`), not
  loop count; Dory2.0 model card explicitly keeps prefix-cache entries separate per loop count.

**Adaptation.** Prefer model/layer wiring + an **optional capability**, not a breaking change to
`KVCacheABC`:
- Add an optional `LastLoopKVCache`-style option or optional `overwrite: bool = False` on
  `store`? Changing the ABC breaks all plugin contract tests; instead follow the
  `CheckpointableKVCacheABC` pattern: a separate optional ABC/mixin (e.g.
  `PositionWritableKVCacheABC` with `write_slots(layer_idx, key, value, positions)`) or a
  model-level `last_loop` path that keeps the live `{k,v}` dict for recurrent attention layers,
  slices the cached tensors at `position_ids`, and writes new `k/v` in place.
- For `NaiveKVCache` this is straightforward (slice assign at positions); for `PagedKVCache`
  expose block-table lookup + overwrite without advancing `_slot_counts` (and decide whether
  block tables are shared across loops); leave unsupported caches failing loudly or falling back
  to per-loop.
- Key any prefix/checkpoint cache by `(loop_count, kv_mode)` as well as token path; Dory2.0 keeps
  prefix entries separate per loop count. Add property tests: `memory_usage()` at `k=4` equals
  `k=1` for last-loop mode; overwriting position `p` on loop `i` never changes other positions;
  per-loop vs last-loop outputs match if you explicitly replay the same final-loop KV.
- **Risk:** accuracy is a model property (requires real weights); in SnapMind this is an
  inference-mechanics feature. Without a looped model it is only a cache capability and test
  fixture.

### 3. Self-speculative decoding on the existing `SpeculatorABC` seam — **High value, medium cost, exploratory**

**What Dory2.0 does.** Same checkpoint drafts at lower loop count and verifies at request loop
count; verifier shares input-block KV because input block is unconditioned; rejection sampling
preserves the target distribution; 1.73–1.78× decode throughput at batch 1 (landing); vLLM
`loop_draft` with `draft_loops < n_recurrent_loops`.

**Why SnapMind.** SnapMind already has `SpeculatorABC` + `SPECULATOR` registry, `ModelSpeculator`
("model"), `accept_prefix`, and `GenerateEngine(..., speculator=..., speculative_tokens=...)`
(`snapmind/engine/speculative.py`, `generate.py`; ADR 016; experiment
`docs/experiments/speculative-decoding/`). Gaps relative to Dory2.0:
- `SpeculatorABC.propose(context_ids, count) -> list[int]` has no cache/state handle, so a
  same-checkpoint drafter cannot hand its input-block KV to the verifier; `ModelSpeculator`
  builds a **fresh dense cache** per call. Verification then runs the target forward on
  proposals; it has no way to adopt drafter's input-block cache or choose different loop counts
  for draft vs verify.
- `GenerateEngine` requires `GreedySampler` and `NaiveKVCache` and only implements greedy
  `accept_prefix`; stochastic rejection sampling preserving the target distribution is explicitly
  not implemented (see experiment README "What this does not show"). Verification's single
  forward batch assumes flat model layers; a looped model must run the recurrent block `k` times
  over proposal tokens.

**Adaptation.**
- Add `loop_count` to `model.forward` and to `GenerateEngine.generate`; add a
  `LoopSpeculator` (or extend `SpeculatorABC` with an optional cache-aware method such as
  `propose_with_state(context_ids, count, draft_loops)`) that uses the same model with
  `loop_count=draft_loops`. Draft budget is the number of speculative tokens (e.g. 3), not
  `k`; each verification pass evaluates the recurrent block at `loop_count=k` on the proposal
  batch and reuses the input-block KV produced by drafting.
- Initially implement greedy-only equivalence tests on a tiny looped model (draft=1, verify=4):
  accepted tokens must equal plain 4-loop greedy output; stop tokens never accepted. Then add a
  stochastic rejection-sampling acceptance rule matching target distribution (property test),
  gated behind a new sampler path, because SnapMind's current `accept_prefix` is greedy-only.
- **Risk / cost:** in pure Python the drafter still makes sequential calls plus a verification
  pass; SnapMind's own speculative experiment reports 9→11 calls for 8 tokens with no speed
  claim. Do not advertise speedup before benchmarking; pure-Python gains may be negative. Also
  multi-loop verification interacts with last-loop KV caching (supported by Dory2.0 card, both
  cache modes) and with `CheckpointableKVCacheABC` rollback (already available for naive/paged).

### 4. Loop conditioning + zero-init identity as a small reusable module — **Medium, direct if looped model exists**

**What Dory2.0 does.** `c_i = MLP([φ(τ_i); φ(κ)])`, 256-d hidden, per-layer heads for scale/shift,
low-rank adapter, output scale, entry modulation, and exit gate; zero-init gives identity at
startup (paper §3.3; landing "At initialization, conditioning changes nothing"). Weight names
`model.loop_conditioner.mlp.*`, `model.loop_seam.*`, per-layer `loop_conditioning.*`.

**Why SnapMind.** Small PyTorch module fits the "everything is a plugin" style without a new
registry (it is model-internal, not a swappable component). It makes a clean unit-testable
property: at initialization, conditioning is identity; loop 1 equals one-loop model; loops >1
leave state unchanged when exit gate is zero.

**Adaptation.** Put `LoopConditioner` (sinusoidal embedding + 2-layer MLP) and
`LoopModulation` heads in `snapmind/layers/` or the looped model file; unit tests with tiny
dimensions for exactly the three identity properties. Precompute `c_i` for `(i,k)` in the model
forward/generate pass. Keep it model-internal until a second looped family appears; do not add a
registry key prematurely.

### 5. Looped-model benchmark / experiment fixture — **Medium, low cost (measurement only)**

**What Dory2.0 provides.** Clear elastic compute metrics: latency/TTFT scales with `D_eff(k)`,
attention KV memory constant in last-loop mode, token-count effects; paper Appendix D reports
2.33× TTFT and 2.06× decode latency at 4 loops vs 1 for the 4B hybrid.

**Why SnapMind.** `docs/benchmarks/README.md` + `scripts/benchmark.py` measure TTFT/decode
tok/s/cache MB with random weights and provenance columns; `docs/experiments/README.md` requires
experiment/status/results.tsv/conditions and "What this does not show." A looped random-weight
fixture can verify memory formulas and `loop_count` overhead honestly; it cannot verify accuracy.

**Adaptation.** Add a tiny `dory2`/looped random-weight config (small `hidden_size`, few layers)
and a `docs/benchmarks/results/looped-k.tsv` or `docs/experiments/looped-inference/` entry with
`loop_count` and `recurrent_kv_cache_mode` in `conditions`; test that reported `memory_usage()`
matches the analytical per-loop/last-loop formula. Explicitly state what it does not show:
no quality improvement, no speed claim for speculative decoding, no real Dory2 weights.

### 6. GDP / fixed-state recurrent mixer — **Low for now, exploratory/invasive**

**What Dory2.0 does.** 23 of 52 layers are GDP fixed-state linear recurrent mixers; their state
does not grow with context (landing; paper §4.1, Table 4; config `linear_*`, Householder 3).

**Why SnapMind.** This is the biggest new primitive in the model, not just a loop wrapper.
SnapMind's `AttentionABC`, `TransformerBlock`, `KVCacheABC` all assume attention over KV.
Adding GDP means a new layer contract with per-layer recurrent state (per loop, per request),
conv1d state (`conv_kernel=4`) and state reset/update, plus weight remap. It is doable in pure
PyTorch for a tiny model, but it is a large plugin/architecture project and unneeded for
borrowing loop mechanics.

**Adaptation (if pursued later).** Implement GDP as model-internal mixer in `models/dory2.py`
(or a separate `RecurrentMixerABC` with `forward(x, state)` returning `(out, new_state)`),
keep state in the model/engine alongside `kv_cache` (not in `KVCacheABC`; optional
`state_dict` per layer/loop), and write reference-equation tests. Do not pretend a
Householder/delta recurrence is a drop-in `AttentionABC` plugin.

## 7. What NOT to copy

| Thing | Why not |
|---|---|
| CUDA / FlashAttention / vLLM (`loop_draft`, `dory2-rebase`) / llama.cpp kernels | SnapMind is pure Python + PyTorch (ADR 003). Use their configs/flags as documentation of intended semantics, not code or dependencies. |
| NVFP4/MXFP8 quantization and `quantization_allocation.json` | SnapMind is bf16/fp32; quantization is a separate concern and the NVFP4 repo says execution requires per-matrix serving qualification. |
| 256K context / `max_position_embeddings: 262144` | Training and long-context extension (50B tokens) are out of scope; SnapMind defaults should remain modest and configurable. |
| Megatron-LM / NeMo RL / GRPO / SFT / depth-distillation training stack | SnapMind is an inference framework; no training loop or optimizer. Do not add training dependencies or claim reproduction of depth-distillation numbers. |
| MoE route replay | Dory2.0 4B weights are dense (23 MLP layers); route replay is only relevant to the paper's 30B-A3B MoE experiment. |
| HF weights as a drop-in checkpoint | HF repos have no modeling code; weights need GDP + loop seam + loop conditioner + exact weight remap, and 4B memory. Do not claim SnapMind supports Dory2.0 until a model file and loader remap exist and are tested. |
| Benchmark accuracy claims (AIME25 74.8→94.6, SWE-bench 47.1→65.5, etc.) | Those are NVIDIA's harness/model results, not SnapMind measurements. A random-weight looped fixture in SnapMind shows nothing about accuracy. |
| "Looping gives free accuracy" | Looping adds compute proportional to `D_eff(k)`, costs ~1.4 points with last-loop KV in the release figure, and only helps checkpoints trained with ELR (adaptive-delta/mixed-depth/conditioning). A generic repeated-layer wrapper on an existing SnapMind model is not Dory2.0. |
| Loop count as a sampler kwarg / global-only setting | It is a model-execution parameter, not sampling; per-request is the point. Passing it through `**sampler_kwargs` would leak into sampler calls and break contract. |
| Rewriting `KVCacheABC` for last-loop caching | A breaking ABC change fails all plugin contract tests; follow the optional-capability pattern (`CheckpointableKVCacheABC` precedent) or model-layer wiring. |

## 8. Suggested next steps (small, sequenced)

| Step | Artifact | Effort |
|---|---|---|
| 1 | `docs/research/README.md` index row for this note | Tiny |
| 2 | ADR draft: "Looped models and per-request loop count" (loop count parameter, optional fields on `ModelConfig`, `forward(..., loop_count=None)`) | Small |
| 3 | Tiny random-weight looped fixture / experiment note under `docs/experiments/looped-inference/` (`status: pending`/`experimental`) with identity properties for `LoopConditioner` and `k` plumbing tests | Small–Medium |
| 4 | Last-loop KV capability: decide model-wiring vs optional cache ABC; implement for `NaiveKVCache` first; property tests for overwrite-by-position and 1-loop memory footprint | Medium |
| 5 | `LoopSpeculator` prototype on existing `SpeculatorABC` + greedy equivalence tests on tiny looped model; only then benchmark; keep stochastic rejection sampling as a separate property-tested step | Medium |
| 6 | GDP mixer + `models/dory2.py` + `_remap_dory2` only if real Dory2.0 checkpoint serving is a goal; otherwise stay with loop mechanics/fixture | Larger |

## Sources

**Primary (inspected 2026-12-23)**

- Landing page: <https://research.nvidia.com/labs/nemotron/dory2.0/> ("Dory2.0 4B: A Looped Language Model That Teaches Itself", published 2026-12-22; architecture equations, results, inference optimization, training recipe, depth-distillation section).
- Paper: <https://arxiv.org/abs/2610.12582> · HTML <https://arxiv.org/html/2610.12582v1> (`2610.12582v1`, submitted 2026-10-08; §2–§6, Appendix A.1/A.4, C.2, D) — *One Model to Loop Them All: Elastic Latent Recurrence for Language Models*.
- HF BF16 repo <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16> at commit `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be` (2026-12-22): `config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `model.safetensors.index.json`, `README.md`; API tree shows 21 files, no Python/modeling files.
- HF NVFP4 repo <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4> at commit `f022d0a377748caa0442ee6b008d2b7f1113a7d2` (2026-12-22): `config.json` (includes `recurrent_kv_cache_mode: "per_loop"` and quantization metadata), `generation_config.json`, `quantization_allocation.json`, `README.md`.
- HF GGUF repo <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF> at commit `a08b6fd522cfca5b2a5d63cb075073da944125c9` (2026-12-22): `README.md` (llama.cpp instructions/override keys); weights file listed but not downloaded.
- Model card serving references (not cloned): `vllm-project/vllm#69214`, branch `fladhak/vllm@dory2-rebase-20261103`; `ggml-org/llama.cpp#32766`, branch `shan18/llama.cpp@c7a2009584dce855eb7dece379010e89f1ceb521`.

**SnapMind (local files referenced)**

- `README.md`, `ARCHITECTURE.md`, `PLAN.md`, `MEMORY.md`, `docs/adr/README.md`, `docs/adr/003-pytorch-only-backend.md`, `docs/experiments/README.md`, `docs/experiments/speculative-decoding/README.md`, `docs/experiments/prefix-cache/README.md`, `docs/benchmarks/README.md`.
- `snapmind/core/config.py`, `snapmind/core/architecture.py`, `snapmind/models/base.py`, `snapmind/models/llama.py`, `snapmind/models/mistral.py`, `snapmind/layers/transformer_block.py`, `snapmind/layers/attention/base.py`, `snapmind/layers/attention/gqa.py`, `snapmind/layers/attention/mla.py`.
- `snapmind/engine/generate.py`, `snapmind/engine/decode.py`, `snapmind/engine/prefill.py`, `snapmind/engine/speculative.py`.
- `snapmind/kv_cache/base.py`, `snapmind/kv_cache/naive.py`, `snapmind/kv_cache/paged.py`, `snapmind/kv_cache/sliding_window.py`, `snapmind/kv_cache/tiered.py`, `snapmind/kv_cache/prefix.py`.
- `snapmind/loaders/safetensors.py`, `snapmind/serving/openai_api.py`, `snapmind/serving/cli.py`, `scripts/benchmark.py`.
