# GDP Mixer — implementation notes

- 2027-01-01: Phase 4 implemented on `feature/support-multiple-model-architectures`.
  - Equations and weight layout cross-checked against NVIDIA-NeMo/Automodel
    `dory2/gdp.py` and `tests/unit_tests/models/dory2/fixtures/generate_reference.py`
    (Apache-2.0, GitHub main checked 2027-01-01); `docs/research/dory2.md` pinned the
    `linear_*` config fields and weight contract.
  - Conv state is `(B, width-1, conv_dim)` pre-conv rows; causal depthwise conv is
    computed as a width-term shifted-sum loop (works in bf16 without relying on
    Conv1d bf16 kernels).
  - Recurrence state is `(B, hv, kd, vd)`; per token: decay `exp(g)`, then `m` delta
    updates with repeated key heads (`hv/hk` value heads per key head), then readout
    with `q / sqrt(kd)`.
  - Output gate `z_proj` uses the pre-conv hidden input, matching the reference; `a`
    and `b` projections also take the pre-conv hidden input.
  - `HybridBlock` selects GDP via `ModelConfig.linear_attention_type == "gdp"` and
    `ModelConfig.gdp`; otherwise the reference `LinearAttentionMixer` stays default.
  - Planner state bytes for `tiny-hybrid-gdp`: 736 fp32 elements = 2944 bytes
    (recurrent 256 + conv 480), verified on meta device.
- Follow-ups: Phase 5 Dory2 model file/loop seam/loader remap; optional vectorized
  chunked GDP for speed (not required for research correctness).
