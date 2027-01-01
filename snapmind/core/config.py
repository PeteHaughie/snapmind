# ─── SECTION: Config ────────────────────────────────────
from dataclasses import asdict, dataclass, field


# ANCHOR: LoFARConfig
@dataclass
class LoFARConfig:
    """Configuration for the LoFaR (Low-Frequency Far-field RoPE) encoding.

    Mirrors arXiv:2612.50938: near-field window L_n, first low-frequency band
    j_s (low bands are j >= j_s), far-field sink-pivot strength c, offset
    delta (in sqrt(d) logit units), sink count n_s, and the model's training
    length L used by Eq. 8.  Values are model-specific in the paper; defaults
    match the Llama-3-8B setting from Table 7.
    """

    window_near: int = 1024
    """Near-field window L_n; far-field keys have distance > window_near."""
    first_low_band: int = 32
    """First low-frequency RoPE band index j_s (bands j >= j_s are kept far)."""
    strength_c: float = 1.0
    """Sink-pivot scaling strength c in Eq. 8."""
    offset_delta: float = 2.0
    """Far-field pivot offset delta (paper: pivot b(m) - delta * sqrt(d))."""
    num_sinks: int = 128
    """Number of leading sink tokens n_s used as the logit reference."""
    training_length: int = 8192
    """Model training window L used in lambda(m) = 1 + c(max(1, ln m / ln L) - 1)."""


# ENDANCHOR: LoFARConfig


# ANCHOR: LayerSpec
@dataclass(frozen=True)
class LayerSpec:
    """Per-layer mixer/FFN descriptor used by :attr:`ModelConfig.layer_types`.

    ``attention`` is one of ``"full_attention"``, ``"sliding_attention"``,
    ``"linear_attention"`` (fixed-state, no KV cache), or ``"none"``.
    ``ffn`` is one of ``"dense"`` or ``"moe"``.
    """

    attention: str = "full_attention"
    ffn: str = "dense"

    def __post_init__(self) -> None:
        if self.attention not in ATTENTION_KINDS:
            raise ValueError(
                f"unknown layer attention kind '{self.attention}'; expected one of {ATTENTION_KINDS}"
            )
        if self.ffn not in FFN_KINDS:
            raise ValueError(f"unknown layer ffn kind '{self.ffn}'; expected one of {FFN_KINDS}")


ATTENTION_KINDS: tuple[str, ...] = ("full_attention", "sliding_attention", "linear_attention", "none")
FFN_KINDS: tuple[str, ...] = ("dense", "moe")

_LAYER_SHORTHANDS: dict[str, LayerSpec] = {
    "dense": LayerSpec("full_attention", "dense"),
    "moe": LayerSpec("full_attention", "moe"),
    "full_attention": LayerSpec("full_attention", "dense"),
    "sliding_attention": LayerSpec("sliding_attention", "dense"),
    "linear_attention": LayerSpec("linear_attention", "dense"),
    "mlp": LayerSpec("none", "dense"),
}


def resolve_layer_spec(entry: "LayerSpec | str | dict") -> LayerSpec:
    """Normalize a ``layer_types`` entry (shorthand string, dict, or LayerSpec)."""
    if isinstance(entry, LayerSpec):
        return entry
    if isinstance(entry, str):
        if entry in _LAYER_SHORTHANDS:
            return _LAYER_SHORTHANDS[entry]
        raise ValueError(f"unknown layer type '{entry}'; expected one of {sorted(_LAYER_SHORTHANDS)}")
    if isinstance(entry, dict):
        return LayerSpec(**entry)
    raise TypeError(f"layer_types entries must be LayerSpec, str, or dict; got {type(entry).__name__}")


# ENDANCHOR: LayerSpec


# ANCHOR: GDPConfig
@dataclass
class GDPConfig:
    """Configuration for the Gated DeltaProduct (GDP) fixed-state mixer.

    Field names mirror Dory2.0's ``linear_*`` config keys:
    ``linear_num_value_heads``, ``linear_value_head_dim``,
    ``linear_num_key_heads``, ``linear_key_head_dim``,
    ``linear_conv_kernel_dim``, ``linear_num_householder``.
    """

    num_value_heads: int = 96
    value_head_dim: int = 32
    num_key_heads: int = 8
    key_head_dim: int = 64
    conv_kernel_dim: int = 4
    num_householder: int = 3

    def __post_init__(self) -> None:
        if self.num_value_heads <= 0 or self.num_key_heads <= 0:
            raise ValueError("num_value_heads and num_key_heads must be > 0")
        if self.num_value_heads % self.num_key_heads != 0:
            raise ValueError("num_value_heads must be a multiple of num_key_heads")
        if self.value_head_dim <= 0 or self.key_head_dim <= 0:
            raise ValueError("head dims must be > 0")
        if self.conv_kernel_dim <= 0 or self.num_householder <= 0:
            raise ValueError("conv_kernel_dim and num_householder must be > 0")


# ENDANCHOR: GDPConfig


# ANCHOR: MoEConfig
@dataclass
class MoEConfig:
    """Configuration for mixture-of-experts feed-forward layers.

    ``n_experts == 0`` means no MoE routing is configured (dense models ignore
    this block).  Field semantics follow standard top-k token-choice MoE
    checkpoints: ``top_k`` routed experts per token, optional ``norm_topk_prob``
    and ``routed_scaling_factor``, and ``shared_experts`` always-on experts.
    """

    n_experts: int = 0
    top_k: int = 2
    d_expert: int | None = None
    router_type: str = "topk_softmax"
    norm_topk_prob: bool = False
    routed_scaling_factor: float = 1.0
    shared_experts: int = 0

    def __post_init__(self) -> None:
        if self.n_experts < 0:
            raise ValueError("n_experts must be >= 0")
        if self.n_experts > 0 and not (1 <= self.top_k <= self.n_experts):
            raise ValueError(f"top_k must be in [1, n_experts]; got top_k={self.top_k}, n_experts={self.n_experts}")
        if self.shared_experts < 0:
            raise ValueError("shared_experts must be >= 0")


# ENDANCHOR: MoEConfig


# ANCHOR: ModelConfig
@dataclass
class ModelConfig:
    """Hyperparameters for a transformer model architecture.

    Fields map to standard transformer config keys (d_model, n_heads, n_layers, …).
    ``d_ff`` and ``n_kv_heads`` default from ``d_model`` and ``n_heads`` respectively.
    """

    model_type: str = "llama"
    d_model: int = 4096
    n_heads: int = 32
    n_kv_heads: int | None = None
    n_layers: int = 32
    d_ff: int | None = None
    vocab_size: int = 32000
    max_seq_len: int = 8192
    norm_eps: float = 1e-5
    attention_type: str = "sdpa"
    pe_type: str = "rope"
    norm_type: str = "rmsnorm"
    activation_type: str = "silu"
    kv_cache_type: str = "naive"
    dropout: float = 0.0
    rope_theta: float = 10000.0
    head_dim: int | None = None
    tie_word_embeddings: bool = False
    window_size: int = 4096
    qk_norm: bool = False
    """Apply per-head RMSNorm to Q and K before positional encoding (Qwen3/OLMoE style)."""
    lofar_config: LoFARConfig = field(default_factory=LoFARConfig)
    feed_forward_type: str = ""
    """FFN registry key (e.g. ``"dense"``, ``"gated"``, ``"moe"``); empty means the model family default."""
    linear_attention_type: str = ""
    """Fixed-state mixer kind for ``linear_attention`` layers: ``""`` (reference linear) or ``"gdp"``."""
    gdp: GDPConfig = field(default_factory=GDPConfig)
    """Gated DeltaProduct mixer dimensions; used when ``linear_attention_type == "gdp"``."""
    moe: MoEConfig = field(default_factory=MoEConfig)
    """MoE settings; used when a layer's FFN kind is ``"moe"``."""
    layer_types: tuple[LayerSpec | str | dict, ...] = ()
    """Optional per-layer descriptors; empty means every layer is the family default."""
    n_input_layers: int = 0
    n_recurrent_layers: int = 0
    n_output_layers: int = 0
    n_recurrent_loops: int = 1
    loop_conditioning_hidden_size: int = 0
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 0
    loop_input_mixing: bool = True
    recurrent_kv_cache_mode: str = "last_loop"
    """Looped models: KV cache mode for recurrent attention (``"last_loop"``)."""

    def __post_init__(self):
        if self.d_ff is None:
            self.d_ff = self.d_model * 4
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads

    def to_dict(self) -> dict:
        """Serialize to a plain dict (via ``dataclasses.asdict``)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict):
        """Deserialize from a plain dict."""
        payload = dict(data)
        if isinstance(payload.get("lofar_config"), dict):
            payload["lofar_config"] = LoFARConfig(**payload["lofar_config"])
        if isinstance(payload.get("moe"), dict):
            payload["moe"] = MoEConfig(**payload["moe"])
        if isinstance(payload.get("gdp"), dict):
            payload["gdp"] = GDPConfig(**payload["gdp"])
        if payload.get("layer_types") is not None:
            payload["layer_types"] = tuple(
                LayerSpec(**entry) if isinstance(entry, dict) else entry
                for entry in payload["layer_types"]
            )
        return cls(**payload)


# ANCHOR: resolved_layer_types
def resolved_layer_types(cfg: ModelConfig) -> tuple[LayerSpec, ...]:
    """Return one :class:`LayerSpec` per layer, validating explicit ``layer_types``."""
    if cfg.layer_types:
        if len(cfg.layer_types) != cfg.n_layers:
            raise ValueError(
                f"layer_types has {len(cfg.layer_types)} entries but n_layers={cfg.n_layers}"
            )
        return tuple(resolve_layer_spec(entry) for entry in cfg.layer_types)
    default_ffn = "moe" if cfg.feed_forward_type == "moe" else "dense"
    return (LayerSpec(attention="full_attention", ffn=default_ffn),) * cfg.n_layers


def layer_has_kv(spec: LayerSpec) -> bool:
    """Whether a layer with *spec* owns a growing key/value cache."""
    return spec.attention in ("full_attention", "sliding_attention")


def num_kv_layers(cfg: ModelConfig) -> int:
    """Number of layers that allocate a KV cache."""
    return sum(1 for spec in resolved_layer_types(cfg) if layer_has_kv(spec))


# ENDANCHOR: resolved_layer_types


# ANCHOR: KVCacheConfig
@dataclass
class KVCacheConfig:
    """Configuration for KV cache allocation and device placement."""

    max_seq_len: int = 8192
    dtype: str = "bfloat16"
    device: str = "auto"


# ENDANCHOR: KVCacheConfig


# ANCHOR: EmbedKVConfig
@dataclass
class EmbedKVConfig:
    """Configuration for the EmbedKV embedded KV-cache transform codec.

    Mirrors the hyperparameters in the EmbedKV paper (arXiv:2612.30841):
    sink tokens, token-axis DCT pages, recency bands, dead-zone bit planes,
    and distortion/sensitivity weighting.  ``sensitivity_weights`` maps
    ``"<layer_idx>:<k|v>"`` (or just ``"k"``/``"v"``) to a raw measured
    end-to-end sensitivity; the codec applies ``sensitivity_gamma`` and, when
    ``normalize_sensitivity`` is true, normalizes the sensitivities to mean 1.
    """

    sink_tokens: int = 4
    """Leading tokens kept raw (paper: 4 attention-sink tokens)."""
    token_page_size: int = 512
    """Token-axis DCT page size P (paper: 512, with partial final page)."""
    recency_band_sizes: tuple[int, ...] = (32, 96, 384)
    """Recency bands counted backwards from the end of the coded tokens."""
    recency_band_weights: tuple[float, ...] = (1.0, 1.0, 1.0)
    """Distortion weights applied on top of w_tau for each recency band.

    The paper reports calibrated geometric-mean relative sensitivities of
    roughly (21, 12, 6) for Qwen2.5-7B; the generic default is unweighted.
    """
    base_step: float = 2.0 ** -10
    """Finest dead-zone step Delta_0 (paper: 2^-10)."""
    max_planes: int = 20
    """Maximum number of bit planes coded per coding unit (paper: 20)."""
    sensitivity_gamma: float = 0.5
    """Exponent gamma applied to measured tensor sensitivities (paper: 1/2)."""
    sensitivity_weights: dict[str, float] = field(default_factory=dict)
    """Optional measured sensitivities keyed by ``"<layer>:<k|v>"``."""
    normalize_sensitivity: bool = True
    """Normalize provided sensitivities to mean one across all tensors."""
# ENDANCHOR: EmbedKVConfig


# ANCHOR: SamplingConfig
@dataclass
class SamplingConfig:
    """Configuration for token sampling and generation length."""

    temperature: float = 1.0
    max_tokens: int = 100
    top_k: int | None = None
    top_p: float | None = None
    mirostat_tau: float | None = None
    mirostat_learning_rate: float | None = None


# ENDANCHOR: SamplingConfig


# ANCHOR: EngineConfig
@dataclass
class IndexerConfig:
    """Configuration for the lookahead sparse attention indexer."""

    indexer_type: str = ""
    """Key into the INDEXER registry. Empty string disables the indexer."""
    indexer_layers: tuple[int, ...] = (10, 12, 20)
    """Transformer layers whose hidden states feed the indexer."""
    indexer_interval: int = 64
    """Decode steps between indexer evaluations (τ in the paper)."""
    score_threshold: float = 0.5
    """Sigmoid threshold: chunks scoring >= threshold are hot."""
    score_k: int = 0
    """If > 0, keep only top-k chunks by score (alternative to threshold)."""
    kv_lora_rank: int = 512
    """Compressed KV dimension (matches MLA's kv_lora_rank)."""


@dataclass
class EngineConfig:
    """Configuration for the prefill-decode engine pipeline."""

    max_batch_tokens: int = 4096
    device: str = "auto"
    dtype: str = "bfloat16"
    max_tokens: int = 100
    loop_count: int | None = None
    """Default per-request loop count for looped models; ``None`` leaves it to the model."""


# ENDANCHOR: EngineConfig


# ANCHOR: JITDrafterConfig
@dataclass
class JITDrafterConfig:
    """Configuration for the Just-in-Time (JIT) kernel-ridge speculative drafter.

    Mirrors the paper's hyperparameters (arXiv:2612.35758, Sec. 6.1):
    ridge coefficient lambda, pair budget omega (default 2 * hidden size),
    draft depth gamma, and prompt-calibrated token scale beta / kernel
    bandwidth sigma^2 / amplitude alpha.  Any calibration field left ``None``
    is computed from the prompt and embedding table (as in the paper).
    """

    ridge_lambda: float = 100.0
    """Ridge regularization lambda (paper: 100)."""
    budget: int | None = None
    """Maximum number of retained training pairs omega; None means 2 * hidden_size."""
    accepted_quota: int | None = None
    """Maximum accepted-queue pairs; None means floor(omega * accepted_quota_fraction)."""
    accepted_quota_fraction: float = 0.5
    """Accepted-pair share of the budget (paper: s_accepted <= omega / 2)."""
    draft_length: int = 6
    """Number of draft tokens per speculative step (paper evaluates gamma in {4, 6, 8})."""
    token_scale: float | None = None
    """Token embedding scale beta; None computes it from prompt features and embeddings."""
    bandwidth_sq: float | None = None
    """Gaussian bandwidth sigma^2; None computes it from the prompt input pairs."""
    kernel_amplitude: float | None = None
    """Gaussian kernel amplitude alpha; None computes it from the prompt input pairs."""
    use_rejected_pairs: bool = True
    """Include rejected tree edges as training pairs (paper ablation: two queues)."""


# ENDANCHOR: JITDrafterConfig


# ANCHOR: PendConfig
@dataclass
class PendConfig:
    """Configuration for the PEND concurrent relaxed speculative verifier.

    Paper defaults are task-specific for ``tau_r`` and ``lambda_z``; the
    paper fixes ``w_max=8``, ``tau_d=0.15`` and ``z0=1.00`` globally.  The
    defaults below use the GSM8K operating point (tau_r=0.73, lambda_z=1.50)
    and can be overridden per task (paper operating points: HumanEval+
    tau_r=0.90/lambda_z=2.50, HotpotQA 0.72/2.00, MT-Bench 0.75/1.50).
    """

    tau_r: float = 0.73
    """Local admission threshold for target-relative disagreement r_t."""
    lambda_z: float = 1.50
    """Scaling lambda_Z of the required continuation evidence mass."""
    tau_d: float = 0.15
    """Continuation-disagreement completion threshold tau_D."""
    z0: float = 1.0
    """Base continuation evidence requirement Z_0."""
    w_max: int = 8
    """Maximum number of continuation positions examined after the anchor."""
    epsilon: float = 1e-8
    """Numerical stabilizer epsilon in normalized continuation disagreement."""


# ENDANCHOR: PendConfig


# ANCHOR: SieveConfig
@dataclass
class SieveConfig:
    """Configuration for the SIEVE query-induced sparse-attention KV index.

    Mirrors arXiv:2612.40324 Algorithm 1 / Table 13:
    query moments use the last ``query_moment_tokens`` queries; the robust
    metric ridge is ``ridge_rho``; target-term weight is ``target_gamma``;
    the indexed region is split into ``num_segments`` segments, each clustered
    with one cluster per ``keys_per_cluster`` keys using ``lloyd_iterations``
    alternations and ``cg_iterations`` conjugate-gradient steps per centroid.
    """

    query_moment_tokens: int = 100
    """Number of recent queries used to estimate query mean/second moment (T0)."""
    ridge_rho: float = 10.0
    """Robust metric ridge rho in Sigma_rho = Sigma + (rho/d) tr(Sigma) I."""
    target_gamma: float = 2.0
    """Weight gamma of the key-importance target term in the assignment cost."""
    num_segments: int = 16
    """Number of independently clustered segments per indexed region."""
    keys_per_cluster: int = 16
    """Average number of keys per cluster (one cluster per this many keys)."""
    lloyd_iterations: int = 10
    """Number of Lloyd assignment/centroid alternations per segment."""
    cg_iterations: int = 6
    """Conjugate-gradient iterations per centroid update (paper: 6)."""
    estimation_zone_fraction: float = 0.232
    """Share of clusters ranked after retrieval used in the estimation zone."""


# ENDANCHOR: SieveConfig
# ─── ENDSECTION: Config ─────────────────────────────────
