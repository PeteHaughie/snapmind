# ─── SECTION: OLMoE Model ────────────────────────────────
from snapmind.core.architecture import ARCHITECTURE, SupportedArchitecture
from snapmind.core.config import MoEConfig
from snapmind.models.llama import LlamaModel


# ANCHOR: OlmoeModel
class OlmoeModel(LlamaModel):
    """OLMoE-style decoder: Llama block stack with QK-norm and sparse MoE FFN.

    Every layer uses full attention (GQA), pre-norm RMSNorm, RoPE, per-head
    Q/K RMSNorm, and a top-k softmax sparse MoE feed-forward (OLMoE-1B-7B:
    64 experts, top-8, no shared expert).
    """


# ENDANCHOR: OlmoeModel


ARCHITECTURE.register(
    "olmoe",
    SupportedArchitecture(
        name="olmoe",
        model_cls=OlmoeModel,
        hf_repo="allenai/OLMoE-1B-7B-0924",
        default_config=dict(
            model_type="olmoe",
            d_model=2048,
            n_heads=16,
            n_kv_heads=16,
            n_layers=16,
            d_ff=1024,
            vocab_size=50304,
            max_seq_len=4096,
            norm_eps=1e-5,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            attention_type="gqa",
            pe_type="rope",
            feed_forward_type="moe",
            qk_norm=True,
            moe=MoEConfig(
                n_experts=64,
                top_k=8,
                d_expert=1024,
                router_type="topk_softmax",
                norm_topk_prob=False,
                routed_scaling_factor=1.0,
                shared_experts=0,
            ),
        ),
    ),
)

ARCHITECTURE.register(
    "tiny-moe",
    SupportedArchitecture(
        name="tiny-moe",
        model_cls=OlmoeModel,
        hf_repo=None,
        default_config=dict(
            model_type="tiny-moe",
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            d_ff=64,
            vocab_size=256,
            max_seq_len=128,
            norm_eps=1e-5,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            feed_forward_type="moe",
            qk_norm=True,
            moe=MoEConfig(
                n_experts=4,
                top_k=2,
                d_expert=32,
                router_type="topk_softmax",
                norm_topk_prob=True,
                shared_experts=0,
            ),
        ),
    ),
)
# ─── ENDSECTION: OLMoE Model ─────────────────────────────
