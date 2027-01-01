# ─── SECTION: FFN Dispatch ──────────────────────────────
"""FFN registry dispatch.

Importing this module registers the built-in FFN implementations ("dense",
"gated") so :data:`FFN` can create them by key.
"""

# Built-in plugin registrations (import side effects).
import snapmind.layers.feed_forward  # noqa: F401
import snapmind.layers.gated_feed_forward  # noqa: F401
import snapmind.layers.moe.sparse_moe  # noqa: F401
from snapmind.core.registry import FFN


# ANCHOR: create_ffn
def create_ffn(ffn_type: str, *, d_model: int, d_ff: int, dropout: float = 0.0, **kwargs):
    """Create a registered FFN block by string key."""
    return FFN.create(ffn_type, d_model=d_model, d_ff=d_ff, dropout=dropout, **kwargs)


# ENDANCHOR: create_ffn


# ANCHOR: build_ffn
def build_ffn(
    config, *, d_ff: int | None = None, default_type: str = "gated", ffn_type: str | None = None
):
    """Create the FFN block for *config*, routing ``"moe"`` through :class:`MoEConfig`."""
    ffn_type = ffn_type or config.feed_forward_type or default_type
    resolved_ff = d_ff if d_ff is not None else (config.d_ff if config.d_ff is not None else config.d_model * 4)
    if ffn_type == "moe":
        moe = config.moe
        if moe.n_experts <= 0:
            raise ValueError("feed_forward_type='moe' requires moe.n_experts > 0")
        return create_ffn(
            "moe",
            d_model=config.d_model,
            d_ff=resolved_ff,
            dropout=config.dropout,
            n_experts=moe.n_experts,
            top_k=moe.top_k,
            d_expert=moe.d_expert,
            router_type=moe.router_type,
            norm_topk_prob=moe.norm_topk_prob,
            routed_scaling_factor=moe.routed_scaling_factor,
            shared_experts=moe.shared_experts,
        )
    return create_ffn(ffn_type, d_model=config.d_model, d_ff=resolved_ff, dropout=config.dropout)


# ENDANCHOR: build_ffn
# ─── ENDSECTION: FFN Dispatch ───────────────────────────
