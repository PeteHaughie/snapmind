# ─── SECTION: Decode ────────────────────────────────────
import torch
import torch.nn as nn

from snapmind.sampling.base import SamplerABC


# ANCHOR: decode_step
def decode_step(
    model: nn.Module,
    last_token_id: int,
    kv_cache: dict,
    sampler: SamplerABC,
    temperature: float = 1.0,
    position_ids: torch.Tensor | None = None,
    loop_count: int | None = None,
    **sampler_kwargs,
) -> int:
    model.eval()
    device = next(model.parameters()).device
    token_tensor = torch.tensor([[last_token_id]], dtype=torch.long, device=device)
    kwargs: dict = {"kv_cache": kv_cache}
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    if loop_count is not None:
        kwargs["loop_count"] = loop_count
    with torch.no_grad():
        logits = model(token_tensor, **kwargs)
    next_logits = logits[0, -1, :]
    next_token_id = int(sampler.sample(next_logits, temperature=temperature, **sampler_kwargs).item())
    return next_token_id


# ENDANCHOR: decode_step
# ─── ENDSECTION: Decode ─────────────────────────────────
