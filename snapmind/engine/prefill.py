# ─── SECTION: Prefill ───────────────────────────────────
import time

import torch
import torch.nn as nn


# ANCHOR: prefill
def prefill(
    model: nn.Module,
    tokens: torch.Tensor,
    kv_cache: dict,
    loop_count: int | None = None,
) -> tuple[torch.Tensor, float]:
    model.eval()
    kwargs: dict = {"kv_cache": kv_cache}
    if loop_count is not None:
        kwargs["loop_count"] = loop_count
    with torch.no_grad():
        t0 = time.perf_counter()
        logits = model(tokens, **kwargs)
        t1 = time.perf_counter()
    last_logits = logits[:, -1, :]
    ttft = t1 - t0
    return last_logits, ttft


# ENDANCHOR: prefill
# ─── ENDSECTION: Prefill ────────────────────────────────
