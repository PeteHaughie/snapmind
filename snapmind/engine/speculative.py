# ─── SECTION: Speculative Decoding ──────────────────────
"""Speculative decoding primitives: proposal providers and the acceptance rule.

Greedy verification accepts only a leading prefix of draft tokens that exactly
matches target-model greedy tokens, and never accepts a stop token.  The
acceptance rule is kept separate from draft generation so it can be property
tested and reused by future speculative methods.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence

import torch

from snapmind.core.registry import SPECULATOR


# ANCHOR: accept_prefix
def accept_prefix(
    proposal: Sequence[int],
    target_ids: Sequence[int],
    stop_token_ids: Sequence[int] | set[int] = (),
) -> int:
    """Return how many leading *proposal* tokens are accepted.

    A token is accepted when it equals the target token at the same position
    and is not a stop token.  Acceptance stops at the first mismatch or stop.
    """
    stop = set(stop_token_ids)
    accepted = 0
    for draft, target in zip(proposal, target_ids):
        if int(draft) in stop:
            break
        if int(draft) != int(target):
            break
        accepted += 1
    return accepted


# ENDANCHOR: accept_prefix


# ANCHOR: SpeculatorABC
class SpeculatorABC(abc.ABC):
    """Proposes draft tokens following a context; swappable via ``SPECULATOR``."""

    @abc.abstractmethod
    def propose(self, context_ids: Sequence[int], count: int) -> list[int]:
        """Return up to *count* draft token IDs after *context_ids*."""


# ENDANCHOR: SpeculatorABC


# ANCHOR: ModelSpeculator
@SPECULATOR.register("model")
class ModelSpeculator(SpeculatorABC):
    """Draft using a (usually smaller) model with greedy decoding.

    A fresh dense cache is built for each proposal call, so the draft model
    state is independent of the target cache.  This favors correctness and a
    simple contract over drafting throughput.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model

    def propose(self, context_ids: Sequence[int], count: int) -> list[int]:
        if count <= 0:
            return []
        context = [int(t) for t in context_ids]
        if not context:
            return []
        device = next(self.model.parameters()).device
        cfg = getattr(self.model, "config", None)
        n_layers = int(getattr(cfg, "n_layers", 0))
        kv_cache = {i: {"k": None, "v": None} for i in range(n_layers)}
        self.model.eval()
        drafts: list[int] = []
        with torch.no_grad():
            tokens = torch.tensor([context], dtype=torch.long, device=device)
            logits = self.model(tokens, kv_cache=kv_cache)
            pos = len(context)
            for _ in range(count):
                token_id = int(logits[0, -1, :].argmax().item())
                drafts.append(token_id)
                if len(drafts) == count:
                    break
                next_t = torch.tensor([[token_id]], dtype=torch.long, device=device)
                position_ids = torch.tensor([pos], device=device)
                logits = self.model(next_t, kv_cache=kv_cache, position_ids=position_ids)
                pos += 1
        return drafts


# ENDANCHOR: ModelSpeculator


# ANCHOR: LoopSpeculator
@SPECULATOR.register("loop")
class LoopSpeculator(SpeculatorABC):
    """Same-checkpoint drafter using a lower loop count (Dory2 ``loop_draft`` style).

    Builds a fresh layer cache (including fixed-state entries for looped/hybrid
    models) and runs greedy decoding at *draft_loops*; the target engine then
    verifies proposals at the request's loop count.
    """

    def __init__(self, model: torch.nn.Module, draft_loops: int = 1):
        if draft_loops < 1:
            raise ValueError("draft_loops must be >= 1")
        self.model = model
        self.draft_loops = draft_loops

    def propose(self, context_ids: Sequence[int], count: int) -> list[int]:
        if count <= 0:
            return []
        context = [int(t) for t in context_ids]
        if not context:
            return []
        from snapmind.engine.layer_cache import init_layer_cache_entries
        from snapmind.kv_cache.naive import NaiveKVCache

        cfg = getattr(self.model, "config", None)
        n_layers = int(getattr(cfg, "n_layers", 0))
        n_heads = int(getattr(cfg, "n_heads", 1))
        head_dim = getattr(cfg, "head_dim", None)
        if head_dim is None:
            head_dim = int(getattr(cfg, "d_model", n_heads)) // max(1, n_heads)
        device = next(self.model.parameters()).device
        cache = NaiveKVCache(
            max_seq_len=len(context) + count + 1,
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=int(head_dim),
        )
        kv_cache = init_layer_cache_entries(self.model, cache.layer_dicts(), batch_size=1)
        self.model.eval()
        drafts: list[int] = []
        with torch.no_grad():
            tokens = torch.tensor([context], dtype=torch.long, device=device)
            logits = self.model(tokens, kv_cache=kv_cache, loop_count=self.draft_loops)
            pos = len(context)
            for _ in range(count):
                token_id = int(logits[0, -1, :].argmax().item())
                drafts.append(token_id)
                if len(drafts) == count:
                    break
                next_t = torch.tensor([[token_id]], dtype=torch.long, device=device)
                logits = self.model(
                    next_t,
                    kv_cache=kv_cache,
                    position_ids=torch.tensor([pos], device=device),
                    loop_count=self.draft_loops,
                )
                pos += 1
        return drafts


# ENDANCHOR: LoopSpeculator
# ─── ENDSECTION: Speculative Decoding ───────────────────
