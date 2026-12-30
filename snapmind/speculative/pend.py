# ─── SECTION: PEND Concurrent Speculative Verifier ───────
"""PEND: concurrent relaxed verification for speculative decoding.

Reference: Shen et al., "When Mismatches Overlap: Concurrent Verification for
Speculative Decoding", arXiv:2612.46503 (2026).

Implements Algorithm 1 over cached target outputs from a single verification
pass: target-support-adaptive mismatch admission, confidence-weighted evidence
accumulation, mismatch-specific pending states with shared observations, joint
segment commitment, bounded continuation window, and sound early rejection.
PEND is a greedy-decoding relaxed verifier (the paper evaluates greedy
decoding); it does not preserve the exact target sampling distribution.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from snapmind.core.config import PendConfig
from snapmind.core.registry import VERIFIER
from snapmind.speculative.base import VerificationResult, VerifierABC


# ─── SECTION: PEND Math Helpers ───────────────────────────
def pend_relative_disagreement(q_top1: float, q_draft: float) -> float:
    """Target-relative local disagreement ``r = 1 - q(draft) / q(top1)`` (Eq. 2)."""
    if q_top1 <= 0.0:
        return 1.0
    value = 1.0 - float(q_draft) / float(q_top1)
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def pend_confidence_weight(q_top1: float, q_top2: float) -> float:
    """Confidence weight ``c = 1 - q(top2) / q(top1)`` (Eq. 6)."""
    if q_top1 <= 0.0:
        return 0.0
    value = 1.0 - float(q_top2) / float(q_top1)
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


# ─── SECTION: PEND Result ─────────────────────────────────
@dataclass
class PendResult(VerificationResult):
    """Detailed PEND verification outcome."""

    emitted_tokens: list[int] = field(default_factory=list)
    rejected: bool = False
    early_rejected: bool = False
    committed_mismatches: int = 0
    completed_mismatches: int = 0
    max_concurrent_pending: int = 0


@dataclass
class _PendingState:
    N: float = 0.0
    Z: float = 0.0
    Z_req: float = 0.0
    rho: float = 0.0


# ─── SECTION: PEND Verifier ───────────────────────────────
# ANCHOR: PendVerifier
@VERIFIER.register("pend")
class PendVerifier(VerifierABC):
    """Concurrent relaxed speculative verifier (paper: PEND)."""

    def __init__(self, config: PendConfig | None = None) -> None:
        self.config = config if config is not None else PendConfig()
        self._validate_config(self.config)

    @staticmethod
    def _validate_config(cfg: PendConfig) -> None:
        if not (0.0 < cfg.tau_r < 1.0):
            raise ValueError("tau_r must be in (0, 1)")
        if not math.isfinite(cfg.lambda_z) or cfg.lambda_z < 0.0:
            raise ValueError("lambda_z must be finite and non-negative")
        if not (0.0 <= cfg.tau_d <= 1.0):
            raise ValueError("tau_d must be in [0, 1]")
        if not math.isfinite(cfg.z0) or cfg.z0 <= 0.0:
            raise ValueError("z0 must be finite and positive")
        if cfg.w_max < 1:
            raise ValueError("w_max must be >= 1")
        if not math.isfinite(cfg.epsilon) or cfg.epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive")

    def validate_decoding(self, *, temperature: float) -> None:
        if temperature > 0.0:
            raise ValueError("PEND verifier supports greedy decoding only (temperature <= 0)")

    def verify(
        self,
        target_logits: torch.Tensor,
        draft_tokens: Sequence[int],
        draft_probs: Sequence[torch.Tensor | None] | None = None,
        *,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> PendResult:
        """Run PEND verification on cached target logits ``(V+1, vocab)``.

        ``target_logits[t]`` (0-indexed row t) verifies ``draft_tokens[t]``
        for ``t < V``; the last row yields the bonus token after all drafts.
        PEND is defined for greedy decoding (``temperature <= 0``).
        """
        self.validate_decoding(temperature=temperature)
        gamma = len(draft_tokens)
        if target_logits.ndim != 2:
            raise ValueError("target_logits must have shape (len(draft_tokens) + 1, vocab)")
        if target_logits.shape[0] != gamma + 1:
            raise ValueError("target_logits must have shape (len(draft_tokens) + 1, vocab)")
        vocab = int(target_logits.shape[1])
        if vocab < 1:
            raise ValueError("vocabulary must be non-empty")
        if any(int(t) < 0 or int(t) >= vocab for t in draft_tokens):
            raise ValueError("draft token out of vocabulary range")
        if draft_probs is not None and len(draft_probs) != gamma:
            raise ValueError("draft_probs length must equal draft_tokens length")
        if gamma == 0:
            bonus = int(target_logits[0].argmax(dim=-1).item())
            return PendResult(
                accepted=0,
                corrected_token=bonus,
                emitted_tokens=[bonus],
                rejected=False,
            )

        device = target_logits.device
        work_dtype = torch.float32 if device.type == "mps" else torch.float64
        # Use logits argmax for token IDs so ties break at the first index,
        # matching strict greedy verification. Probability ratios follow from
        # selected logit differences, avoiding a full-vocabulary float64
        # promotion/softmax allocation.
        row_ids = torch.arange(gamma + 1, device=device)
        top1_idx = target_logits.argmax(dim=-1)
        top1_tokens = [int(v) for v in top1_idx.tolist()]
        top1_logits = target_logits[row_ids, top1_idx].to(dtype=work_dtype)
        draft_tensor = torch.tensor([int(t) for t in draft_tokens], device=device, dtype=torch.long)
        draft_logits = target_logits[:gamma][torch.arange(gamma, device=device), draft_tensor].to(
            dtype=work_dtype
        )
        draft_ratios = torch.exp(draft_logits - top1_logits[:gamma])
        r_vals = [pend_relative_disagreement(1.0, float(v)) for v in draft_ratios.tolist()]
        if vocab > 1:
            top2_logits = torch.topk(target_logits[:gamma], k=2, dim=-1).values[:, 1].to(dtype=work_dtype)
            top2_ratios = torch.exp(top2_logits - top1_logits[:gamma])
            c_vals = [pend_confidence_weight(1.0, float(v)) for v in top2_ratios.tolist()]
        else:
            c_vals = [pend_confidence_weight(1.0, 0.0) for _ in range(gamma)]

        cfg = self.config
        tau_r = float(cfg.tau_r)
        tau_d = float(cfg.tau_d)
        z0 = float(cfg.z0)
        lambda_z = float(cfg.lambda_z)
        w_max = int(cfg.w_max)
        eps = float(cfg.epsilon)
        bonus_token = top1_tokens[gamma]

        s = 1  # 1-indexed resume position
        accepted = gamma
        corrected = bonus_token
        rejected = False
        early_rejected = False
        completed_mismatches = 0
        max_pending = 0

        while s <= gamma:
            m_anc: int | None = None
            for t in range(s, gamma + 1):
                if int(draft_tokens[t - 1]) != top1_tokens[t - 1]:
                    m_anc = t
                    break
            if m_anc is None:
                accepted = gamma
                corrected = bonus_token
                rejected = False
                break

            boundary = min(m_anc + w_max, gamma)
            pending: dict[int, _PendingState] = {}
            committed = False
            for t in range(m_anc, boundary + 1):
                r_t = r_vals[t - 1]
                c_t = c_vals[t - 1]
                if t > m_anc:
                    for m_state in pending.values():
                        m_state.N += c_t * r_t
                        m_state.Z += c_t
                if int(draft_tokens[t - 1]) != top1_tokens[t - 1]:
                    if r_t > tau_r:
                        rejected = True
                        accepted = m_anc - 1
                        corrected = top1_tokens[m_anc - 1]
                        break
                    rho = r_t / tau_r
                    z_req = z0 + lambda_z * rho
                    pending[t] = _PendingState(N=0.0, Z=0.0, Z_req=z_req, rho=rho)
                    if len(pending) > max_pending:
                        max_pending = len(pending)
                # Completion check after admission (so position t cannot
                # evidence the state created at t).
                for m in list(pending.keys()):
                    state = pending[m]
                    disagreement = state.N / (state.Z + eps)
                    if state.Z >= state.Z_req and disagreement <= tau_d:
                        del pending[m]
                        completed_mismatches += 1
                if not pending:
                    accepted = t  # draft positions 1..t committed; continue from t+1
                    s = t + 1
                    committed = True
                    break
                if t == boundary:
                    rejected = True
                    accepted = m_anc - 1
                    corrected = top1_tokens[m_anc - 1]
                    break
                remaining = boundary - t
                early = False
                for state in pending.values():
                    z_best = state.Z + remaining
                    d_best = state.N / (state.Z + remaining + eps)
                    if z_best < state.Z_req or d_best > tau_d:
                        early = True
                        break
                if early:
                    rejected = True
                    early_rejected = True
                    accepted = m_anc - 1
                    corrected = top1_tokens[m_anc - 1]
                    break
            if rejected:
                break
            if committed:
                continue
            # Defensive fallback: a loop that reached boundary without commit
            # or rejection must reject at the anchor.
            rejected = True
            accepted = m_anc - 1
            corrected = top1_tokens[m_anc - 1]
            break

        # If the outer loop finishes after committing through V, accepted was
        # updated to the last committed t; emit the bonus token after all V.
        if not rejected and s > gamma:
            accepted = gamma
            corrected = bonus_token

        emitted = [int(t) for t in draft_tokens[:accepted]] + [corrected]
        committed_mismatches = sum(
            1 for t in range(1, accepted + 1) if int(draft_tokens[t - 1]) != top1_tokens[t - 1]
        )
        return PendResult(
            accepted=int(accepted),
            corrected_token=int(corrected),
            emitted_tokens=emitted,
            rejected=bool(rejected),
            early_rejected=bool(early_rejected),
            committed_mismatches=int(committed_mismatches),
            completed_mismatches=int(completed_mismatches),
            max_concurrent_pending=int(max_pending),
        )


# ENDANCHOR: PendVerifier
# ─── ENDSECTION: PEND Concurrent Speculative Verifier ────
