# ─── SECTION: Speculative Drafter ABC ────────────────────
import abc
from collections.abc import Sequence
from dataclasses import dataclass

import torch


# ANCHOR: TrainingPair
@dataclass
class TrainingPair:
    """One exact target transition ``(parent_features, token_id) -> target_features``."""

    parent_features: torch.Tensor
    token_id: int
    target_features: torch.Tensor


# ENDANCHOR: TrainingPair


# ANCHOR: DrafterABC
class DrafterABC(abc.ABC):
    """Base class for speculative drafters that predict future hidden features."""

    @abc.abstractmethod
    def predict_features(self, parent_features: torch.Tensor, token_id: int) -> torch.Tensor:
        """Predict the target model's next-token feature given parent features and token."""

    @abc.abstractmethod
    def update(
        self,
        accepted_pairs: Sequence[TrainingPair],
        rejected_pairs: Sequence[TrainingPair],
    ) -> None:
        """Update the drafter from accepted and rejected verification transitions."""

    @abc.abstractmethod
    def reset(self) -> None:
        """Clear fitted state and queues."""


# ENDANCHOR: DrafterABC
# ─── ENDSECTION: Speculative Drafter ABC ─────────────────


# ANCHOR: VerificationResult
@dataclass
class VerificationResult:
    """Outcome of verifying a draft chain against cached target outputs."""

    accepted: int
    corrected_token: int


# ENDANCHOR: VerificationResult


# ANCHOR: VerifierABC
class VerifierABC(abc.ABC):
    """Base class for speculative-decoding verification policies."""

    def validate_decoding(self, *, temperature: float) -> None:
        """Validate decoding parameters before generation starts.

        Subclasses whose verification only supports some decoding modes (for
        example greedy-only verification) override this to raise ``ValueError``
        up front instead of failing at the first verification call.
        """
        return None

    @abc.abstractmethod
    def verify(
        self,
        target_logits: torch.Tensor,
        draft_tokens: Sequence[int],
        draft_probs: Sequence[torch.Tensor | None] | None = None,
        *,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> VerificationResult:
        """Verify *draft_tokens* against target logits ``(V+1, vocab)``."""
