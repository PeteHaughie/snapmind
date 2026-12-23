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
