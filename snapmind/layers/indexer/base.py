import abc

import torch


class IndexerABC(abc.ABC):
    @abc.abstractmethod
    def score(self, hidden_states: dict[int, torch.Tensor], chunk_ids: list[int]) -> dict[int, float | torch.Tensor]:
        """Score each historical chunk for relevance to the current decoding window.

        Args:
            hidden_states: ``{layer_idx: (batch, d_model)}`` — hidden states from
                the query token at specific indexer layers.
            chunk_ids: Logical chunk IDs to score (one per 64-token block).

        Returns:
            ``{chunk_id: score}`` where score is in (0, 1) — higher means more
            relevant. Implementations may return scalars or 0-d tensors; tensors
            are allowed so indexers can be trained end-to-end.
        """


# ─── SECTION: KV Index ABC ────────────────────────────────
class KVIndexABC(abc.ABC):
    """Base class for offline cluster-based sparse-attention KV indices.

    Unlike :class:`IndexerABC` (a neural scorer over hidden states for live
    chunk selection), a KV index is built from a segment's keys/values and
    query second moment, then supports query-time cluster selection and
    estimate-aware sparse attention.
    """

    @abc.abstractmethod
    def build(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        query_mean: torch.Tensor,
        query_second_moment: torch.Tensor,
    ) -> object:
        """Build and return an index object for the keys/values segment."""

    @abc.abstractmethod
    def attention(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        index: object,
        *,
        budget: int,
        steady_keys: torch.Tensor | None = None,
        steady_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute sparse attention output for one query using *index*."""
