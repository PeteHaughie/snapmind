# ─── SECTION: Constrained Sampler ───────────────────────
"""Sampler decorator that masks logits with a ``GrammarABC`` constraint."""

from __future__ import annotations

from typing import Any

import torch

from snapmind.sampling.base import SamplerABC
from snapmind.sampling.grammar import GrammarABC


# ANCHOR: ConstrainedSampler
class ConstrainedSampler(SamplerABC):
    """Wrap any ``SamplerABC`` with incremental grammar masking.

    The sampler holds grammar state, so call :meth:`reset` before each new
    sequence (``GenerateEngine`` does this automatically when ``reset`` exists).
    Supports single-sequence logits ``(vocab,)`` or batch-1 ``(1, vocab)``.

    Token strings come from ``tokenizer.decode([id])`` for every vocabulary id.
    This is exact for word/character tokenizers and works for byte-level BPE on
    ASCII text; tokenizers whose single-token decode is context-dependent may
    allow or reject boundary tokens imprecisely.
    """

    def __init__(
        self,
        inner: SamplerABC,
        grammar: GrammarABC,
        tokenizer: Any,
        eos_token_id: int | None = None,
        stop_at_complete: bool = True,
    ):
        self.inner = inner
        self.grammar = grammar
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id
        self.stop_at_complete = stop_at_complete
        self.state = self.grammar.initial_state()
        self._token_texts: list[str] | None = None
        self._vocab_size: int | None = None

    def reset(self) -> None:
        self.state = self.grammar.initial_state()

    def _texts(self, vocab: int) -> list[str]:
        if self._token_texts is None:
            raw = self.tokenizer.vocab_size
            size = raw() if callable(raw) else int(raw)
            self._token_texts = [self.tokenizer.decode([i]) for i in range(size)]
            self._vocab_size = size
        if len(self._token_texts) < vocab:
            extra = [self.tokenizer.decode([i]) for i in range(len(self._token_texts), vocab)]
            self._token_texts.extend(extra)
        return self._token_texts

    def sample(self, logits: torch.Tensor, temperature: float = 1.0, **kwargs) -> torch.Tensor:
        batched = logits.dim() == 2
        if batched and logits.shape[0] != 1:
            raise ValueError("ConstrainedSampler supports only batch size 1")
        row = logits[0] if batched else logits
        vocab = int(row.shape[-1])
        texts = self._texts(vocab)
        complete = self.grammar.is_complete(self.state)

        if self.stop_at_complete and complete and self.eos_token_id is not None:
            if self.eos_token_id >= vocab:
                raise RuntimeError("eos_token_id is outside the logits vocabulary")
            allowed = torch.zeros(vocab, dtype=torch.bool, device=row.device)
            allowed[self.eos_token_id] = True
        else:
            allowed = torch.zeros(vocab, dtype=torch.bool, device=row.device)
            for token_id, text in enumerate(texts[:vocab]):
                if token_id == self.eos_token_id:
                    continue
                if not text:
                    continue
                if self.grammar.advance(self.state, text) is not None:
                    allowed[token_id] = True
            if not bool(allowed.any()):
                raise RuntimeError("grammar permits no valid continuation token")

        masked = row.masked_fill(~allowed, float("-inf"))
        token = self.inner.sample(masked, temperature=temperature, **kwargs)
        token_id = int(token.item())
        if token_id == self.eos_token_id and complete:
            if batched:
                return torch.tensor([token_id], dtype=torch.long, device=row.device)
            return torch.tensor(token_id, dtype=torch.long, device=row.device)
        next_state = self.grammar.advance(self.state, texts[token_id])
        if next_state is None:
            raise RuntimeError(f"selected token {token_id} violates the grammar constraint")
        self.state = next_state
        if batched:
            return torch.tensor([token_id], dtype=torch.long, device=row.device)
        return torch.tensor(token_id, dtype=torch.long, device=row.device)


# ENDANCHOR: ConstrainedSampler
# ─── ENDSECTION: Constrained Sampler ────────────────────
