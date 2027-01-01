# ─── SECTION: Grouped Query Attention ────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F

from snapmind.core.registry import ATTENTION
from snapmind.layers.attention.base import AttentionABC
from snapmind.layers.positional.base import PositionalEncodingABC


# ANCHOR: GroupedQueryAttention
@ATTENTION.register("gqa")
class GroupedQueryAttention(AttentionABC):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        dropout: float = 0.0,
        bias: bool = False,
        pe: PositionalEncodingABC | None = None,
        head_dim: int | None = None,
        qk_norm: bool = False,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        if head_dim is None:
            assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = head_dim if head_dim is not None else d_model // n_heads
        self.dropout = dropout
        self.pe = pe
        self.qk_norm = qk_norm

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)
        if qk_norm:
            from snapmind.layers.normalization.rms_norm import RMSNorm

            self.q_norm = RMSNorm(normalized_shape=self.head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(normalized_shape=self.head_dim, eps=norm_eps)

    def _split_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, n_heads, seq_len, head_dim = x.shape
        return x.transpose(1, 2).reshape(batch, seq_len, n_heads * head_dim)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: dict | None = None,
        position_ids: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self._split_heads(self.q_proj(x), self.n_heads)
        k = self._split_heads(self.k_proj(x), self.n_kv_heads)
        v = self._split_heads(self.v_proj(x), self.n_kv_heads)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        custom_pe = self.pe is not None and getattr(self.pe, "uses_custom_attention_scores", False)
        cached_len = 0
        if kv_cache is not None:
            cached_k = kv_cache["k"]
            cached_len = 0 if cached_k is None else int(cached_k.shape[-2])

        if self.pe is not None and not custom_pe:
            q, k = self.pe.apply_to_qk(q, k, position_ids)

        if kv_cache is not None:
            cached_k, cached_v = kv_cache["k"], kv_cache["v"]
            if cached_k is not None:
                k = torch.cat([cached_k, k], dim=-2)
                v = torch.cat([cached_v, v], dim=-2)
            kv_cache["k"], kv_cache["v"] = k, v

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scale = self.head_dim**-0.5
        if custom_pe:
            assert self.pe is not None
            compute_scores = getattr(self.pe, "compute_attention_scores", None)
            if compute_scores is None:
                raise TypeError("custom PE must implement compute_attention_scores")
            q_len = int(q.shape[-2])
            batch = int(q.shape[0])
            device = q.device
            if position_ids is not None:
                q_positions = position_ids.to(device=device, dtype=torch.long)
                if q_positions.ndim == 1:
                    if q_positions.numel() != q_len:
                        raise ValueError("position_ids length must match query length")
                    q_positions = q_positions.unsqueeze(0).expand(batch, q_len)
                elif q_positions.ndim == 2:
                    if q_positions.shape[1] != q_len or q_positions.shape[0] not in (1, batch):
                        raise ValueError("position_ids must have shape (batch, query_length)")
                    if q_positions.shape[0] == 1:
                        q_positions = q_positions.expand(batch, q_len)
                else:
                    raise ValueError("position_ids must be 1-D or 2-D")
            else:
                q_positions = (
                    torch.arange(cached_len, cached_len + q_len, device=device)
                    .unsqueeze(0)
                    .expand(batch, q_len)
                )
            if cached_len == 0:
                key_positions = q_positions
            else:
                cached_positions = (
                    torch.arange(cached_len, device=device).unsqueeze(0).expand(batch, cached_len)
                )
                key_positions = torch.cat([cached_positions, q_positions], dim=1)
            logits = compute_scores(q, k, q_positions, key_positions, mask=mask)
            attn = logits * scale
        else:
            attn = torch.matmul(q, k.transpose(-2, -1)) * scale

        if mask is not None:
            attn = attn + mask.to(attn.dtype)

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        out = torch.matmul(attn_weights.to(dtype=v.dtype), v)
        out = self._merge_heads(out)
        out = self.out_proj(out)
        return out, attn_weights


# ENDANCHOR: GroupedQueryAttention
# ─── ENDSECTION: Grouped Query Attention ─────────────────
