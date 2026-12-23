# ─── SECTION: JIT Kernel-Ridge Speculative Drafter ───────
"""Just-in-Time (JIT) speculative decoding drafter.

Reference: Hammal, Zweigenbaum & Corro, "Just-in-Time Speculative Decoding",
arXiv:2612.35758 (2026).

The drafter is an online kernel-ridge regressor over target hidden features
``f_dec(x)`` and token embeddings, with closed-form rank updates when pairs
are added and a sliding-window forgetting update.  It requires no offline
training: it is calibrated on the prompt and updated after each verification
step.  Implemented per the paper's equations (Sections 3.2, 4.2, 4.3, 6.1).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from snapmind.core.config import JITDrafterConfig
from snapmind.core.registry import DRAFTER
from snapmind.speculative.base import DrafterABC, TrainingPair


# ─── SECTION: Kernel Helper ───────────────────────────────
def jit_kernel(
    a: torch.Tensor,
    b: torch.Tensor,
    amplitude: float,
    bandwidth_sq: float,
) -> torch.Tensor:
    """Paper kernel: linear ``a^T b`` plus Gaussian ``alpha exp(-||a-b||^2/(2 sigma^2))``."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("kernel inputs must be 2-D")
    if a.shape[1] != b.shape[1]:
        raise ValueError("kernel inputs must have matching feature dimension")
    if bandwidth_sq <= 0:
        raise ValueError("bandwidth_sq must be positive")
    if amplitude < 0:
        raise ValueError("kernel amplitude must be non-negative")
    linear = a @ b.transpose(0, 1)
    # ||a - b||^2 via the expanded form (clamped against tiny negative roundoff).
    a_sq = (a * a).sum(dim=1, keepdim=True)
    b_sq = (b * b).sum(dim=1, keepdim=True).transpose(0, 1)
    dist_sq = torch.clamp(a_sq + b_sq - 2.0 * linear, min=0.0)
    gaussian = amplitude * torch.exp(-dist_sq / (2.0 * bandwidth_sq))
    return linear + gaussian


def _spd_solve(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``matrix @ X = rhs`` for a symmetric positive-definite matrix via Cholesky."""
    sym = 0.5 * (matrix + matrix.transpose(0, 1))
    chol = torch.linalg.cholesky(sym)
    return torch.cholesky_solve(rhs, chol)


# ─── SECTION: Online Kernel-Ridge Regressor ───────────────
class OnlineKernelRidgeRegressor:
    """Exact closed-form kernel ridge regressor with add/forget rank updates.

    Maintains dual matrices ``P = (D + lambda I)^{-1}`` and ``C = P T`` over
    stored inputs ``Z`` (shape ``s x 2h``) and targets ``T`` (shape ``s x h``).
    """

    def __init__(
        self,
        *,
        ridge_lambda: float = 100.0,
        kernel_amplitude: float = 1.0,
        kernel_bandwidth_sq: float = 1.0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> None:
        if ridge_lambda <= 0:
            raise ValueError("ridge_lambda must be positive")
        if kernel_amplitude < 0:
            raise ValueError("kernel_amplitude must be non-negative")
        if kernel_bandwidth_sq <= 0:
            raise ValueError("kernel_bandwidth_sq must be positive")
        self.ridge_lambda = float(ridge_lambda)
        self.kernel_amplitude = float(kernel_amplitude)
        self.kernel_bandwidth_sq = float(kernel_bandwidth_sq)
        self.device = torch.device(device)
        if dtype is None:
            dtype = torch.float32 if self.device.type == "mps" else torch.float64
        self.dtype = dtype
        self.Z: torch.Tensor = torch.zeros(0, 0, device=self.device, dtype=self.dtype)
        self.T: torch.Tensor = torch.zeros(0, 0, device=self.device, dtype=self.dtype)
        self.P: torch.Tensor = torch.zeros(0, 0, device=self.device, dtype=self.dtype)
        self.C: torch.Tensor = torch.zeros(0, 0, device=self.device, dtype=self.dtype)
        self.hidden_size: int | None = None

    @property
    def n_pairs(self) -> int:
        return int(self.Z.shape[0])

    def fit(self, Z: torch.Tensor, T: torch.Tensor) -> None:
        """Fit exactly from scratch on pairs ``(Z, T)``."""
        if Z.ndim != 2 or T.ndim != 2:
            raise ValueError("Z and T must be 2-D")
        if Z.shape[0] != T.shape[0]:
            raise ValueError("Z and T must have the same number of rows")
        Z = Z.to(device=self.device, dtype=self.dtype)
        T = T.to(device=self.device, dtype=self.dtype)
        self.hidden_size = int(T.shape[1])
        if Z.shape[0] == 0:
            self.Z = Z
            self.T = T
            self.P = torch.zeros(0, 0, device=self.device, dtype=self.dtype)
            self.C = torch.zeros(0, self.hidden_size, device=self.device, dtype=self.dtype)
            return
        D = jit_kernel(Z, Z, self.kernel_amplitude, self.kernel_bandwidth_sq)
        K = D + self.ridge_lambda * torch.eye(Z.shape[0], device=self.device, dtype=self.dtype)
        eye = torch.eye(Z.shape[0], device=self.device, dtype=self.dtype)
        P = _spd_solve(K, eye)
        P = 0.5 * (P + P.transpose(0, 1))
        self.Z = Z
        self.T = T
        self.P = P
        self.C = P @ T

    def add(self, Z_new: torch.Tensor, T_new: torch.Tensor) -> None:
        """Add new pairs using the exact rank-k_new block update (paper Eq. 8-9)."""
        if Z_new.ndim != 2 or T_new.ndim != 2:
            raise ValueError("Z_new and T_new must be 2-D")
        if Z_new.shape[0] != T_new.shape[0]:
            raise ValueError("Z_new and T_new must have the same number of rows")
        Z_new = Z_new.to(device=self.device, dtype=self.dtype)
        T_new = T_new.to(device=self.device, dtype=self.dtype)
        if self.hidden_size is None:
            self.hidden_size = int(T_new.shape[1])
        if T_new.shape[1] != self.hidden_size:
            raise ValueError("target hidden size mismatch")
        k = int(Z_new.shape[0])
        if k == 0:
            return
        s = self.n_pairs
        if s == 0:
            self.fit(Z_new, T_new)
            return
        if Z_new.shape[1] != self.Z.shape[1]:
            raise ValueError("input dimension mismatch")

        D_cross = jit_kernel(self.Z, Z_new, self.kernel_amplitude, self.kernel_bandwidth_sq)
        D_new = jit_kernel(Z_new, Z_new, self.kernel_amplitude, self.kernel_bandwidth_sq)
        eye_k = torch.eye(k, device=self.device, dtype=self.dtype)
        M = D_new + self.ridge_lambda * eye_k - D_cross.transpose(0, 1) @ self.P @ D_cross
        E = T_new - D_cross.transpose(0, 1) @ self.C
        U = torch.cat([self.P @ D_cross, -eye_k], dim=0)

        P_padded = torch.zeros(s + k, s + k, device=self.device, dtype=self.dtype)
        P_padded[:s, :s] = self.P
        C_padded = torch.zeros(s + k, self.hidden_size, device=self.device, dtype=self.dtype)
        C_padded[:s, :] = self.C

        Minv_Ut = _spd_solve(M, U.transpose(0, 1))
        Minv_E = _spd_solve(M, E)
        P_new = P_padded + U @ Minv_Ut
        C_new = C_padded - U @ Minv_E
        self.Z = torch.cat([self.Z, Z_new], dim=0)
        self.T = torch.cat([self.T, T_new], dim=0)
        self.P = 0.5 * (P_new + P_new.transpose(0, 1))
        self.C = C_new

    def forget(self, indices: Sequence[int]) -> None:
        """Forget the pairs at *indices* using the exact Schur update (paper Eq. 10)."""
        if len(indices) == 0:
            return
        s = self.n_pairs
        idx = sorted(set(int(i) for i in indices))
        if idx[0] < 0 or idx[-1] >= s:
            raise IndexError("forget index out of range")
        keep = [i for i in range(s) if i not in set(idx)]
        idx_t = torch.tensor(idx, device=self.device, dtype=torch.long)
        G = self.P[:, idx_t]  # (s, r)
        Gr = self.P[idx_t][:, idx_t]  # (r, r)
        H = self.C[idx_t, :]  # (r, h)
        P_schur = self.P - G @ _spd_solve(Gr, G.transpose(0, 1))
        C_schur = self.C - G @ _spd_solve(Gr, H)
        if keep:
            keep_t = torch.tensor(keep, device=self.device, dtype=torch.long)
            P_kept = P_schur[keep_t][:, keep_t]
            C_kept = C_schur[keep_t, :]
            Z_kept = self.Z[keep_t, :]
            T_kept = self.T[keep_t, :]
            P_kept = 0.5 * (P_kept + P_kept.transpose(0, 1))
        else:
            hidden = self.hidden_size or 0
            P_kept = torch.zeros(0, 0, device=self.device, dtype=self.dtype)
            C_kept = torch.zeros(0, hidden, device=self.device, dtype=self.dtype)
            Z_kept = torch.zeros(0, self.Z.shape[1], device=self.device, dtype=self.dtype)
            T_kept = torch.zeros(0, hidden, device=self.device, dtype=self.dtype)
        self.P = P_kept
        self.C = C_kept
        self.Z = Z_kept
        self.T = T_kept

    def predict(self, Z_query: torch.Tensor) -> torch.Tensor:
        """Predict target features for query inputs ``Z_query`` (shape ``q x 2h``)."""
        if Z_query.ndim != 2:
            raise ValueError("Z_query must be 2-D")
        if self.hidden_size is None:
            raise RuntimeError("regressor is not fitted")
        if self.n_pairs == 0:
            raise RuntimeError("regressor has no training pairs")
        Zq = Z_query.to(device=self.device, dtype=self.dtype)
        Dq = jit_kernel(Zq, self.Z, self.kernel_amplitude, self.kernel_bandwidth_sq)
        return Dq @ self.C


# ─── SECTION: JIT Drafter ─────────────────────────────────
@dataclass
class _QueuedPair:
    queue: str  # "accepted" or "rejected"
    token_id: int


# ANCHOR: JITDrafter
@DRAFTER.register("jit_kernel")
class JITDrafter(DrafterABC):
    """Online kernel-ridge speculative drafter (paper: JIT).

    Calibrate on a prompt via :meth:`calibrate_prompt`, then call
    :meth:`predict_features` to draft chains and :meth:`update` after each
    target verification.
    """

    def __init__(
        self,
        hidden_size: int,
        config: JITDrafterConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        self.hidden_size = int(hidden_size)
        self.config = config if config is not None else JITDrafterConfig()
        self._validate_config(self.config)
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "mps" else torch.float64
        self.budget = int(self.config.budget) if self.config.budget is not None else 2 * self.hidden_size
        if self.budget < 1:
            raise ValueError("budget must be >= 1")
        if self.config.accepted_quota is not None:
            self.accepted_quota = int(self.config.accepted_quota)
        else:
            self.accepted_quota = int(math.floor(self.budget * self.config.accepted_quota_fraction))
        if self.accepted_quota < 1 or self.accepted_quota > self.budget:
            raise ValueError("accepted_quota must be in [1, budget]")

        self.regressor: OnlineKernelRidgeRegressor | None = None
        self._embedding_matrix: torch.Tensor | None = None
        self._token_scale: float | None = None
        self._bandwidth_sq: float | None = None
        self._kernel_amplitude: float | None = None
        self._records: list[_QueuedPair] = []
        self._calibrated = False

    @staticmethod
    def _validate_config(cfg: JITDrafterConfig) -> None:
        if cfg.ridge_lambda <= 0:
            raise ValueError("ridge_lambda must be positive")
        if cfg.accepted_quota_fraction <= 0 or cfg.accepted_quota_fraction > 1:
            raise ValueError("accepted_quota_fraction must be in (0, 1]")
        if cfg.draft_length < 1:
            raise ValueError("draft_length must be >= 1")
        if cfg.budget is not None and cfg.budget < 1:
            raise ValueError("budget must be >= 1")
        if cfg.accepted_quota is not None and cfg.accepted_quota < 1:
            raise ValueError("accepted_quota must be positive")
        if cfg.token_scale is not None and cfg.token_scale <= 0:
            raise ValueError("token_scale must be positive")
        if cfg.bandwidth_sq is not None and cfg.bandwidth_sq <= 0:
            raise ValueError("bandwidth_sq must be positive")
        if cfg.kernel_amplitude is not None and cfg.kernel_amplitude < 0:
            raise ValueError("kernel_amplitude must be non-negative")

    @property
    def token_scale(self) -> float | None:
        return self._token_scale

    @property
    def bandwidth_sq(self) -> float | None:
        return self._bandwidth_sq

    @property
    def kernel_amplitude(self) -> float | None:
        return self._kernel_amplitude

    @property
    def n_pairs(self) -> int:
        return len(self._records)

    @property
    def accepted_count(self) -> int:
        return sum(1 for r in self._records if r.queue == "accepted")

    @property
    def rejected_count(self) -> int:
        return sum(1 for r in self._records if r.queue == "rejected")

    def reset(self) -> None:
        self.regressor = None
        self._embedding_matrix = None
        self._token_scale = None
        self._bandwidth_sq = None
        self._kernel_amplitude = None
        self._records = []
        self._calibrated = False

    def _input_vector(self, parent_features: torch.Tensor, token_id: int) -> torch.Tensor:
        if self._embedding_matrix is None or self._token_scale is None:
            raise RuntimeError("drafter is not calibrated")
        parent = parent_features.to(device=self.device, dtype=self.dtype)
        if parent.shape != (self.hidden_size,):
            raise ValueError(f"parent_features must have shape ({self.hidden_size},)")
        tok = int(token_id)
        if tok < 0 or tok >= self._embedding_matrix.shape[0]:
            raise ValueError("token_id out of range of embedding matrix")
        emb = self._embedding_matrix[tok]
        return torch.cat([parent, self._token_scale * emb], dim=0)

    def _require_calibrated(self) -> OnlineKernelRidgeRegressor:
        if not self._calibrated or self.regressor is None:
            raise RuntimeError("JITDrafter.calibrate_prompt() must be called first")
        return self.regressor

    def calibrate_prompt(
        self,
        hidden_states: torch.Tensor,
        prompt_tokens: torch.Tensor | Sequence[int],
        embedding_matrix: torch.Tensor,
    ) -> None:
        """Calibrate beta/sigma^2/alpha and fit initial pairs from a prompt.

        ``hidden_states`` are the target model's final hidden features for every
        prompt position, shape ``(n, h)`` or ``(1, n, h)``.  Prompt pairs are
        ``(H[i], tokens[i+1]) -> H[i+1]`` for ``i = 0 .. n-2``; only the last
        ``accepted_quota`` prompt pairs are retained, as in the paper.
        """
        hidden = hidden_states.to(device=self.device, dtype=self.dtype)
        if hidden.ndim == 3 and hidden.shape[0] == 1:
            hidden = hidden[0]
        if hidden.ndim != 2:
            raise ValueError("hidden_states must have shape (n, h) or (1, n, h)")
        n, h = hidden.shape
        if h != self.hidden_size:
            raise ValueError(f"hidden size {h} != drafter hidden_size {self.hidden_size}")
        if n < 2:
            raise ValueError("prompt must contain at least 2 tokens to calibrate the drafter")
        if isinstance(prompt_tokens, torch.Tensor):
            tokens = [int(t) for t in prompt_tokens.reshape(-1).tolist()]
        else:
            tokens = [int(t) for t in prompt_tokens]
        if len(tokens) != n:
            raise ValueError("prompt_tokens length must match hidden_states length")
        emb = embedding_matrix.to(device=self.device, dtype=self.dtype).detach()
        if emb.ndim != 2 or emb.shape[1] != self.hidden_size:
            raise ValueError(f"embedding_matrix must have shape (vocab, {self.hidden_size})")
        if any(t < 0 or t >= emb.shape[0] for t in tokens):
            raise ValueError("prompt token out of range of embedding matrix")

        # Token scale beta (paper Sec. 6.1).
        if self.config.token_scale is None:
            mean_feat_sq = float((hidden * hidden).sum(dim=-1).mean().item())
            mean_emb_sq = float((emb * emb).sum(dim=-1).mean().item())
            beta = math.sqrt(max(mean_feat_sq, 1e-12) / max(mean_emb_sq, 1e-12))
        else:
            beta = float(self.config.token_scale)

        # Prompt pairs: (H[i], token[i+1]) -> H[i+1].
        rows = []
        targets = []
        pair_tokens = []
        for i in range(n - 1):
            tok = tokens[i + 1]
            pair_tokens.append(tok)
            rows.append(torch.cat([hidden[i], beta * emb[tok]], dim=0))
            targets.append(hidden[i + 1])
        Z = torch.stack(rows, dim=0)
        T = torch.stack(targets, dim=0)

        if self.config.bandwidth_sq is None:
            z_mean = Z.mean(dim=0)
            sigma_sq = float(((Z - z_mean) ** 2).sum(dim=-1).mean().item())
            sigma_sq = max(sigma_sq, 1e-12)
        else:
            sigma_sq = float(self.config.bandwidth_sq)
        if self.config.kernel_amplitude is None:
            alpha = float((Z * Z).sum(dim=-1).mean().item())
            alpha = max(alpha, 1e-12)
        else:
            alpha = float(self.config.kernel_amplitude)

        # Keep only the last accepted_quota prompt pairs.
        if self.accepted_quota == 0:
            keep = 0
        else:
            keep = min(len(pair_tokens), self.accepted_quota)
        start = len(pair_tokens) - keep
        # Clone so the regressor does not retain storage for discarded prompt
        # pairs when fit() runs on matching device/dtype (a no-op .to()).
        Z_fit = Z[start:].clone()
        T_fit = T[start:].clone()
        kept_tokens = pair_tokens[start:]

        self._embedding_matrix = emb
        self._token_scale = beta
        self._bandwidth_sq = sigma_sq
        self._kernel_amplitude = alpha
        regressor = OnlineKernelRidgeRegressor(
            ridge_lambda=self.config.ridge_lambda,
            kernel_amplitude=alpha,
            kernel_bandwidth_sq=sigma_sq,
            device=self.device,
            dtype=self.dtype,
        )
        regressor.fit(Z_fit, T_fit)
        if regressor.hidden_size is None:
            regressor.hidden_size = self.hidden_size
        self.regressor = regressor
        self._records = [_QueuedPair("accepted", tok) for tok in kept_tokens]
        self._calibrated = True

    def predict_features(self, parent_features: torch.Tensor, token_id: int) -> torch.Tensor:
        regressor = self._require_calibrated()
        z = self._input_vector(parent_features, token_id)
        return regressor.predict(z.unsqueeze(0))[0]

    def update(
        self,
        accepted_pairs: Sequence[TrainingPair],
        rejected_pairs: Sequence[TrainingPair],
    ) -> None:
        """Add new verification pairs and forget oldest pairs beyond the quotas."""
        regressor = self._require_calibrated()
        if len(self._records) != regressor.n_pairs:
            raise RuntimeError("internal pair/regressor mismatch")

        new_records: list[_QueuedPair] = []
        new_z: list[torch.Tensor] = []
        new_t: list[torch.Tensor] = []
        for pair in accepted_pairs:
            z = self._input_vector(pair.parent_features, pair.token_id)
            target = pair.target_features.to(device=self.device, dtype=self.dtype)
            if target.shape != (self.hidden_size,):
                raise ValueError(f"target_features must have shape ({self.hidden_size},)")
            new_z.append(z)
            new_t.append(target)
            new_records.append(_QueuedPair("accepted", int(pair.token_id)))
        if self.config.use_rejected_pairs:
            for pair in rejected_pairs:
                z = self._input_vector(pair.parent_features, pair.token_id)
                target = pair.target_features.to(device=self.device, dtype=self.dtype)
                if target.shape != (self.hidden_size,):
                    raise ValueError(f"target_features must have shape ({self.hidden_size},)")
                new_z.append(z)
                new_t.append(target)
                new_records.append(_QueuedPair("rejected", int(pair.token_id)))

        all_records = self._records + new_records
        if new_z:
            Z_new = torch.stack(new_z, dim=0)
            T_new = torch.stack(new_t, dim=0)
            regressor.add(Z_new, T_new)

        acc_indices = [i for i, r in enumerate(all_records) if r.queue == "accepted"]
        rej_indices = [i for i, r in enumerate(all_records) if r.queue == "rejected"]
        keep_acc = acc_indices[-self.accepted_quota :] if self.accepted_quota > 0 else []
        a_keep = len(keep_acc)
        max_rej = max(0, self.budget - a_keep)
        keep_rej = rej_indices[-max_rej:] if max_rej > 0 else []
        keep_set = set(keep_acc) | set(keep_rej)
        keep_indices = [i for i in range(len(all_records)) if i in keep_set]
        forget_indices = [i for i in range(len(all_records)) if i not in keep_set]
        if forget_indices:
            regressor.forget(forget_indices)
        self._records = [all_records[i] for i in keep_indices]


# ENDANCHOR: JITDrafter
# ─── ENDSECTION: JIT Kernel-Ridge Speculative Drafter ────
