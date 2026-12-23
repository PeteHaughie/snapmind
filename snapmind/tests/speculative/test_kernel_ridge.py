import math

import pytest
import torch

from snapmind.core.config import JITDrafterConfig
from snapmind.speculative.base import DrafterABC, TrainingPair
from snapmind.speculative.kernel_ridge import JITDrafter, OnlineKernelRidgeRegressor, jit_kernel


def make_prompt(n=8, h=6, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(n, h, generator=g, dtype=torch.float64) * scale
    emb = torch.randn(32, h, generator=g, dtype=torch.float64) * scale
    tokens = [(i * 3 + 1) % 32 for i in range(n)]
    return hidden, tokens, emb


class TestJITDrafterContract:
    def test_drafter_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            DrafterABC()

    def test_minimal_subclass_works(self):
        class MinimalDrafter(DrafterABC):
            def predict_features(self, parent_features, token_id):
                return parent_features

            def update(self, accepted_pairs, rejected_pairs):
                pass

            def reset(self):
                pass

        d = MinimalDrafter()
        x = torch.zeros(4)
        assert torch.equal(d.predict_features(x, 0), x)
        d.update([], [])
        d.reset()

    def test_registered_and_dispatchable(self):
        from snapmind.core.registry import DRAFTER
        from snapmind.speculative import kernel_ridge  # noqa: F401

        assert "jit_kernel" in DRAFTER
        instance = DRAFTER.create("jit_kernel", hidden_size=8)
        assert isinstance(instance, JITDrafter)
        assert isinstance(instance, DrafterABC)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"ridge_lambda": 0.0},
            {"ridge_lambda": -1.0},
            {"accepted_quota_fraction": 0.0},
            {"accepted_quota_fraction": 1.5},
            {"draft_length": 0},
            {"budget": 0},
            {"accepted_quota": -1},
            {"accepted_quota": 0},
            {"token_scale": 0.0},
            {"bandwidth_sq": 0.0},
            {"kernel_amplitude": -1.0},
        ],
    )
    def test_config_validation(self, overrides):
        with pytest.raises(ValueError):
            JITDrafter(8, JITDrafterConfig(**overrides))

    def test_invalid_hidden_size(self):
        with pytest.raises(ValueError):
            JITDrafter(0)

    def test_quota_exceeds_budget(self):
        with pytest.raises(ValueError):
            JITDrafter(8, JITDrafterConfig(budget=4, accepted_quota=5))

    def test_default_quota_cannot_round_to_zero(self):
        with pytest.raises(ValueError, match="accepted_quota"):
            JITDrafter(8, JITDrafterConfig(budget=1))

    def test_predict_before_calibration_raises(self):
        d = JITDrafter(6)
        with pytest.raises(RuntimeError, match="calibrate_prompt"):
            d.predict_features(torch.zeros(6), 0)

    def test_regressor_validation(self):
        with pytest.raises(ValueError):
            OnlineKernelRidgeRegressor(ridge_lambda=0.0)
        with pytest.raises(ValueError):
            OnlineKernelRidgeRegressor(kernel_amplitude=-1.0)
        with pytest.raises(ValueError):
            OnlineKernelRidgeRegressor(kernel_bandwidth_sq=0.0)
        with pytest.raises(ValueError):
            jit_kernel(torch.zeros(2, 3), torch.zeros(2, 3), -1.0, 1.0)
        with pytest.raises(ValueError):
            jit_kernel(torch.zeros(2, 3), torch.zeros(2, 4), 1.0, 1.0)


class TestJITDrafterMath:
    def test_kernel_symmetry_and_formula(self):
        g = torch.Generator().manual_seed(1)
        A = torch.randn(5, 4, generator=g, dtype=torch.float64)
        B = torch.randn(5, 4, generator=g, dtype=torch.float64)
        K = jit_kernel(A, B, amplitude=2.0, bandwidth_sq=3.0)
        # Symmetric on same inputs
        Kaa = jit_kernel(A, A, amplitude=2.0, bandwidth_sq=3.0)
        assert torch.allclose(Kaa, Kaa.T, atol=1e-12)
        # Check Gaussian term against direct pairwise squared distances
        dist = (A.unsqueeze(1) - B.unsqueeze(0)).pow(2).sum(-1)
        expected = A @ B.T + 2.0 * torch.exp(-dist / (2.0 * 3.0))
        assert torch.allclose(K, expected, atol=1e-12)

    def test_kernel_psd(self):
        g = torch.Generator().manual_seed(2)
        A = torch.randn(12, 5, generator=g, dtype=torch.float64)
        K = jit_kernel(A, A, amplitude=1.5, bandwidth_sq=2.0)
        eigvals = torch.linalg.eigvalsh(0.5 * (K + K.T))
        assert float(eigvals.min().item()) > -1e-9
        # Zero amplitude reduces to linear kernel (rank <= feature dim)
        K_lin = jit_kernel(A, A, amplitude=0.0, bandwidth_sq=2.0)
        assert torch.allclose(K_lin, A @ A.T, atol=1e-12)

    def test_dual_ridge_optimality(self):
        g = torch.Generator().manual_seed(3)
        n, d_in, h = 10, 8, 4
        Z = torch.randn(n, d_in, generator=g, dtype=torch.float64)
        T = torch.randn(n, h, generator=g, dtype=torch.float64)
        reg = OnlineKernelRidgeRegressor(
            ridge_lambda=3.0, kernel_amplitude=1.2, kernel_bandwidth_sq=2.5, dtype=torch.float64
        )
        reg.fit(Z, T)
        K = jit_kernel(Z, Z, 1.2, 2.5)
        # K C + lambda C = T
        assert torch.allclose(K @ reg.C + 3.0 * reg.C, T, atol=1e-10)
        # Training predictions equal T - lambda C
        pred_train = reg.predict(Z)
        assert torch.allclose(pred_train, T - 3.0 * reg.C, atol=1e-10)
        # Query prediction against direct solve
        Zq = torch.randn(3, d_in, generator=g, dtype=torch.float64)
        K_q = jit_kernel(Zq, Z, 1.2, 2.5)
        C_direct = torch.linalg.solve(K + 3.0 * torch.eye(n, dtype=torch.float64), T)
        assert torch.allclose(reg.predict(Zq), K_q @ C_direct, atol=1e-10)

    def test_add_matches_full_refit(self):
        g = torch.Generator().manual_seed(4)
        Z = torch.randn(11, 10, generator=g, dtype=torch.float64)
        T = torch.randn(11, 5, generator=g, dtype=torch.float64)
        kwargs = dict(ridge_lambda=5.0, kernel_amplitude=0.7, kernel_bandwidth_sq=1.8, dtype=torch.float64)
        reg = OnlineKernelRidgeRegressor(**kwargs)
        reg.fit(Z[:4], T[:4])
        reg.add(Z[4:9], T[4:9])
        ref = OnlineKernelRidgeRegressor(**kwargs)
        ref.fit(Z[:9], T[:9])
        assert torch.allclose(reg.P, ref.P, atol=1e-9)
        assert torch.allclose(reg.C, ref.C, atol=1e-9)
        # Adding again in two chunks also stays exact
        reg.add(Z[9:10], T[9:10])
        reg.add(Z[10:11], T[10:11])
        ref2 = OnlineKernelRidgeRegressor(**kwargs)
        ref2.fit(Z, T)
        assert torch.allclose(reg.P, ref2.P, atol=1e-8)
        assert torch.allclose(reg.C, ref2.C, atol=1e-8)
        Zq = torch.randn(2, 10, generator=g, dtype=torch.float64)
        assert torch.allclose(reg.predict(Zq), ref2.predict(Zq), atol=1e-8)

    def test_forget_matches_full_refit(self):
        g = torch.Generator().manual_seed(5)
        Z = torch.randn(12, 10, generator=g, dtype=torch.float64)
        T = torch.randn(12, 5, generator=g, dtype=torch.float64)
        kwargs = dict(ridge_lambda=4.0, kernel_amplitude=0.5, kernel_bandwidth_sq=2.0, dtype=torch.float64)
        reg = OnlineKernelRidgeRegressor(**kwargs)
        reg.fit(Z, T)
        drop = [1, 4, 5, 10]
        reg.forget(drop)
        keep = [i for i in range(12) if i not in drop]
        ref = OnlineKernelRidgeRegressor(**kwargs)
        ref.fit(Z[keep], T[keep])
        assert reg.n_pairs == 8
        assert torch.allclose(reg.P, ref.P, atol=1e-8)
        assert torch.allclose(reg.C, ref.C, atol=1e-8)
        assert torch.allclose(reg.Z, Z[keep], atol=1e-12)
        assert torch.allclose(reg.T, T[keep], atol=1e-12)

    def test_add_then_forget_matches_refit(self):
        g = torch.Generator().manual_seed(6)
        Z = torch.randn(15, 6, generator=g, dtype=torch.float64)
        T = torch.randn(15, 3, generator=g, dtype=torch.float64)
        kwargs = dict(ridge_lambda=2.0, kernel_amplitude=1.0, kernel_bandwidth_sq=1.5, dtype=torch.float64)
        reg = OnlineKernelRidgeRegressor(**kwargs)
        reg.fit(Z[:5], T[:5])
        reg.add(Z[5:10], T[5:10])
        drop = [0, 2, 6, 8]
        reg.forget(drop)
        keep = [i for i in range(10) if i not in drop]
        ref = OnlineKernelRidgeRegressor(**kwargs)
        ref.fit(Z[:10][keep], T[:10][keep])
        assert torch.allclose(reg.P, ref.P, atol=1e-8)
        assert torch.allclose(reg.C, ref.C, atol=1e-8)

    def test_add_to_empty_and_forget_all(self):
        g = torch.Generator().manual_seed(7)
        Z = torch.randn(4, 6, generator=g, dtype=torch.float64)
        T = torch.randn(4, 2, generator=g, dtype=torch.float64)
        reg = OnlineKernelRidgeRegressor(dtype=torch.float64)
        reg.fit(Z[:0], T[:0])
        assert reg.n_pairs == 0
        with pytest.raises(RuntimeError):
            reg.predict(Z[:1])
        reg.add(Z, T)
        assert reg.n_pairs == 4
        reg.forget([0, 1, 2, 3])
        assert reg.n_pairs == 0
        assert reg.P.shape == (0, 0)
        assert reg.C.shape == (0, 2)
        with pytest.raises(RuntimeError):
            reg.predict(Z[:1])
        with pytest.raises(IndexError):
            reg.forget([0])


class TestJITDrafterCalibration:
    def test_prompt_calibration_formulas(self):
        hidden, tokens, emb = make_prompt(n=8, h=6, seed=10)
        d = JITDrafter(6, JITDrafterConfig(budget=10, accepted_quota=5), device="cpu")
        d.calibrate_prompt(hidden, tokens, emb)
        assert d.n_pairs == 5
        assert d.accepted_count == 5
        assert d.rejected_count == 0
        # beta^2 = mean feature norm^2 / mean vocab embedding norm^2
        beta_expected = math.sqrt(
            float((hidden * hidden).sum(-1).mean().item()) / float((emb * emb).sum(-1).mean().item())
        )
        assert d.token_scale == pytest.approx(beta_expected, rel=1e-12)
        # Prompt pairs: (H[i], tok[i+1]) -> H[i+1]; last 5 kept
        Z_all = torch.stack(
            [torch.cat([hidden[i], beta_expected * emb[tokens[i + 1]]]) for i in range(7)], dim=0
        )
        sigma_exp = float(((Z_all - Z_all.mean(0)) ** 2).sum(-1).mean().item())
        alpha_exp = float((Z_all * Z_all).sum(-1).mean().item())
        assert d.bandwidth_sq == pytest.approx(sigma_exp, rel=1e-12)
        assert d.kernel_amplitude == pytest.approx(alpha_exp, rel=1e-12)
        assert d.regressor is not None
        assert torch.allclose(d.regressor.Z, Z_all[-5:], atol=1e-12)
        assert torch.allclose(d.regressor.T, hidden[3:8], atol=1e-12)

    def test_config_overrides_and_quota(self):
        hidden, tokens, emb = make_prompt(n=8, h=6, seed=11)
        cfg = JITDrafterConfig(
            budget=4,
            accepted_quota=2,
            token_scale=0.5,
            bandwidth_sq=2.0,
            kernel_amplitude=0.25,
        )
        d = JITDrafter(6, cfg)
        d.calibrate_prompt(hidden, tokens, emb)
        assert d.token_scale == 0.5
        assert d.bandwidth_sq == 2.0
        assert d.kernel_amplitude == 0.25
        assert d.n_pairs == 2
        assert torch.allclose(d.regressor.T, hidden[-2:], atol=1e-12)

    def test_calibration_storage_bounded_by_accepted_quota(self):
        hidden, tokens, emb = make_prompt(n=20, h=4, seed=33)
        d = JITDrafter(4, JITDrafterConfig(budget=4, accepted_quota=2), device="cpu")
        d.calibrate_prompt(hidden, tokens, emb)
        Z = d.regressor.Z
        T = d.regressor.T
        assert Z.shape == (2, 8)
        assert Z.untyped_storage().nbytes() == Z.numel() * Z.element_size()
        assert T.untyped_storage().nbytes() == T.numel() * T.element_size()

    def test_predict_features_matches_direct_dual_formula(self):
        hidden, tokens, emb = make_prompt(n=6, h=5, seed=12)
        d = JITDrafter(5, JITDrafterConfig(budget=8, accepted_quota=4), device="cpu")
        d.calibrate_prompt(hidden, tokens, emb)
        parent = hidden[-1]
        token = 17
        z = torch.cat([parent, d.token_scale * emb[token]])
        K = jit_kernel(d.regressor.Z, d.regressor.Z, d.kernel_amplitude, d.bandwidth_sq)
        lam = d.config.ridge_lambda
        c_direct = torch.linalg.solve(
            K + lam * torch.eye(d.regressor.n_pairs, dtype=torch.float64), d.regressor.T
        )
        k_vec = jit_kernel(z.unsqueeze(0), d.regressor.Z, d.kernel_amplitude, d.bandwidth_sq)
        expected = (k_vec @ c_direct)[0]
        assert torch.allclose(d.predict_features(parent, token), expected, atol=1e-9)

    def test_calibration_validation(self):
        hidden, tokens, emb = make_prompt(n=3, h=4, seed=13)
        d = JITDrafter(4)
        with pytest.raises(ValueError):
            d.calibrate_prompt(hidden[:1], tokens[:1], emb)  # too short
        with pytest.raises(ValueError):
            d.calibrate_prompt(hidden, tokens[:-1], emb)
        with pytest.raises(ValueError):
            d.calibrate_prompt(hidden, tokens, emb[:, :3])
        with pytest.raises(ValueError):
            JITDrafter(5).calibrate_prompt(hidden, tokens, emb)
        d.calibrate_prompt(hidden.unsqueeze(0), tokens, emb)
        assert isinstance(d.regressor, OnlineKernelRidgeRegressor)


class TestJITDrafterOnlineQueues:
    def test_update_enforces_two_queue_quotas_and_fifo(self):
        h = 5
        g = torch.Generator().manual_seed(14)
        emb = torch.randn(32, h, generator=g, dtype=torch.float64)
        hidden, tokens, _ = make_prompt(n=4, h=h, seed=15)
        # budget=4, accepted_quota=2: prompt has 3 pairs -> keeps last 2 accepted.
        d = JITDrafter(h, JITDrafterConfig(budget=4, accepted_quota=2), device="cpu")
        d.calibrate_prompt(hidden, tokens, emb)
        assert d.accepted_count == 2 and d.rejected_count == 0

        def pair(parent_val, token, target_val):
            parent = torch.full((h,), parent_val, dtype=torch.float64)
            target = torch.full((h,), target_val, dtype=torch.float64)
            return TrainingPair(parent, token, target)

        # Add 2 accepted + 3 rejected -> accepted keeps 2 newest (drops old prompt acc), rejected keeps 2 of 3 (drops oldest).
        acc = [pair(1.0, 3, 10.0), pair(1.0, 4, 11.0)]
        rej = [pair(2.0, 5, 20.0), pair(2.0, 6, 21.0), pair(2.0, 7, 22.0)]
        d.update(acc, rej)
        assert d.n_pairs == 4
        assert d.accepted_count == 2
        assert d.rejected_count == 2
        # Order preserved as old + new accepted + new rejected, after dropping oldest:
        # kept record order: accepted(10,11) + rejected(21,22) => target column values [10,11,21,22]
        assert torch.allclose(d.regressor.T[:, 0], torch.tensor([10.0, 11.0, 21.0, 22.0], dtype=torch.float64))

        # Another rejected-only update of 2 pairs: oldest rejected (21,22) dropped, newest kept.
        d.update([], [pair(3.0, 8, 30.0), pair(3.0, 9, 31.0)])
        assert d.n_pairs == 4
        assert d.accepted_count == 2
        assert d.rejected_count == 2
        assert torch.allclose(d.regressor.T[:, 0], torch.tensor([10.0, 11.0, 30.0, 31.0], dtype=torch.float64))
        # Predictions remain finite and exact shape
        pred = d.predict_features(hidden[-1], 2)
        assert pred.shape == (h,)
        assert torch.isfinite(pred).all()

    def test_rejected_pairs_can_be_disabled(self):
        h = 4
        hidden, tokens, emb = make_prompt(n=4, h=h, seed=16)
        d = JITDrafter(h, JITDrafterConfig(budget=4, accepted_quota=2, use_rejected_pairs=False))
        d.calibrate_prompt(hidden, tokens, emb)
        parent = hidden[-1]
        target = hidden[0]
        d.update([TrainingPair(parent, 1, target)], [TrainingPair(parent, 2, target)])
        assert d.accepted_count == 2
        assert d.rejected_count == 0
        assert d.n_pairs == 2

    def test_reset_clears_state(self):
        hidden, tokens, emb = make_prompt(n=4, h=4, seed=17)
        d = JITDrafter(4, JITDrafterConfig(budget=4, accepted_quota=2))
        d.calibrate_prompt(hidden, tokens, emb)
        assert d.n_pairs == 2
        d.reset()
        assert d.n_pairs == 0
        assert d.token_scale is None
        with pytest.raises(RuntimeError):
            d.predict_features(hidden[-1], 0)
