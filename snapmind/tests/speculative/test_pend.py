import pytest
import torch

from snapmind.core.config import JITDrafterConfig, ModelConfig, PendConfig
from snapmind.models.gpt2 import GPT2Model
from snapmind.speculative.base import VerificationResult, VerifierABC
from snapmind.speculative.engine import speculative_generate_tokens
from snapmind.speculative.kernel_ridge import JITDrafter
from snapmind.speculative.pend import (
    PendResult,
    PendVerifier,
    pend_confidence_weight,
    pend_relative_disagreement,
)


def logits_from_probs(probs):
    return torch.log(torch.tensor(probs, dtype=torch.float64))


def one_hot_row(vocab, token, prob=0.9, second_prob=0.05):
    row = [0.0] * vocab
    row[token] = prob
    other = (second_prob if second_prob > 0 else max(0.0, (1.0 - prob) / max(1, vocab - 1)))
    other_idx = next(i for i in range(vocab) if i != token)
    row[other_idx] = other
    # spread remaining tiny mass
    remaining = max(0.0, 1.0 - sum(row))
    for i in range(vocab):
        if i != token and i != other_idx:
            row[i] = remaining / max(1, vocab - 2)
    return row


def small_config(**overrides):
    kwargs = dict(tau_r=0.8, lambda_z=0.0, tau_d=0.5, z0=0.4, w_max=5, epsilon=1e-8)
    kwargs.update(overrides)
    return PendConfig(**kwargs)


class TestPendContract:
    def test_verifier_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            VerifierABC()

    def test_minimal_subclass_works(self):
        class MinimalVerifier(VerifierABC):
            def verify(self, target_logits, draft_tokens, draft_probs=None, *, temperature=0.0, generator=None):
                return VerificationResult(accepted=0, corrected_token=0)

        v = MinimalVerifier()
        res = v.verify(torch.zeros(1, 3), [])
        assert res.accepted == 0 and res.corrected_token == 0

    def test_registered_and_dispatchable(self):
        from snapmind.core.registry import VERIFIER
        from snapmind.speculative import pend  # noqa: F401

        assert "pend" in VERIFIER
        instance = VERIFIER.create("pend", config=small_config())
        assert isinstance(instance, PendVerifier)
        assert isinstance(instance, VerifierABC)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"tau_r": 0.0},
            {"tau_r": 1.0},
            {"lambda_z": -1.0},
            {"tau_d": -0.1},
            {"tau_d": 1.1},
            {"z0": 0.0},
            {"w_max": 0},
            {"epsilon": 0.0},
            {"epsilon": float("inf")},
            {"epsilon": float("nan")},
            {"lambda_z": float("nan")},
            {"lambda_z": float("inf")},
            {"z0": float("nan")},
            {"z0": float("inf")},
        ],
    )
    def test_config_validation(self, overrides):
        with pytest.raises(ValueError):
            PendVerifier(PendConfig(**overrides))

    def test_verify_validation(self):
        v = PendVerifier(small_config())
        logits = torch.zeros(3, 4)
        with pytest.raises(ValueError):
            v.verify(logits, [0, 1], temperature=1.0)
        with pytest.raises(ValueError):
            v.verify(torch.zeros(3, 4, 1), [0, 1])
        with pytest.raises(ValueError):
            v.verify(torch.zeros(2, 4), [0, 1])
        with pytest.raises(ValueError):
            v.verify(logits, [0, 9])
        with pytest.raises(ValueError):
            v.verify(logits, [0, 1], [None])

    def test_string_selection_registers_builtin_verifier_in_fresh_process(self):
        import subprocess
        import sys
        from pathlib import Path

        script = (
            "from snapmind.speculative.engine import speculative_generate_tokens\n"
            "try:\n"
            "    speculative_generate_tokens(object(), [1, 2], 1, object(), verifier='pend')\n"
            "except ValueError as exc:\n"
            "    print(str(exc))\n"
        )
        repo_root = Path(__file__).resolve().parents[3]
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert "model must expose embed and lm_head" in proc.stdout

    def test_zero_drafts_emits_bonus(self):
        v = PendVerifier(small_config())
        logits = torch.tensor([[0.0, 2.0, 1.0, 0.0]])
        res = v.verify(logits, [])
        assert isinstance(res, PendResult)
        assert res.accepted == 0
        assert res.corrected_token == 1
        assert res.emitted_tokens == [1]
        assert res.rejected is False


class TestPendMath:
    def test_disagreement_and_confidence_formulas(self):
        assert pend_relative_disagreement(0.5, 0.5) == pytest.approx(0.0)
        assert pend_relative_disagreement(0.5, 0.25) == pytest.approx(0.5)
        assert pend_relative_disagreement(0.5, 0.0) == pytest.approx(1.0)
        assert pend_relative_disagreement(0.0, 0.0) == 1.0
        assert pend_confidence_weight(0.5, 0.5) == pytest.approx(0.0)
        assert pend_confidence_weight(0.5, 0.25) == pytest.approx(0.5)
        assert pend_confidence_weight(0.5, 0.0) == pytest.approx(1.0)
        assert pend_confidence_weight(0.0, 0.0) == 0.0


class TestPendVerifier:
    def test_tied_maxima_use_first_index_like_strict_greedy(self):
        vocab = 5
        logits = torch.zeros(2, vocab, dtype=torch.float64)
        logits[0, 1] = 2.0
        logits[0, 2] = 2.0
        logits[0, 3] = 2.0
        logits[1, 0] = 2.0
        logits[1, 4] = 2.0
        res = PendVerifier(small_config()).verify(logits, [1])
        assert res.accepted == 1
        assert res.corrected_token == 0
        assert res.emitted_tokens == [1, 0]

        res_mismatch = PendVerifier(small_config()).verify(logits, [2])
        assert res_mismatch.accepted == 0
        assert res_mismatch.corrected_token == 1

    def test_verify_avoids_full_vocab_softmax_materialization(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class SizeTracker(TorchDispatchMode):
            def __init__(self) -> None:
                self.max_numel = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if isinstance(out, torch.Tensor):
                    self.max_numel = max(self.max_numel, out.numel())
                return out

        vocab = 128
        logits = torch.zeros(2, vocab, dtype=torch.float64)
        logits[0, 4] = 5.0
        logits[0, 7] = 1.0
        logits[1, 3] = 4.0
        tracker = SizeTracker()
        with tracker:
            res = PendVerifier(small_config()).verify(logits, [4])
        assert res.accepted == 1
        assert res.corrected_token == 3
        assert tracker.max_numel < logits.numel()

    def test_all_exact_matches_accept_and_emit_bonus(self):
        vocab = 6
        probs = [
            one_hot_row(vocab, 1),
            one_hot_row(vocab, 2),
            one_hot_row(vocab, 3),
            one_hot_row(vocab, 4),
        ]
        logits = logits_from_probs(probs)
        res = PendVerifier(small_config()).verify(logits, [1, 2, 3])
        assert res.accepted == 3
        assert res.corrected_token == 4
        assert res.emitted_tokens == [1, 2, 3, 4]
        assert res.rejected is False
        assert res.committed_mismatches == 0

    def test_gate_failure_rejects_at_anchor(self):
        vocab = 5
        # position 1 exact match draft token 1 (row0 top1 token1)
        row0 = one_hot_row(vocab, 1, prob=0.9, second_prob=0.02)
        # position 2 mismatch draft token 4 has tiny probability -> r > tau_r
        row1 = [0.0, 0.9, 0.099, 0.0, 0.001]  # top1 token1, draft token4
        row2 = one_hot_row(vocab, 3, prob=0.9, second_prob=0.02)
        row3 = one_hot_row(vocab, 2, prob=0.9, second_prob=0.02)
        logits = logits_from_probs([row0, row1, row2, row3])
        res = PendVerifier(small_config()).verify(logits, [1, 4, 3])
        assert res.accepted == 1
        assert res.corrected_token == 1  # top1 at anchor position 2 is token 1
        assert res.emitted_tokens == [1, 1]
        assert res.rejected is True
        assert res.early_rejected is False

    def test_admitted_mismatch_completes_with_later_evidence(self):
        # row0/1: anchor position1 mismatch draft token 1 has qd/q1=0.9 -> r=0.1
        row0 = [0.45, 0.45, 0.05, 0.025, 0.025, 0.0]
        # position2 exact match token2 with high confidence c=1-0.05/0.9
        row1 = [0.02, 0.03, 0.9, 0.02, 0.02, 0.01]
        # position3 exact match token3
        row2 = [0.02, 0.02, 0.02, 0.9, 0.02, 0.02]
        # bonus row4 top1 token4
        row3 = [0.02, 0.02, 0.02, 0.02, 0.9, 0.02]
        logits = logits_from_probs([row0, row1, row2, row3])
        res = PendVerifier(small_config(z0=0.4, lambda_z=0.0, tau_d=0.5, tau_r=0.8)).verify(
            logits, [1, 2, 3]
        )
        # position1 mismatch has r=0.1<=0.8, then position2 match supplies c~0.94 >= z_req=0.4
        assert res.accepted == 3
        assert res.corrected_token == 4
        assert res.rejected is False
        assert res.committed_mismatches == 1
        assert res.completed_mismatches == 1
        assert res.emitted_tokens == [1, 2, 3, 4]

    def test_paper_proposition5_joint_commitment_not_before_admission(self):
        # anchor pos1: admitted mismatch, r small, c ~0.5
        row0 = [0.5, 0.4, 0.1, 0.0]
        # pos2: mismatch q1=0.5, q2=0.25, qd=0.20 -> r=0.6<=0.8, c=0.5
        row1 = [0.25, 0.5, 0.20, 0.05]  # top1 token1, draft token2, qd=0.20
        # row2 bonus
        row2 = [0.1, 0.1, 0.1, 0.7]
        logits = logits_from_probs([row0, row1, row2])
        cfg = small_config(tau_r=0.8, tau_d=0.7, z0=0.4, lambda_z=0.0, w_max=1)
        res = PendVerifier(cfg).verify(logits, [1, 2])
        # At t=2 anchor completes, but pos2 is newly admitted with zero evidence,
        # so joint commitment must not occur; boundary rejects at anchor.
        assert res.rejected is True
        assert res.accepted == 0
        assert res.corrected_token == 0  # top1 at anchor row0 is token 0
        assert res.completed_mismatches == 1
        assert res.max_concurrent_pending >= 2

    def test_concurrent_pending_states_share_evidence_and_resolve_independently(self):
        # pos1 mismatch: q1=0.5, draft=0.45 -> r=0.1, c=0.1; z_req=0.3+2*(0.1/0.8)=0.55
        row0 = [0.45, 0.5, 0.05, 0.0, 0.0]  # top1 token1, draft token0
        # pos2 mismatch: q1=0.6, draft=0.3 -> r=0.5, c=0.5; z_req=0.3+2*(0.5/0.8)=1.55
        row1 = [0.0, 0.1, 0.6, 0.3, 0.0]  # top1 token2, draft token3
        # pos3 exact match token4 high confidence ~0.9
        row2 = [0.025, 0.025, 0.025, 0.025, 0.9]
        # pos4 exact match token0 high confidence ~0.9
        row3 = [0.9, 0.025, 0.025, 0.025, 0.025]
        # bonus row5 top1 token1
        row4 = [0.02, 0.9, 0.02, 0.02, 0.02]
        logits = logits_from_probs([row0, row1, row2, row3, row4])
        cfg = small_config(tau_r=0.8, tau_d=0.5, z0=0.3, lambda_z=2.0, w_max=5)
        res = PendVerifier(cfg).verify(logits, [0, 3, 4, 0])
        assert res.accepted == 4
        assert res.corrected_token == 1
        assert res.rejected is False
        assert res.committed_mismatches == 2
        assert res.completed_mismatches == 2
        assert res.max_concurrent_pending == 2

    def test_boundary_window_rejects_unresolved_pending(self):
        row0 = [0.45, 0.5, 0.05, 0.0]  # top1 token1, pos1 mismatch draft token0
        row1 = [0.02, 0.02, 0.94, 0.02]  # pos2 match token2
        row2 = [0.02, 0.02, 0.02, 0.94]  # pos3 match token3
        row3 = [0.02, 0.94, 0.02, 0.02]  # bonus
        logits = logits_from_probs([row0, row1, row2, row3])
        # Window 1: only pos2 can evidence pos1; c~0.959 < z0=1.2 -> boundary rejects
        res_short = PendVerifier(small_config(z0=1.2, lambda_z=0.0, tau_d=0.5, w_max=1)).verify(
            logits, [0, 2, 3]
        )
        assert res_short.rejected is True
        assert res_short.accepted == 0
        assert res_short.corrected_token == 1
        # Window 3 gives both matches as evidence -> completes and accepts all
        res_long = PendVerifier(small_config(z0=1.2, lambda_z=0.0, tau_d=0.5, w_max=3)).verify(
            logits, [0, 2, 3]
        )
        assert res_long.rejected is False
        assert res_long.accepted == 3
        assert res_long.corrected_token == 1

    def test_early_rejection_when_evidence_requirement_unreachable(self):
        row0 = [0.45, 0.5, 0.05, 0.0]
        row1 = [0.02, 0.02, 0.94, 0.02]
        row2 = [0.02, 0.02, 0.02, 0.94]
        row3 = [0.02, 0.94, 0.02, 0.02]
        logits = logits_from_probs([row0, row1, row2, row3])
        cfg = small_config(z0=10.0, lambda_z=0.0, tau_d=0.5, w_max=3)
        res = PendVerifier(cfg).verify(logits, [0, 2, 3])
        assert res.rejected is True
        assert res.early_rejected is True
        assert res.accepted == 0
        assert res.corrected_token == 1

    def test_early_rejection_when_optimistic_disagreement_exceeds_tau_d(self):
        # Anchor pos1 mismatch r=0.4; pos2 mismatch r=0.8 (admitted at equality
        # with tau_r) with c=0.6 gives N=0.48, Z=0.6, Z_req=1.0, remaining=1.
        # Evidence mass is still reachable (Z_best=1.6 >= 1.0) but optimistic
        # disagreement 0.48/(0.6+1) = 0.3 > tau_d=0.25.
        row0 = [0.3, 0.5, 0.15, 0.05]  # top1 token1, draft token0
        row1 = [0.1, 0.5, 0.2, 0.2]  # top1 token1, draft token0
        row2 = [0.1, 0.1, 0.7, 0.1]  # top1 token2, draft token2 (match)
        row3 = [0.05, 0.05, 0.1, 0.8]  # bonus
        logits = logits_from_probs([row0, row1, row2, row3])
        cfg = small_config(tau_r=0.8, tau_d=0.25, z0=1.0, lambda_z=0.0, w_max=2)
        res = PendVerifier(cfg).verify(logits, [0, 0, 2])
        assert res.rejected is True
        assert res.early_rejected is True
        assert res.accepted == 0
        assert res.corrected_token == 1

    def test_completion_z_equality_commits_when_disagreement_passes(self):
        # Anchor pos1 mismatch r=0.1; pos2 match with c=0.5 gives Z=0.5 exactly
        # equal to Z_req=z0=0.5 and N=0.
        row0 = [0.45, 0.5, 0.05, 0.0]  # top1 token1, draft token0
        row1 = [0.3, 0.05, 0.6, 0.05]  # top1 token2, draft token2 (match)
        row2 = [0.05, 0.05, 0.1, 0.8]  # bonus top1 token3
        logits = logits_from_probs([row0, row1, row2])
        cfg = small_config(tau_r=0.8, tau_d=0.5, z0=0.5, lambda_z=0.0, w_max=2)
        res = PendVerifier(cfg).verify(logits, [0, 2])
        assert res.rejected is False
        assert res.accepted == 2
        assert res.corrected_token == 3
        assert res.completed_mismatches == 1

    def test_optimistic_mass_equality_is_not_early_rejected(self):
        # At t=2: Z=0.5, remaining=1, Z_best=1.5 exactly equals Z_req=1.5 and
        # d_best=0, so the strict '< Z_req' check must not early-reject.
        row0 = [0.45, 0.5, 0.05, 0.0]  # top1 token1, draft token0
        row1 = [0.3, 0.05, 0.6, 0.05]  # top1 token2, draft token2 (match, c=0.5)
        row2 = one_hot_row(4, 3, prob=0.9, second_prob=0.02)  # match token3
        row3 = [0.05, 0.05, 0.1, 0.8]  # bonus
        logits = logits_from_probs([row0, row1, row2, row3])
        cfg = small_config(tau_r=0.8, tau_d=0.5, z0=1.5, lambda_z=0.0, w_max=2)
        res = PendVerifier(cfg).verify(logits, [0, 2, 3])
        assert res.rejected is True
        assert res.early_rejected is False
        assert res.accepted == 0
        assert res.corrected_token == 1

    def test_sufficient_evidence_mass_failing_completion_disagreement_stays_pending(self):
        # Anchor pos1 mismatch r=0.2, Z_req=0.1. Pos2 mismatch r=0.6, c=0.6:
        # Z=0.6 >= Z_req but D=0.36/(0.6+eps)=0.6 > tau_d=0.5, so the anchor
        # must not complete before the boundary rejects it.
        row0 = [0.4, 0.5, 0.05, 0.05]  # top1 token1, draft token0
        row1 = [0.2, 0.5, 0.2, 0.1]  # top1 token1, draft token0
        row2 = [0.05, 0.05, 0.1, 0.8]  # bonus
        logits = logits_from_probs([row0, row1, row2])
        cfg = small_config(tau_r=0.8, tau_d=0.5, z0=0.1, lambda_z=0.0, w_max=2)
        res = PendVerifier(cfg).verify(logits, [0, 0])
        assert res.rejected is True
        assert res.early_rejected is False
        assert res.accepted == 0
        assert res.completed_mismatches == 0
        assert res.max_concurrent_pending == 2

    def test_later_gate_failure_rejects_earlier_anchor(self):
        # anchor pos1 admitted mismatch: top1 token1, draft token0 r=0.1
        row0 = [0.45, 0.5, 0.05, 0.0, 0.0]
        # pos2 exact match token2 with c=1-0.2/0.6=0.667; z0=0.9 keeps anchor pending
        row1 = [0.05, 0.05, 0.6, 0.2, 0.1]
        # pos3 mismatch token3 with tiny probability -> gate fail
        row2 = [0.9, 0.05, 0.0, 0.001, 0.049]  # top1 token0, draft token3 r>0.8
        row3 = [0.02, 0.02, 0.02, 0.02, 0.92]  # bonus
        logits = logits_from_probs([row0, row1, row2, row3])
        cfg = small_config(tau_r=0.8, tau_d=0.5, z0=0.9, lambda_z=0.0, w_max=4)
        res = PendVerifier(cfg).verify(logits, [0, 2, 3])
        assert res.rejected is True
        assert res.accepted == 0
        assert res.corrected_token == 1  # top1 at anchor row0
        assert res.early_rejected is False

    def test_pend_accepts_at_least_strict_greedy(self):
        vocab = 7
        V = 6
        for seed in range(30):
            g = torch.Generator().manual_seed(seed)
            logits = torch.randn(V + 1, vocab, generator=g, dtype=torch.float64) * 2.0
            top1 = logits.argmax(dim=-1).tolist()
            drafts = [top1[i] if torch.rand((), generator=g).item() < 0.55 else int(torch.randint(0, vocab, (), generator=g).item()) for i in range(V)]
            verifier = PendVerifier(PendConfig())
            res = verifier.verify(logits, drafts)
            strict_accepted = V
            for i, d in enumerate(drafts):
                if d != top1[i]:
                    strict_accepted = i
                    break
            assert res.accepted >= strict_accepted
            assert res.emitted_tokens == drafts[: res.accepted] + [res.corrected_token]
            assert res.corrected_token == top1[res.accepted]
            if res.accepted == V:
                assert res.rejected is False
            else:
                assert res.rejected is True


class TestPendEngineIntegration:
    def test_restrictive_pend_matches_greedy_sequential(self):
        torch.manual_seed(0)
        cfg = ModelConfig(
            model_type="gpt2",
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            vocab_size=64,
            max_seq_len=128,
            norm_eps=1e-5,
            attention_type="sdpa",
            pe_type="learned",
            norm_type="layernorm",
            activation_type="gelu",
            kv_cache_type="naive",
        )
        model = GPT2Model(cfg).eval()
        prompt = [1, 2, 3, 4, 5, 6]
        baseline = _greedy_sequential(model, prompt, 12)
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=4), device="cpu")
        # tau_r tiny forces any mismatch to reject at anchor -> strict greedy behaviour.
        cfg_pend = PendConfig(tau_r=1e-7, lambda_z=0.0, tau_d=0.5, z0=1.0, w_max=4)
        out = speculative_generate_tokens(
            model, prompt, 12, drafter, temperature=0.0, max_draft_len=4, verifier="pend", verifier_config=cfg_pend
        )
        assert out == baseline

    def test_pend_rejects_positive_temperature_before_prefill(self, monkeypatch):
        torch.manual_seed(0)
        cfg = ModelConfig(
            model_type="gpt2",
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            vocab_size=64,
            max_seq_len=128,
            norm_eps=1e-5,
            attention_type="sdpa",
            pe_type="learned",
            norm_type="layernorm",
            activation_type="gelu",
            kv_cache_type="naive",
        )
        model = GPT2Model(cfg).eval()
        prefill_called = False
        orig_forward = model.forward

        def tracking_forward(*args, **kwargs):
            nonlocal prefill_called
            prefill_called = True
            return orig_forward(*args, **kwargs)

        monkeypatch.setattr(model, "forward", tracking_forward)
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=2), device="cpu")
        with pytest.raises(ValueError, match="greedy decoding only"):
            speculative_generate_tokens(
                model,
                [1, 2, 3],
                1,
                drafter,
                temperature=0.8,
                verifier="pend",
            )
        assert prefill_called is False

    def test_pend_commits_known_mismatched_draft_in_engine(self):
        from types import SimpleNamespace

        vocab = 5
        d_model = 4

        def probs_row(probs):
            return logits_from_probs(probs)

        schedule = torch.zeros(8, vocab, dtype=torch.float64)
        schedule[0] = probs_row([0.2, 0.2, 0.2, 0.2, 0.2])
        schedule[1] = probs_row([0.2, 0.2, 0.2, 0.2, 0.2])
        # Prefill last position yields next_token=0.
        schedule[2] = probs_row([0.9, 0.025, 0.025, 0.025, 0.025])
        # Row 0 verifies draft d0=1 against top1=3: r=0.1 admitted mismatch.
        schedule[3] = probs_row([0.0, 0.45, 0.0, 0.5, 0.05])
        # Row 1 verifies draft d1=2 match with c=1-0.05/0.9, completing d0.
        schedule[4] = probs_row([0.05, 0.0, 0.9, 0.0, 0.05])
        # Bonus top-1 after both drafts committed.
        schedule[5] = probs_row([0.025, 0.025, 0.025, 0.025, 0.9])

        class Head(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(vocab, d_model))

            def forward(self, x):
                if x.ndim == 1:
                    token = int(round(float(x[0].item())))
                    logits = torch.full((vocab,), -10.0, dtype=x.dtype, device=x.device)
                    logits[token] = 10.0
                    return logits
                return torch.zeros(*x.shape[:-1], vocab, dtype=x.dtype, device=x.device)

        class ScheduleModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(n_layers=1)
                self.embed = torch.nn.Embedding(vocab, d_model)
                self.lm_head = Head()
                self.schedule = schedule

            def forward(self, tokens, kv_cache=None, position_ids=None):
                if position_ids is not None:
                    positions = [int(p) for p in position_ids[0].tolist()]
                else:
                    positions = list(range(tokens.shape[1]))
                hidden = torch.zeros(1, tokens.shape[1], d_model)
                self.lm_head(hidden)
                return torch.stack([self.schedule[p] for p in positions], dim=0).unsqueeze(0)

        class FixedDrafter:
            def __init__(self) -> None:
                self.calls = 0
                self.config = SimpleNamespace(draft_length=2)

            def reset(self) -> None:
                self.calls = 0

            def calibrate_prompt(self, hidden, prompt_tokens, embedding_matrix) -> None:
                return None

            def predict_features(self, parent_features, token_id):
                token = [1, 2][self.calls % 2]
                self.calls += 1
                feature = torch.zeros(d_model, dtype=torch.float32)
                feature[0] = float(token)
                return feature

            def update(self, accepted_pairs, rejected_pairs) -> None:
                return None

        model = ScheduleModel().eval()
        verifier_config = PendConfig(tau_r=0.8, lambda_z=0.0, tau_d=0.5, z0=0.4, w_max=2)
        out = speculative_generate_tokens(
            model,
            [1, 2, 3],
            4,
            FixedDrafter(),
            temperature=0.0,
            max_draft_len=2,
            verifier=PendVerifier(verifier_config),
        )
        # PEND commits mismatch d0=1, then d1=2, and emits bonus token 4.
        assert out == [0, 1, 2, 4]
        strict_out = speculative_generate_tokens(
            model,
            [1, 2, 3],
            4,
            FixedDrafter(),
            temperature=0.0,
            max_draft_len=2,
        )
        # Strict verification rejects d0 and emits correction 3 instead.
        assert strict_out == [0, 3, 2, 4]

    def test_pend_verifier_instance_runs_in_engine(self):
        torch.manual_seed(0)
        cfg = ModelConfig(
            model_type="gpt2",
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            vocab_size=64,
            max_seq_len=128,
            norm_eps=1e-5,
            attention_type="sdpa",
            pe_type="learned",
            norm_type="layernorm",
            activation_type="gelu",
            kv_cache_type="naive",
        )
        model = GPT2Model(cfg).eval()
        prompt = [1, 2, 3, 4, 5]
        drafter = JITDrafter(cfg.d_model, JITDrafterConfig(draft_length=3), device="cpu")
        verifier = PendVerifier(PendConfig())
        out = speculative_generate_tokens(
            model, prompt, 10, drafter, temperature=0.0, max_draft_len=3, verifier=verifier
        )
        assert len(out) == 10
        assert all(0 <= t < 64 for t in out)


def _greedy_sequential(model, prompt, max_new):
    device = next(model.parameters()).device
    kv = {i: {"k": None, "v": None} for i in range(model.config.n_layers)}
    inp = torch.tensor([prompt], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(inp, kv_cache=kv)
    tok = int(logits[0, -1].argmax())
    out = []
    seq_len = len(prompt)
    for _ in range(max_new):
        out.append(tok)
        if len(out) >= max_new:
            break
        with torch.no_grad():
            logits = model(
                torch.tensor([[tok]], dtype=torch.long, device=device),
                kv_cache=kv,
                position_ids=torch.tensor([[seq_len]], dtype=torch.long, device=device),
            )
        seq_len += 1
        tok = int(logits[0, -1].argmax())
    return out
