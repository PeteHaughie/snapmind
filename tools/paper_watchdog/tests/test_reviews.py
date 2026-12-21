from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tools.paper_watchdog.reviews import (
    ReviewError,
    dispatch_reviews,
    evaluate_pr,
    review_pass_complete,
    review_postrun,
    review_verify,
)
from tools.paper_watchdog.store import Store
from tools.paper_watchdog.tests.helpers import base_config
from tools.paper_watchdog.tests.test_loop import FakeOpenCodeAPI

NOW = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)


def make_thread(
    thread_id: str = "PRRT_1", *, resolved: bool = False, path: str = "snapmind/kv_cache/embed.py"
) -> dict[str, Any]:
    return {
        "id": thread_id,
        "is_resolved": resolved,
        "is_outdated": False,
        "path": path,
        "line": 42,
        "comments": [
            {
                "id": 123,
                "author": "copilot-pull-request-reviewer[bot]",
                "body": "Fix the denominator when alpha rounds to one.",
                "url": "https://github.com/PeteHaughie/snapmind/pull/1#discussion_r123",
                "created_at": "2026-12-21T14:30:00Z",
            }
        ],
    }


def make_pr(
    *,
    number: int = 1,
    head_ref: str = "watchdog/embed-kv",
    head_oid: str = "abc123",
    age_minutes: int = 90,
    threads: list[dict[str, Any]] | None = None,
    reviews: list[dict[str, Any]] | None = None,
    review_requests: list[str] | None = None,
    review_decision: str | None = None,
    checks_state: str | None = None,
    is_draft: bool = False,
) -> dict[str, Any]:
    created = (NOW - timedelta(minutes=age_minutes)).isoformat().replace("+00:00", "Z")
    return {
        "number": number,
        "title": f"watchdog: test PR {number}",
        "url": f"https://github.com/PeteHaughie/snapmind/pull/{number}",
        "is_draft": is_draft,
        "state": "OPEN",
        "head_ref": head_ref,
        "base_ref": "main",
        "head_oid": head_oid,
        "created_at": created,
        "updated_at": created,
        "review_decision": review_decision,
        "mergeable": "MERGEABLE",
        "author": "app/watchdog",
        "review_requests": list(review_requests or []),
        "reviews": list(reviews or []),
        "threads": list(threads or []),
        "issue_comments": [],
        "checks_state": checks_state,
    }


def copilot_review(commit_oid: str = "abc123", state: str = "COMMENTED") -> dict[str, Any]:
    return {
        "author": "copilot-pull-request-reviewer",
        "state": state,
        "submitted_at": "2026-12-21T14:30:00Z",
        "commit_oid": commit_oid,
        "body": "review",
    }


class FakeGitHub:
    def __init__(self, prs: list[dict[str, Any]], *, copilot_ok: bool = True):
        self.prs = prs
        self.copilot_ok = copilot_ok
        self.copilot_requests: list[int] = []
        self.thread_replies: list[tuple[str, str]] = []

    def open_prs(self) -> list[dict[str, Any]]:
        return self.prs

    def request_copilot_review(self, pr_number: int) -> dict[str, Any]:
        self.copilot_requests.append(pr_number)
        return {"ok": self.copilot_ok, "message": "requested" if self.copilot_ok else "Copilot review unavailable"}

    def reply_and_resolve_thread(self, thread_id: str, body: str) -> dict[str, Any]:
        self.thread_replies.append((thread_id, body))
        return {"ok": True, "thread_id": thread_id, "comment_id": "c1", "comment_url": "u"}


def review_cfg() -> dict[str, Any]:
    return base_config(Path("."))["review"]


def test_evaluate_pr_requests_copilot_then_waits_for_delay():
    cfg = review_cfg()
    pr = make_pr(age_minutes=10)
    ev = evaluate_pr(pr, now=NOW, review_cfg=cfg, state=None)
    assert ev["action"] == "request_copilot"
    # Already requested for this head -> waits inside the one-hour window.
    state = {"copilot_request_oid": pr["head_oid"], "copilot_request_ok": 1, "fix_rounds": 0}
    ev = evaluate_pr(pr, now=NOW, review_cfg=cfg, state=state)
    assert ev["action"] == "wait_delay"
    # Pending review after the window -> wait.
    pr_pending = make_pr(age_minutes=90, review_requests=["copilot-pull-request-reviewer[bot]"])
    ev = evaluate_pr(pr_pending, now=NOW, review_cfg=cfg, state=state)
    assert ev["action"] == "wait_review"
    # Copilot unavailable for this head and no review -> wait for a human.
    state_failed = {"copilot_request_oid": pr["head_oid"], "copilot_request_ok": 0, "fix_rounds": 0}
    ev = evaluate_pr(make_pr(age_minutes=90), now=NOW, review_cfg=cfg, state=state_failed)
    assert ev["action"] == "wait_review"


def test_evaluate_pr_open_threads_respect_delay_and_round_cap():
    cfg = review_cfg()
    pr = make_pr(age_minutes=90, threads=[make_thread()], reviews=[copilot_review()])
    ev = evaluate_pr(pr, now=NOW, review_cfg=cfg, state=None)
    assert ev["action"] == "dispatch_fix"
    assert ev["needs_fix"] and len(ev["open_threads"]) == 1
    assert "1 open review thread" in ev["reason"]

    # Fresh PR with feedback waits for the one-hour window; force bypasses delay.
    fresh = make_pr(age_minutes=20, threads=[make_thread()], reviews=[copilot_review()])
    ev = evaluate_pr(fresh, now=NOW, review_cfg=cfg, state=None)
    assert ev["action"] == "wait_delay"
    ev = evaluate_pr(fresh, now=NOW, review_cfg=cfg, state=None, ignore_delay=True)
    assert ev["action"] == "dispatch_fix"

    # Delay also applies after a previous review pass finished.
    state = {"last_pass_finished_at": (NOW - timedelta(minutes=10)).isoformat().replace("+00:00", "Z"), "fix_rounds": 1}
    ev = evaluate_pr(pr, now=NOW, review_cfg=cfg, state=state)
    assert ev["action"] == "wait_delay"

    # Cap and needs_human stop automatic dispatch.
    state_cap = {"fix_rounds": cfg["max_fix_rounds"]}
    ev = evaluate_pr(pr, now=NOW, review_cfg=cfg, state=state_cap)
    assert ev["action"] == "needs_human"
    state_human = {"fix_rounds": 1, "needs_human": 1}
    ev = evaluate_pr(pr, now=NOW, review_cfg=cfg, state=state_human)
    assert ev["action"] == "needs_human"


def test_evaluate_pr_changes_requested_failing_checks_and_settled():
    cfg = review_cfg()
    changes = make_pr(
        age_minutes=90,
        reviews=[
            {
                "author": "reviewer",
                "state": "CHANGES_REQUESTED",
                "submitted_at": "2026-12-21T14:00:00Z",
                "commit_oid": "abc123",
                "body": "please fix",
            }
        ],
        review_decision="CHANGES_REQUESTED",
    )
    ev = evaluate_pr(changes, now=NOW, review_cfg=cfg, state=None)
    assert ev["action"] == "dispatch_fix" and ev["changes_requested"]

    failing = make_pr(age_minutes=90, reviews=[copilot_review()], checks_state="FAILURE")
    assert evaluate_pr(failing, now=NOW, review_cfg=cfg, state=None)["action"] == "dispatch_fix"

    clean = make_pr(age_minutes=90, reviews=[copilot_review()])
    ev = evaluate_pr(clean, now=NOW, review_cfg=cfg, state=None)
    assert ev["action"] == "settled" and ev["status"] == "issues_closed_awaiting_merge"

    approved = make_pr(age_minutes=90, reviews=[copilot_review()], review_decision="APPROVED")
    ev = evaluate_pr(approved, now=NOW, review_cfg=cfg, state=None)
    assert ev["action"] == "settled" and ev["status"] == "approved_awaiting_merge"

    draft = make_pr(age_minutes=90, is_draft=True)
    assert evaluate_pr(draft, now=NOW, review_cfg=cfg, state=None)["action"] == "wait_draft"

    # Reviews for an older commit do not count as a review on the new head.
    stale_review = make_pr(age_minutes=90, head_oid="def456", reviews=[copilot_review("abc123")])
    ev = evaluate_pr(stale_review, now=NOW, review_cfg=cfg, state=None)
    assert ev["action"] == "request_copilot"


def test_dispatch_reviews_full_fix_pass_lifecycle(tmp_path: Path):
    cfg = base_config(tmp_path)
    state = cfg["state_dir"]
    pr = make_pr(age_minutes=90, threads=[make_thread("PRRT_A")], reviews=[copilot_review()])
    gh = FakeGitHub([pr])
    api = FakeOpenCodeAPI(tmp_path)
    result = dispatch_reviews(
        cfg,
        now=NOW,
        client=gh,
        api=api,
        project_root=tmp_path,
        state_dir=state,
        verify_timeout=1.0,
    )
    assert result["checked"] == 1 and result["dispatched"] is True
    item = result["prs"][0]
    assert item["action"] == "dispatch_fix"
    pass_id = item["pass_id"]
    assert pass_id.startswith("pr1-")
    assert item["session_id"].startswith("ses_fake")
    assert item["job_id"] == "job1"
    assert item["model"] == {"providerID": "opencode", "id": "deepseek-v4.1-flash", "variant": "default"}
    assert item["max_runs"] == 8 and item["max_runtime_minutes"] == 60

    # Loop job command + files.
    assert [c[1] for c in api.commands] == ["loop-clear", "loop"]
    text = api.commands[1][2]
    assert "0s --name snapmind-pr-review" in text
    assert "--max-runs 8" in text and "--max-runtime 60m" in text
    assert f"review-verify --pr 1 --pass {pass_id}" in text
    assert f"review-postrun --pr 1 --pass {pass_id}" in text
    assert "--ask-never" in text and "--no-overlap" in text
    pass_dir = Path(state) / "reviews" / "1" / pass_id
    prompt = (pass_dir / "PROMPT.md").read_text(encoding="utf-8")
    progress = (pass_dir / "PROGRESS.md").read_text(encoding="utf-8")
    assert "PR #1 review-fix pass" in prompt and "PRRT_A" in prompt
    assert "Fix the denominator" in prompt
    assert f"review-pass-complete --pr 1 --pass {pass_id}" in prompt
    assert "review-request-copilot --pr 1" in prompt
    assert "Do not touch the stop file" in prompt
    assert "fix each finding" in prompt.lower() or "For every unresolved thread" in prompt
    assert "- [ ]" in progress and pass_id in progress

    with Store(Path(state) / "state.sqlite") as store:
        pr_state = store.get_pr_review(1)
        assert pr_state is not None
        assert pr_state["status"] == "fixing" and pr_state["fix_rounds"] == 1
        assert pr_state["last_pass_id"] == pass_id
        active = store.active_review_pass(1)
        assert active is not None and active["pass_id"] == pass_id

    # Hooks keep the review loop alive while pass is active.
    check = review_verify(cfg, 1, pass_id, state_dir=state, project_root=tmp_path)
    assert check["ok"] is False and "still active" in check["message"]
    post = review_postrun(cfg, 1, pass_id, now=NOW, state_dir=state, project_root=tmp_path)
    assert post["stop"] is False
    stop_file = pass_dir / "DONE"
    assert not stop_file.exists()

    # While active, another hourly check dispatches nothing.
    blocked = dispatch_reviews(
        cfg, now=NOW + timedelta(minutes=5), client=gh, api=api, project_root=tmp_path, state_dir=state
    )
    assert blocked["dispatched"] is False and blocked["checked"] == 0
    assert len(api.commands) == 2

    # Agent closes the pass; hooks stop the loop.
    completed = review_pass_complete(
        cfg, 1, pass_id, outcome="fixed", note="fixed and tested", now=NOW + timedelta(minutes=10), state_dir=state
    )
    assert completed["pass"]["status"] == "finished" and completed["pass"]["outcome"] == "fixed"
    assert review_verify(cfg, 1, pass_id, state_dir=state, project_root=tmp_path)["ok"] is True
    post = review_postrun(cfg, 1, pass_id, now=NOW + timedelta(minutes=11), state_dir=state, project_root=tmp_path)
    assert post["stop"] is True and stop_file.exists()
    with Store(Path(state) / "state.sqlite") as store:
        pr_state = store.get_pr_review(1)
        assert pr_state is not None and pr_state["status"] == "watching" and pr_state["needs_human"] == 0
        assert pr_state["last_pass_finished_at"] is not None

    # Still inside the post-pass delay with the thread still present -> wait.
    wait = dispatch_reviews(
        cfg, now=NOW + timedelta(minutes=20), client=gh, api=api, project_root=tmp_path, state_dir=state
    )
    assert wait["dispatched"] is False and wait["prs"][0]["action"] == "wait_delay"
    # After the delay with the thread still open -> second pass, fix_rounds increments.
    second = dispatch_reviews(
        cfg, now=NOW + timedelta(minutes=80), client=gh, api=api, project_root=tmp_path, state_dir=state
    )
    assert second["dispatched"] is True
    assert second["prs"][0]["action"] == "dispatch_fix" and second["prs"][0]["fix_rounds"] == 2
    second_pass = second["prs"][0]["pass_id"]
    assert second_pass != pass_id
    review_pass_complete(
        cfg, 1, second_pass, outcome="fixed", note="ok", now=NOW + timedelta(minutes=81), state_dir=state
    )
    review_postrun(cfg, 1, second_pass, now=NOW + timedelta(minutes=82), state_dir=state, project_root=tmp_path)

    # Threads resolved and review on head -> settled after delay, no model turn.
    gh.prs = [make_pr(age_minutes=220, threads=[], reviews=[copilot_review()])]
    settled = dispatch_reviews(
        cfg, now=NOW + timedelta(hours=3), client=gh, api=api, project_root=tmp_path, state_dir=state
    )
    assert settled["dispatched"] is False
    assert settled["prs"][0]["action"] == "settled"
    assert settled["prs"][0]["reason"].startswith("review on current head has no unresolved issues")
    assert len(api.commands) == 4  # only the two passes produced commands


def test_dispatch_reviews_requests_copilot_once_and_respects_filter(tmp_path: Path):
    cfg = base_config(tmp_path)
    state = cfg["state_dir"]
    young = make_pr(number=2, head_ref="watchdog/new-pr", age_minutes=10)
    non_watchdog = make_pr(number=3, head_ref="feature/other", age_minutes=10)
    gh = FakeGitHub([young, non_watchdog], copilot_ok=True)
    api = FakeOpenCodeAPI(tmp_path)
    result = dispatch_reviews(cfg, now=NOW, client=gh, api=api, project_root=tmp_path, state_dir=state)
    assert result["checked"] == 1  # feature branch ignored
    item = result["prs"][0]
    assert item["number"] == 2 and item["action"] == "request_copilot"
    assert item["copilot_request"]["ok"] is True
    assert gh.copilot_requests == [2]
    with Store(Path(state) / "state.sqlite") as store:
        st = store.get_pr_review(2)
        assert st is not None
        assert st["copilot_request_oid"] == young["head_oid"] and st["copilot_request_ok"] == 1
    # Not requested again for the same head.
    again = dispatch_reviews(
        cfg, now=NOW + timedelta(minutes=5), client=gh, api=api, project_root=tmp_path, state_dir=state
    )
    assert again["prs"][0]["action"] == "wait_delay"
    assert gh.copilot_requests == [2]
    # Unavailable Copilot is recorded and does not block later fix passes.
    failing_gh = FakeGitHub(
        [
            make_pr(
                number=4, head_ref="watchdog/x", age_minutes=90, threads=[make_thread("T4")], reviews=[copilot_review()]
            )
        ],
        copilot_ok=False,
    )
    res = dispatch_reviews(
        cfg, now=NOW, client=failing_gh, api=FakeOpenCodeAPI(tmp_path), project_root=tmp_path, state_dir=state
    )
    assert res["dispatched"] is True and res["prs"][0]["action"] == "dispatch_fix"


def test_dispatch_reviews_blocked_pass_sets_needs_human_and_pr_filter(tmp_path: Path):
    cfg = base_config(tmp_path)
    state = cfg["state_dir"]
    gh = FakeGitHub(
        [
            make_pr(
                number=5, head_ref="watchdog/y", age_minutes=90, threads=[make_thread("T5")], reviews=[copilot_review()]
            )
        ]
    )
    api = FakeOpenCodeAPI(tmp_path)
    # pr_filter for a different PR -> nothing checked.
    none = dispatch_reviews(cfg, now=NOW, client=gh, api=api, project_root=tmp_path, state_dir=state, pr_filter=99)
    assert none["checked"] == 0 and none["dispatched"] is False
    res = dispatch_reviews(cfg, now=NOW, client=gh, api=api, project_root=tmp_path, state_dir=state)
    pass_id = res["prs"][0]["pass_id"]
    review_pass_complete(
        cfg, 5, pass_id, outcome="blocked", note="cannot fix", now=NOW + timedelta(minutes=5), state_dir=state
    )
    review_postrun(cfg, 5, pass_id, now=NOW + timedelta(minutes=6), state_dir=state, project_root=tmp_path)
    with Store(Path(state) / "state.sqlite") as store:
        st = store.get_pr_review(5)
        assert st is not None and st["needs_human"] == 1 and st["status"] == "needs_human"
    nxt = dispatch_reviews(
        cfg, now=NOW + timedelta(hours=3), client=gh, api=api, project_root=tmp_path, state_dir=state
    )
    assert nxt["dispatched"] is False and nxt["prs"][0]["action"] == "needs_human"
    assert len(api.commands) == 2  # only the first pass


def test_stale_active_review_pass_is_abandoned(tmp_path: Path):
    cfg = base_config(tmp_path)
    state = Path(cfg["state_dir"])
    with Store(state / "state.sqlite") as store:
        store.create_review_pass(
            pass_id="pr7-old",
            pr_number=7,
            pr_url="u",
            branch="watchdog/old",
            head_oid="x",
            started_at="2026-12-21T10:00:00Z",
        )
        store.update_pr_review(7, "2026-12-21T10:00:00Z", status="fixing", fix_rounds=1)
    gh = FakeGitHub(
        [
            make_pr(
                number=7,
                head_ref="watchdog/old",
                age_minutes=90,
                threads=[make_thread("T7")],
                reviews=[copilot_review()],
            )
        ]
    )
    api = FakeOpenCodeAPI(tmp_path)
    result = dispatch_reviews(cfg, now=NOW, client=gh, api=api, project_root=tmp_path, state_dir=str(state))
    assert result["dispatched"] is True
    new_pass = result["prs"][0]["pass_id"]
    assert new_pass != "pr7-old"
    with Store(state / "state.sqlite") as store:
        old = store.get_review_pass("pr7-old")
        assert old is not None and old["status"] == "abandoned"
        st = store.get_pr_review(7)
        assert st is not None and st["fix_rounds"] == 2


def test_cli_review_hooks_and_config_errors(tmp_path: Path, capsys):
    from tools.paper_watchdog.cli import main
    from tools.paper_watchdog.config import ConfigError, load_config, validate_config

    cfg = base_config(tmp_path)
    state = cfg["state_dir"]
    with Store(Path(state) / "state.sqlite") as store:
        store.update_pr_review(1, "2026-12-21T14:00:00Z", status="fixing", fix_rounds=1)
        store.create_review_pass(
            pass_id="p1",
            pr_number=1,
            pr_url="u",
            branch="watchdog/embed-kv",
            head_oid="abc",
            started_at="2026-12-21T14:00:00Z",
        )
    assert main(["review-verify", "--pr", "1", "--pass", "p1", "--state-dir", state]) == 1
    assert "still active" in capsys.readouterr().out
    assert main(["review-postrun", "--pr", "1", "--pass", "p1", "--state-dir", state]) == 0
    assert json.loads(capsys.readouterr().out)["stop"] is False
    assert (
        main(
            [
                "review-pass-complete",
                "--pr",
                "1",
                "--pass",
                "p1",
                "--outcome",
                "fixed",
                "--note",
                "done",
                "--state-dir",
                state,
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["review-verify", "--pr", "1", "--pass", "p1", "--state-dir", state]) == 0
    assert "closed" in capsys.readouterr().out
    assert main(["review-postrun", "--pr", "1", "--pass", "p1", "--state-dir", state]) == 0
    post = json.loads(capsys.readouterr().out)
    assert post["stop"] is True and Path(post["stop_file"]).exists()
    with pytest.raises(ReviewError, match="already finished"):
        review_pass_complete(cfg, 1, "p1", outcome="fixed", state_dir=state)
    with pytest.raises(ReviewError, match="unknown review pass"):
        review_pass_complete(cfg, 99, "nope", outcome="fixed", state_dir=state)

    loaded = load_config()
    loaded["review"]["delay_minutes"] = 0
    with pytest.raises(ConfigError, match="review.delay_minutes"):
        validate_config(loaded)
    loaded = load_config()
    loaded["review"]["enabled"] = "yes"
    with pytest.raises(ConfigError, match="review.enabled"):
        validate_config(loaded)
