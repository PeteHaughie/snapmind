from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tools.paper_watchdog.github import GitHubClient, GitHubError, _normalise_pr, is_copilot


class FakeProc:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_normalise_pr_extracts_threads_reviews_and_checks():
    node = {
        "number": 7,
        "title": "T",
        "url": "https://github.com/o/r/pull/7",
        "isDraft": True,
        "state": "OPEN",
        "headRefName": "watchdog/x",
        "baseRefName": "main",
        "headRefOid": "abc",
        "createdAt": "2026-12-21T10:00:00Z",
        "updatedAt": "2026-12-21T11:00:00Z",
        "reviewDecision": "CHANGES_REQUESTED",
        "mergeable": "MERGEABLE",
        "author": {"login": "app/watchdog"},
        "reviewRequests": {
            "nodes": [
                {"requestedReviewer": {"login": "copilot-pull-request-reviewer"}},
                {"requestedReviewer": {"login": "alice"}},
                {"requestedReviewer": None},
            ]
        },
        "reviews": {
            "nodes": [
                {
                    "author": {"login": "copilot-pull-request-reviewer"},
                    "state": "COMMENTED",
                    "submittedAt": "2026-12-21T12:00:00Z",
                    "commit": {"oid": "abc"},
                    "body": "summary",
                },
                {"author": None, "state": "COMMENTED"},
            ]
        },
        "reviewThreads": {
            "nodes": [
                {
                    "id": "PRRT_1",
                    "isResolved": False,
                    "isOutdated": True,
                    "path": "file.py",
                    "line": 10,
                    "comments": {
                        "nodes": [
                            {
                                "databaseId": 99,
                                "author": {"login": "copilot-pull-request-reviewer"},
                                "body": "fix this",
                                "url": "https://x/99",
                                "createdAt": "2026-12-21T12:01:00Z",
                            }
                        ]
                    },
                }
            ]
        },
        "comments": {"nodes": [{"author": {"login": "alice"}, "body": "hi", "url": "u", "createdAt": "t"}]},
        "commits": {"nodes": [{"commit": {"oid": "abc", "statusCheckRollup": {"state": "FAILURE"}}}]},
    }
    pr = _normalise_pr(node)
    assert pr["number"] == 7 and pr["is_draft"] is True and pr["head_ref"] == "watchdog/x"
    assert pr["review_requests"] == ["copilot-pull-request-reviewer", "alice"]
    assert pr["reviews"] == [
        {
            "author": "copilot-pull-request-reviewer",
            "state": "COMMENTED",
            "submitted_at": "2026-12-21T12:00:00Z",
            "commit_oid": "abc",
            "body": "summary",
        }
    ]
    assert pr["threads"][0]["id"] == "PRRT_1" and pr["threads"][0]["is_outdated"] is True
    assert pr["threads"][0]["comments"][0]["id"] == 99
    assert pr["checks_state"] == "FAILURE"
    assert pr["issue_comments"][0]["author"] == "alice"
    assert is_copilot("copilot-pull-request-reviewer") and is_copilot("copilot-pull-request-reviewer[bot]")
    assert not is_copilot("alice")


def test_request_copilot_review_success_and_failure(monkeypatch):
    calls: list[list[str]] = []

    def fake_ok(args, **kwargs):
        calls.append(list(args))
        return FakeProc(0, "✓ requested")

    monkeypatch.setattr(subprocess, "run", fake_ok)
    gh = GitHubClient(Path("/tmp"), binary="gh-test")
    res = gh.request_copilot_review(4)
    assert res["ok"] is True
    assert calls[0] == ["gh-test", "pr", "edit", "4", "--add-reviewer", "@copilot"]

    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: FakeProc(1, "", "Copilot unavailable"))
    res = gh.request_copilot_review(4)
    assert res["ok"] is False and "Copilot unavailable" in res["message"]


def test_reply_and_resolve_thread(monkeypatch):
    calls: list[list[str]] = []
    payload = {
        "data": {
            "addPullRequestReviewThreadReply": {"comment": {"id": "c1", "url": "u1"}},
            "resolveReviewThread": {"thread": {"id": "T", "isResolved": True}},
        }
    }

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return FakeProc(0, json.dumps(payload))

    monkeypatch.setattr(subprocess, "run", fake_run)
    gh = GitHubClient(Path("/tmp"), binary="gh-test")
    res = gh.reply_and_resolve_thread("PRRT_1", "Fixed in abc123")
    assert res == {"ok": True, "thread_id": "PRRT_1", "comment_id": "c1", "comment_url": "u1"}
    args = calls[0]
    assert args[:4] == ["gh-test", "api", "graphql", "-f"]
    assert "threadId=PRRT_1" in args and "body=Fixed in abc123" in args
    assert any("addPullRequestReviewThreadReply" in a for a in args)

    with pytest.raises(GitHubError, match="non-empty"):
        gh.reply_and_resolve_thread("PRRT_1", "   ")
    bad = {
        "data": {
            "addPullRequestReviewThreadReply": {"comment": {"id": "c1"}},
            "resolveReviewThread": {"thread": {"isResolved": False}},
        }
    }
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: FakeProc(0, json.dumps(bad)))
    with pytest.raises(GitHubError, match="did not resolve"):
        gh.reply_and_resolve_thread("PRRT_1", "body")
