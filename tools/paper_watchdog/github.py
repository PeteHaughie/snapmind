"""GitHub CLI client used by the PR review follow-up workflow."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

OPEN_PRS_QUERY = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: 50, states: OPEN, orderBy: {field: CREATED_AT, direction: DESC}) {
      nodes {
        number title url isDraft state headRefName baseRefName headRefOid createdAt updatedAt
        reviewDecision mergeable
        author { login }
        reviewRequests(first: 20) {
          nodes { requestedReviewer { ... on Bot { login } ... on User { login } } }
        }
        reviews(last: 50) {
          nodes { author { login } state submittedAt commit { oid } body }
        }
        reviewThreads(first: 100) {
          nodes {
            id isResolved isOutdated path line
            comments(first: 20) {
              nodes { databaseId author { login } body url createdAt }
            }
          }
        }
        comments(last: 30) {
          nodes { author { login } body createdAt url }
        }
        commits(last: 1) {
          nodes { commit { oid statusCheckRollup { state } } }
        }
      }
    }
  }
}
"""

REPLY_RESOLVE_MUTATION = """
mutation($threadId: ID!, $body: String!) {
  addPullRequestReviewThreadReply(input: {pullRequestReviewThreadId: $threadId, body: $body}) {
    comment { id url }
  }
  resolveReviewThread(input: {threadId: $threadId}) {
    thread { id isResolved }
  }
}
"""

COPILOT_LOGIN_PREFIX = "copilot-pull-request-reviewer"


class GitHubError(RuntimeError):
    """Raised when a gh CLI call fails."""


def default_gh_binary() -> str:
    return shutil.which("gh") or "/opt/homebrew/bin/gh"


class GitHubClient:
    def __init__(self, project_root: str | Path, *, binary: str | None = None, timeout: float = 60.0):
        self.project_root = Path(project_root)
        self.binary = binary or default_gh_binary()
        self.timeout = timeout
        self._slug: tuple[str, str] | None = None

    def _run(self, args: list[str]) -> str:
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join(["/opt/homebrew/bin", "/usr/local/bin", env.get("PATH", "")])
        try:
            proc = subprocess.run(
                [self.binary, *args],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise GitHubError(f"gh {' '.join(args[:2])} failed to run: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr.strip() or proc.stdout.strip() or "no output")[:800]
            raise GitHubError(f"gh {' '.join(args[:2])} exited {proc.returncode}: {detail}")
        return proc.stdout

    def repo_slug(self) -> tuple[str, str]:
        if self._slug is None:
            output = self._run(["repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"]).strip()
            if "/" not in output:
                raise GitHubError(f"could not parse repository slug from {output!r}")
            owner, name = output.split("/", 1)
            self._slug = (owner, name)
        return self._slug

    def open_prs(self) -> list[dict[str, Any]]:
        owner, name = self.repo_slug()
        output = self._run(
            [
                "api",
                "graphql",
                "-f",
                f"query={OPEN_PRS_QUERY}",
                "-f",
                f"owner={owner}",
                "-f",
                f"name={name}",
            ]
        )
        try:
            payload = json.loads(output)
        except json.JSONDecodeError as exc:
            raise GitHubError(f"GraphQL returned invalid JSON: {output[:300]!r}") from exc
        if payload.get("errors"):
            raise GitHubError(f"GraphQL errors: {payload['errors'][:2]}")
        nodes = payload.get("data", {}).get("repository", {}).get("pullRequests", {}).get("nodes", [])
        return [_normalise_pr(node) for node in nodes if isinstance(node, dict)]

    def request_copilot_review(self, pr_number: int) -> dict[str, Any]:
        try:
            output = self._run(["pr", "edit", str(pr_number), "--add-reviewer", "@copilot"])
        except GitHubError as exc:
            return {"ok": False, "message": str(exc)}
        return {"ok": True, "message": (output.strip() or f"requested Copilot review on PR #{pr_number}")}

    def reply_and_resolve_thread(self, thread_id: str, body: str) -> dict[str, Any]:
        if not body.strip():
            raise GitHubError("reply body must be non-empty")
        output = self._run(
            [
                "api",
                "graphql",
                "-f",
                f"query={REPLY_RESOLVE_MUTATION}",
                "-f",
                f"threadId={thread_id}",
                "-f",
                f"body={body}",
            ]
        )
        try:
            payload = json.loads(output)
        except json.JSONDecodeError as exc:
            raise GitHubError(f"GraphQL returned invalid JSON: {output[:300]!r}") from exc
        if payload.get("errors"):
            raise GitHubError(f"GraphQL errors: {payload['errors'][:2]}")
        data = payload.get("data", {})
        reply = (data.get("addPullRequestReviewThreadReply") or {}).get("comment") or {}
        resolved = ((data.get("resolveReviewThread") or {}).get("thread") or {}).get("isResolved")
        if resolved is not True:
            raise GitHubError("reply posted but thread did not resolve")
        return {"ok": True, "thread_id": thread_id, "comment_id": reply.get("id"), "comment_url": reply.get("url")}


def _login(value: Any) -> str | None:
    if isinstance(value, dict):
        login = value.get("login")
        return str(login) if login else None
    return None


def _normalise_pr(node: dict[str, Any]) -> dict[str, Any]:
    review_requests: list[str] = []
    for item in (node.get("reviewRequests") or {}).get("nodes", []) or []:
        login = _login((item or {}).get("requestedReviewer"))
        if login:
            review_requests.append(login)

    reviews: list[dict[str, Any]] = []
    for item in (node.get("reviews") or {}).get("nodes", []) or []:
        if not isinstance(item, dict):
            continue
        login = _login(item.get("author"))
        if not login:
            continue
        reviews.append(
            {
                "author": login,
                "state": str(item.get("state") or ""),
                "submitted_at": item.get("submittedAt"),
                "commit_oid": (item.get("commit") or {}).get("oid"),
                "body": item.get("body") or "",
            }
        )

    threads: list[dict[str, Any]] = []
    for thread in (node.get("reviewThreads") or {}).get("nodes", []) or []:
        if not isinstance(thread, dict):
            continue
        comments: list[dict[str, Any]] = []
        for comment in (thread.get("comments") or {}).get("nodes", []) or []:
            if not isinstance(comment, dict):
                continue
            comments.append(
                {
                    "id": comment.get("databaseId"),
                    "author": _login(comment.get("author")) or "unknown",
                    "body": comment.get("body") or "",
                    "url": comment.get("url"),
                    "created_at": comment.get("createdAt"),
                }
            )
        threads.append(
            {
                "id": thread.get("id"),
                "is_resolved": bool(thread.get("isResolved")),
                "is_outdated": bool(thread.get("isOutdated")),
                "path": thread.get("path"),
                "line": thread.get("line"),
                "comments": comments,
            }
        )

    issue_comments: list[dict[str, Any]] = []
    for comment in (node.get("comments") or {}).get("nodes", []) or []:
        if not isinstance(comment, dict):
            continue
        login = _login(comment.get("author")) or "unknown"
        issue_comments.append(
            {
                "author": login,
                "body": comment.get("body") or "",
                "url": comment.get("url"),
                "created_at": comment.get("createdAt"),
            }
        )

    checks_state: str | None = None
    commit_nodes = (node.get("commits") or {}).get("nodes", []) or []
    if commit_nodes and isinstance(commit_nodes[0], dict):
        rollup = ((commit_nodes[0].get("commit") or {}).get("statusCheckRollup")) or {}
        checks_state = rollup.get("state") if isinstance(rollup, dict) else None

    number_raw = node.get("number")
    return {
        "number": int(number_raw) if number_raw is not None else 0,
        "title": node.get("title") or "",
        "url": node.get("url") or "",
        "is_draft": bool(node.get("isDraft")),
        "state": node.get("state") or "OPEN",
        "head_ref": node.get("headRefName") or "",
        "base_ref": node.get("baseRefName") or "main",
        "head_oid": node.get("headRefOid") or "",
        "created_at": node.get("createdAt"),
        "updated_at": node.get("updatedAt"),
        "review_decision": node.get("reviewDecision"),
        "mergeable": node.get("mergeable"),
        "author": _login(node.get("author")) or "",
        "review_requests": review_requests,
        "reviews": reviews,
        "threads": threads,
        "issue_comments": issue_comments,
        "checks_state": checks_state,
    }


def is_copilot(login: str) -> bool:
    return login.startswith(COPILOT_LOGIN_PREFIX)
