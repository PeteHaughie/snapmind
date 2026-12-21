"""Command-line interface for the paper watchdog ledger."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import service
from .config import ConfigError, load_config
from .github import GitHubError
from .hardware import probe_hardware
from .loop import LoopError, dispatch_loop, loop_postrun, loop_verify
from .models import parse_dt
from .opencode_api import OpenCodeError
from .reviews import (
    ReviewError,
    dispatch_reviews,
    review_pass_complete,
    review_postrun,
    review_request_copilot,
    review_thread_reply,
    review_verify,
)
from .service import BLOCKED_REASONS, COMPLETE_STATUSES, DECIDE_STATUSES, DECISION_REASONS, WatchdogError
from .sources import SourceError


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="Path to watchdog config JSON (defaults to the package config).")
    parser.add_argument("--state-dir", help="Override the ledger directory (default: config state_dir).")
    parser.add_argument("--now", help="Override the current time (ISO-8601, for dry runs/tests).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.paper_watchdog",
        description="Deterministic paper discovery and decision ledger for the SnapMind watchdog.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_poll = sub.add_parser("poll", help="Fetch new papers, prefilter, and open a run with candidates.")
    _common(p_poll)
    p_poll.add_argument("--force", action="store_true", help="Abandon a fresh active run and start over.")

    p_decide = sub.add_parser("decide", help="Record a triage decision for a queued/proposed paper.")
    _common(p_decide)
    p_decide.add_argument("paper_id")
    p_decide.add_argument("--status", required=True, choices=DECIDE_STATUSES)
    p_decide.add_argument("--reason", required=True, choices=DECISION_REASONS)
    p_decide.add_argument("--note")

    p_claim = sub.add_parser("claim", help="Claim a proposed paper for implementation (implement mode only).")
    _common(p_claim)
    p_claim.add_argument("paper_id")
    p_claim.add_argument("--note")

    p_complete = sub.add_parser("complete", help="Complete a claimed paper with its outcome and evidence.")
    _common(p_complete)
    p_complete.add_argument("paper_id")
    p_complete.add_argument("--status", required=True, choices=COMPLETE_STATUSES)
    p_complete.add_argument("--reason", required=True, help=f"{DECISION_REASONS} or {BLOCKED_REASONS}")
    p_complete.add_argument("--note")
    p_complete.add_argument("--branch")
    p_complete.add_argument("--pr-url")

    p_finish = sub.add_parser("finish", help="Close the active run, release the lock, and write the digest.")
    _common(p_finish)
    p_finish.add_argument("--failed", action="store_true", help="Mark the run failed instead of finished.")
    p_finish.add_argument("--note")

    p_reopen = sub.add_parser("reopen", help="Manually return a rejected/deferred/blocked paper to the queue.")
    _common(p_reopen)
    p_reopen.add_argument("paper_id")
    p_reopen.add_argument("--note")

    p_add = sub.add_parser("add", help="Manually backfill an older arXiv paper by id.")
    _common(p_add)
    p_add.add_argument("paper_id")

    p_status = sub.add_parser("status", help="Show ledger counts, active run, watermarks, and recent runs.")
    _common(p_status)

    p_hw = sub.add_parser("hardware", help="Probe and print available hardware.")
    _common(p_hw)

    p_dispatch = sub.add_parser(
        "dispatch-loop",
        help="Poll, and if a run is active start an OpenCode Loop job in the persistent watchdog session.",
    )
    _common(p_dispatch)
    p_dispatch.add_argument(
        "--verify-timeout",
        type=float,
        default=5.0,
        help="Seconds to wait for the Loop job state shard to confirm registration.",
    )

    p_verify = sub.add_parser("loop-verify", help="Loop verify hook: exits 0 once the ledger run is closed.")
    _common(p_verify)
    p_verify.add_argument("--run", dest="run_id", required=True)

    p_postrun = sub.add_parser("loop-postrun", help="Loop post-run hook: writes the stop file once the run is closed.")
    _common(p_postrun)
    p_postrun.add_argument("--run", dest="run_id", required=True)

    p_dispatch_reviews = sub.add_parser(
        "dispatch-reviews",
        help="Hourly PR review check: request Copilot review, detect feedback, and dispatch a review-fix loop pass.",
    )
    _common(p_dispatch_reviews)
    p_dispatch_reviews.add_argument("--pr", type=int, help="Only consider this PR number.")
    p_dispatch_reviews.add_argument(
        "--force",
        action="store_true",
        help="Manual override: ignore the review delay window (still respects max_fix_rounds/needs_human).",
    )
    p_dispatch_reviews.add_argument("--verify-timeout", type=float, default=5.0)

    p_review_complete = sub.add_parser(
        "review-pass-complete", help="Close the active review-fix pass (host loop stops)."
    )
    _common(p_review_complete)
    p_review_complete.add_argument("--pr", type=int, required=True)
    p_review_complete.add_argument("--pass", dest="pass_id", required=True)
    p_review_complete.add_argument("--outcome", choices=("fixed", "blocked"), required=True)
    p_review_complete.add_argument("--note")

    p_review_verify = sub.add_parser("review-verify", help="Review loop verify hook: exits 0 once the pass is closed.")
    _common(p_review_verify)
    p_review_verify.add_argument("--pr", type=int, required=True)
    p_review_verify.add_argument("--pass", dest="pass_id", required=True)

    p_review_postrun = sub.add_parser(
        "review-postrun", help="Review loop post-run hook: writes stop file once pass closes."
    )
    _common(p_review_postrun)
    p_review_postrun.add_argument("--pr", type=int, required=True)
    p_review_postrun.add_argument("--pass", dest="pass_id", required=True)

    p_review_copilot = sub.add_parser(
        "review-request-copilot", help="Request or re-request GitHub Copilot review on a PR."
    )
    _common(p_review_copilot)
    p_review_copilot.add_argument("--pr", type=int, required=True)

    p_review_reply = sub.add_parser("review-thread-reply", help="Reply to a review thread and resolve it.")
    _common(p_review_reply)
    p_review_reply.add_argument("--thread-id", required=True)
    p_review_reply.add_argument("--body", required=True)

    return parser


def _json_print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except (ConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    now = parse_dt(args.now) if getattr(args, "now", None) else None
    if getattr(args, "now", None) and now is None:
        print(f"error: could not parse --now {args.now!r}", file=sys.stderr)
        return 2
    state_dir = getattr(args, "state_dir", None)

    try:
        command = args.command
        if command == "poll":
            result = service.poll(cfg, now=now, state_dir=state_dir, force=args.force)
        elif command == "decide":
            result = service.decide(
                cfg, args.paper_id, status=args.status, reason=args.reason, note=args.note, now=now, state_dir=state_dir
            )
        elif command == "claim":
            result = service.claim(cfg, args.paper_id, note=args.note, now=now, state_dir=state_dir)
        elif command == "complete":
            result = service.complete(
                cfg,
                args.paper_id,
                status=args.status,
                reason=args.reason,
                note=args.note,
                branch=args.branch,
                pr_url=args.pr_url,
                now=now,
                state_dir=state_dir,
            )
        elif command == "finish":
            result = service.finish(cfg, now=now, failed=args.failed, note=args.note, state_dir=state_dir)
        elif command == "reopen":
            result = service.reopen(cfg, args.paper_id, note=args.note, now=now, state_dir=state_dir)
        elif command == "add":
            result = service.add(cfg, args.paper_id, now=now, state_dir=state_dir)
        elif command == "status":
            result = service.status(cfg, state_dir=state_dir)
        elif command == "hardware":
            result = probe_hardware()
        elif command == "dispatch-loop":
            result = dispatch_loop(cfg, now=now, state_dir=state_dir, verify_timeout=args.verify_timeout)
        elif command == "loop-verify":
            check = loop_verify(cfg, args.run_id, state_dir=state_dir)
            print(check["message"])
            return 0 if check["ok"] else 1
        elif command == "loop-postrun":
            result = loop_postrun(cfg, args.run_id, now=now, state_dir=state_dir)
        elif command == "dispatch-reviews":
            result = dispatch_reviews(
                cfg,
                now=now,
                state_dir=state_dir,
                pr_filter=args.pr,
                ignore_delay=args.force,
                verify_timeout=args.verify_timeout,
            )
        elif command == "review-pass-complete":
            result = review_pass_complete(
                cfg,
                args.pr,
                args.pass_id,
                outcome=args.outcome,
                note=args.note,
                now=now,
                state_dir=state_dir,
            )
        elif command == "review-verify":
            check = review_verify(cfg, args.pr, args.pass_id, state_dir=state_dir)
            print(check["message"])
            return 0 if check["ok"] else 1
        elif command == "review-postrun":
            result = review_postrun(cfg, args.pr, args.pass_id, now=now, state_dir=state_dir)
        elif command == "review-request-copilot":
            result = review_request_copilot(cfg, args.pr)
        elif command == "review-thread-reply":
            result = review_thread_reply(cfg, args.thread_id, args.body)
        else:  # pragma: no cover - argparse restricts commands
            parser.error(f"unknown command {command!r}")
            return 2
    except (WatchdogError, LoopError, ReviewError, OpenCodeError, GitHubError, SourceError, ConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _json_print(result)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
