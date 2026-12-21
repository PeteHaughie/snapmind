"""Watchdog service: poll sources, manage the ledger, enforce run rules."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .config import validate_config
from .digest import write_digest
from .hardware import probe_hardware
from .models import ensure_utc, format_dt, make_run_id, parse_dt, utcnow
from .sources import (
    Fetcher,
    SourceError,
    canonical_arxiv_id,
    fetch_arxiv,
    fetch_arxiv_by_id,
    fetch_hf_daily,
    merge_papers,
    window_start_for,
)
from .store import Store

SOURCE_ORDER = ("arxiv", "hf_daily")
DECIDE_STATUSES = ("rejected", "deferred", "proposed")
DECISION_REASONS = (
    "implement-now",
    "out-of-scope",
    "duplicate",
    "needs-training",
    "needs-hardware",
    "needs-detail",
    "low-value",
    "reopened",
    "other",
)
BLOCKED_REASONS = (
    "implementation-failed",
    "test-failed",
    "budget-exceeded",
    "merge-conflict",
    "other",
)
COMPLETE_STATUSES = ("implemented", "blocked", "rejected", "deferred")
REOPENABLE = ("rejected", "deferred", "blocked")


class WatchdogError(RuntimeError):
    """Raised when a watchdog operation is not allowed."""


def state_dir_for(cfg: dict[str, Any], state_dir: str | Path | None = None) -> Path:
    return Path(state_dir) if state_dir is not None else Path(cfg.get("state_dir", ".watchdog"))


def _open_store(cfg: dict[str, Any], state_dir: str | Path | None = None) -> Store:
    return Store(state_dir_for(cfg, state_dir) / "state.sqlite")


def _keyword_regex(keyword: str) -> re.Pattern[str]:
    escaped = re.escape(keyword.strip().lower())
    # Whole-token match with optional plural so "rope" does not match "Europe".
    return re.compile(rf"(?<![a-z0-9]){escaped}(?:s|es)?(?![a-z0-9])")


def _text_matches(keyword: str, text: str) -> bool:
    return bool(_keyword_regex(keyword).search(text))


def score_paper(paper: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, str | None, float]:
    """Deterministic relevance score. Returns (passed, rejection_reason, score)."""
    pf = cfg.get("prefilter", {})
    title = str(paper.get("title", "")).lower()
    text = f"{title}\n{str(paper.get('abstract', '')).lower()}"
    for keyword in pf.get("exclude_keywords", []):
        kw = str(keyword).strip()
        if kw and _text_matches(kw, text):
            return False, f"excluded keyword: {kw.lower()}", 0.0
    score = 0.0
    title_bonus = float(pf.get("title_bonus_multiplier", 1.0))
    for keyword, weight in pf.get("weighted_keywords", {}).items():
        kw = str(keyword).strip()
        if not kw:
            continue
        try:
            w = float(weight)
        except (TypeError, ValueError):
            continue
        if _text_matches(kw, text):
            score += w
            if _text_matches(kw, title):
                score += w * title_bonus
    min_score = float(pf.get("min_score", 0))
    if score < min_score:
        return False, f"relevance score {score:g} below {min_score:g}", score
    return True, None, score


def prefilter_paper(paper: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, str | None]:
    """Backward-friendly wrapper returning only (passed, rejection_reason)."""
    passed, reason, _ = score_paper(paper, cfg)
    return passed, reason


def _unique_run_id(store: Store, now: datetime) -> str:
    base = make_run_id(now)
    if not store.run_exists(base):
        return base
    for suffix in range(2, 1000):
        candidate = f"{base}-{suffix}"
        if not store.run_exists(candidate):
            return candidate
    raise WatchdogError("could not allocate a unique run id")


def _acquire_run(
    store: Store,
    state_dir: Path,
    *,
    now: datetime,
    ttl_minutes: int,
    force: bool,
) -> str:
    """Ensure no fresh active run exists, write the lock file, and return a new run id."""
    now = ensure_utc(now)
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "run.lock"

    active = store.active_run()
    if active is not None:
        started = parse_dt(active.get("started_at"))
        fresh = started is not None and now - started < timedelta(minutes=ttl_minutes)
        if fresh and not force:
            raise WatchdogError(
                f"run {active['run_id']} is still active (started {active['started_at']}); "
                "finish it first or pass --force"
            )
        store.abandon_run(
            active["run_id"],
            finished_at=format_dt(now),
            notes="abandoned: force" if force else "abandoned: lock expired",
        )
        store.reset_in_progress(note="run abandoned before completion")

    if lock_path.exists():
        try:
            lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
            started = parse_dt(lock_data.get("started_at"))
        except (OSError, json.JSONDecodeError):
            started = None
        fresh = started is not None and now - started < timedelta(minutes=ttl_minutes)
        if fresh and not force:
            raise WatchdogError(
                f"lock file {lock_path} is held by run {lock_data.get('run_id')!r}; finish it or pass --force"
            )
        lock_path.unlink(missing_ok=True)

    run_id = _unique_run_id(store, now)
    payload = json.dumps({"run_id": run_id, "started_at": format_dt(now), "pid": os.getpid()})
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise WatchdogError(f"another poll acquired {lock_path}; retry later") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(payload)
    return run_id


def _release_lock(state_dir: Path) -> None:
    (state_dir / "run.lock").unlink(missing_ok=True)


def _write_run_digest(
    store: Store,
    state_dir: Path,
    run_id: str,
    *,
    note: str | None = None,
) -> Path:
    run = store.get_run(run_id)
    if run is None:
        raise WatchdogError(f"unknown run {run_id}")
    decisions = store.decisions_for_run(run_id)
    papers = {p["id"]: p.get("title", "") for p in store.all_papers()}
    counts = store.counts()
    return write_digest(state_dir, run, decisions, counts, papers, note=note)


def poll(
    cfg: dict[str, Any],
    *,
    now: datetime | None = None,
    fetchers: dict[str, Fetcher] | None = None,
    state_dir: str | Path | None = None,
    hardware: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch new papers, prefilter, and return up to the candidate cap."""
    validate_config(cfg)
    now = ensure_utc(now or utcnow())
    now_iso = format_dt(now)
    sdir = state_dir_for(cfg, state_dir)
    caps = cfg.get("caps", {})
    ttl = int(caps.get("lock_ttl_minutes", 180))

    with _open_store(cfg, sdir) as store:
        run_id = _acquire_run(store, sdir, now=now, ttl_minutes=ttl, force=force)
        hw = hardware if hardware is not None else probe_hardware()
        enabled = [name for name in SOURCE_ORDER if cfg.get("sources", {}).get(name)]
        source_windows: list[datetime] = []
        for name in enabled:
            src_cfg = cfg.get(name, {})
            last = parse_dt(store.meta_get(f"last_poll:{name}"))
            ws = window_start_for(
                last,
                now,
                lookback_days=int(src_cfg.get("lookback_days", cfg.get("arxiv", {}).get("lookback_days", 3))),
                overlap_hours=int(src_cfg.get("overlap_hours", cfg.get("arxiv", {}).get("overlap_hours", 12))),
            )
            source_windows.append(ws)
        window_start = min(source_windows) if source_windows else now
        store.create_run(
            run_id=run_id,
            started_at=now_iso,
            mode=cfg["mode"],
            window_start=format_dt(window_start),
            window_end=now_iso,
            hardware=hw,
        )

        source_report: dict[str, dict[str, Any]] = {}
        total_new = 0
        queued_new = 0
        screened_new = 0
        source_errors = 0
        for name in enabled:
            src_cfg = cfg.get(name, {})
            last = parse_dt(store.meta_get(f"last_poll:{name}"))
            ws = window_start_for(
                last,
                now,
                lookback_days=int(src_cfg.get("lookback_days", cfg.get("arxiv", {}).get("lookback_days", 3))),
                overlap_hours=int(src_cfg.get("overlap_hours", cfg.get("arxiv", {}).get("overlap_hours", 12))),
            )
            fetcher = (fetchers or {}).get(name)
            entry: dict[str, Any] = {
                "fetched": 0,
                "new": 0,
                "error": None,
                "window_start": format_dt(ws),
            }
            try:
                if name == "arxiv":
                    papers = fetch_arxiv(cfg, window_start=ws, now=now, fetcher=fetcher)
                elif name == "hf_daily":
                    papers = fetch_hf_daily(cfg, window_start=ws, now=now, fetcher=fetcher)
                else:  # pragma: no cover - validate_config guards this
                    raise SourceError(f"unknown source {name}")
            except Exception as exc:
                source_errors += 1
                entry["error"] = f"{type(exc).__name__}: {exc}"
                source_report[name] = entry
                continue

            entry["fetched"] = len(papers)
            # Merge duplicates inside the batch (e.g. overlapping window) before upserting.
            batch: dict[str, Any] = {}
            for paper in papers:
                if paper.id in batch:
                    batch[paper.id] = merge_papers(batch[paper.id], paper)
                else:
                    batch[paper.id] = paper
            new_ids: list[str] = []
            for paper in batch.values():
                outcome = store.upsert_paper(paper, now_iso)
                if outcome == "new":
                    entry["new"] += 1
                    total_new += 1
                    new_ids.append(paper.id)
            for pid in new_ids:
                row = store.get_paper(pid)
                if row is None:  # pragma: no cover - defensive
                    continue
                passed, reason, score = score_paper(row, cfg)
                store.set_paper_score(pid, score)
                if passed:
                    store.set_paper_decision(pid, status="queued", reason=None, note=None, now_iso=now_iso)
                    queued_new += 1
                else:
                    store.set_paper_decision(pid, status="screened_out", reason=reason, note=None, now_iso=now_iso)
                    screened_new += 1
            store.meta_set(f"last_poll:{name}", now_iso)
            source_report[name] = entry

        cap = int(caps.get("candidates_per_run", 20))
        candidates = store.next_candidates(cap)
        proposed_carried = sum(1 for c in candidates if c["status"] == "proposed")
        queued_carried = sum(1 for c in candidates if c["status"] == "queued")
        report = {
            "sources": source_report,
            "new": total_new,
            "prefilter": {"queued": queued_new, "screened_out": screened_new},
            "candidates": len(candidates),
            "proposed_carried": proposed_carried,
            "queued_carried": queued_carried,
            "cap": cap,
        }
        store.update_run_report(run_id, report)

        if not candidates:
            all_failed = bool(enabled) and source_errors == len(enabled)
            status = "failed" if all_failed else "finished"
            note = "all sources failed" if all_failed else "no candidates"
            store.finish_run(run_id, finished_at=now_iso, status=status, notes=note)
            _release_lock(sdir)
            digest_path = _write_run_digest(store, sdir, run_id, note=note)
            return {
                "run_id": run_id,
                "active": False,
                "status": status,
                "mode": cfg["mode"],
                "window": {"start": format_dt(window_start), "end": now_iso},
                "sources": source_report,
                "counts": {"new": total_new, "queued_new": queued_new, "screened_out_new": screened_new},
                "candidates": [],
                "proposed_carried": 0,
                "hardware": hw,
                "digest_path": str(digest_path),
                "next_step": "No candidates; run finished automatically.",
            }

        return {
            "run_id": run_id,
            "active": True,
            "status": "active",
            "mode": cfg["mode"],
            "window": {"start": format_dt(window_start), "end": now_iso},
            "sources": source_report,
            "counts": {"new": total_new, "queued_new": queued_new, "screened_out_new": screened_new},
            "candidates": candidates,
            "proposed_carried": proposed_carried,
            "hardware": hw,
            "caps": caps,
            "digest_path": None,
            "next_step": (
                "Triage candidates per docs/watchdog/RUNBOOK.md, record decisions, "
                "implement at most one if mode is implement, then run finish."
            ),
        }


def finish(
    cfg: dict[str, Any],
    *,
    now: datetime | None = None,
    failed: bool = False,
    note: str | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    validate_config(cfg)
    now = ensure_utc(now or utcnow())
    now_iso = format_dt(now)
    sdir = state_dir_for(cfg, state_dir)
    with _open_store(cfg, sdir) as store:
        active = store.active_run()
        if active is None:
            raise WatchdogError("no active run")
        run_id = active["run_id"]
        stuck = store.reset_in_progress(note="run finished while paper was in progress")
        for pid in stuck:
            store.record_decision(
                run_id=run_id,
                paper_id=pid,
                status="blocked",
                reason="budget-exceeded",
                note="run finished while paper was in progress",
                branch=None,
                pr_url=None,
                now_iso=now_iso,
            )
        status = "failed" if failed else "finished"
        store.finish_run(run_id, finished_at=now_iso, status=status, notes=note)
        _release_lock(sdir)
        digest_path = _write_run_digest(store, sdir, run_id, note=note)
        decisions = store.decisions_for_run(run_id)
        return {
            "run_id": run_id,
            "status": status,
            "digest_path": str(digest_path),
            "decisions": decisions,
            "counts": store.counts(),
        }


def decide(
    cfg: dict[str, Any],
    paper_id: str,
    *,
    status: str,
    reason: str,
    note: str | None = None,
    now: datetime | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    validate_config(cfg)
    if status not in DECIDE_STATUSES:
        raise WatchdogError(f"status must be one of {DECIDE_STATUSES}")
    if reason not in DECISION_REASONS:
        raise WatchdogError(f"reason must be one of {DECISION_REASONS}")
    if status == "proposed" and reason != "implement-now":
        raise WatchdogError("status 'proposed' requires reason 'implement-now'")
    if status in ("rejected", "deferred") and reason == "implement-now":
        raise WatchdogError(f"status '{status}' cannot use reason 'implement-now'")
    now = ensure_utc(now or utcnow())
    now_iso = format_dt(now)
    with _open_store(cfg, state_dir) as store:
        active = store.active_run()
        if active is None:
            raise WatchdogError("no active run; run poll first")
        paper = store.get_paper(paper_id)
        if paper is None:
            raise WatchdogError(f"unknown paper {paper_id!r}")
        if paper["status"] not in ("ingested", "queued", "proposed"):
            raise WatchdogError(
                f"paper {paper_id} is '{paper['status']}'; only queued/proposed/ingested papers can be decided"
            )
        store.set_paper_decision(
            paper_id, status=status, reason=reason, note=note, run_id=active["run_id"], now_iso=now_iso
        )
        store.record_decision(
            run_id=active["run_id"],
            paper_id=paper_id,
            status=status,
            reason=reason,
            note=note,
            branch=None,
            pr_url=None,
            now_iso=now_iso,
        )
        updated = store.get_paper(paper_id)
        return {"run_id": active["run_id"], "paper": updated}


def claim(
    cfg: dict[str, Any],
    paper_id: str,
    *,
    note: str | None = None,
    now: datetime | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    validate_config(cfg)
    now = ensure_utc(now or utcnow())
    now_iso = format_dt(now)
    with _open_store(cfg, state_dir) as store:
        active = store.active_run()
        if active is None:
            raise WatchdogError("no active run; run poll first")
        if active["mode"] != "implement":
            raise WatchdogError("claim is disabled in shadow mode; record the paper as 'proposed' instead")
        cap = int(cfg.get("caps", {}).get("implementations_per_run", 1))
        claimed = [d for d in store.decisions_for_run(active["run_id"]) if d["status"] == "in_progress"]
        if len(claimed) >= cap:
            raise WatchdogError(f"implementation cap reached for this run ({cap})")
        paper = store.get_paper(paper_id)
        if paper is None:
            raise WatchdogError(f"unknown paper {paper_id!r}")
        if paper["status"] != "proposed":
            raise WatchdogError(f"only 'proposed' papers can be claimed; {paper_id} is '{paper['status']}'")
        in_progress = store.papers_with_status(("in_progress",))
        if in_progress:
            raise WatchdogError(f"paper {in_progress[0]['id']} is already in progress")
        store.set_paper_decision(
            paper_id,
            status="in_progress",
            reason="implement-now",
            note=note,
            run_id=active["run_id"],
            now_iso=now_iso,
        )
        store.record_decision(
            run_id=active["run_id"],
            paper_id=paper_id,
            status="in_progress",
            reason="implement-now",
            note=note,
            branch=None,
            pr_url=None,
            now_iso=now_iso,
        )
        return {"run_id": active["run_id"], "paper": store.get_paper(paper_id)}


def complete(
    cfg: dict[str, Any],
    paper_id: str,
    *,
    status: str,
    reason: str,
    note: str | None = None,
    branch: str | None = None,
    pr_url: str | None = None,
    now: datetime | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    validate_config(cfg)
    if status not in COMPLETE_STATUSES:
        raise WatchdogError(f"status must be one of {COMPLETE_STATUSES}")
    if status == "implemented":
        if reason != "implement-now":
            raise WatchdogError("status 'implemented' requires reason 'implement-now'")
        if not (branch or pr_url):
            raise WatchdogError("status 'implemented' requires --branch or --pr")
    elif status == "blocked":
        if reason not in BLOCKED_REASONS:
            raise WatchdogError(f"blocked reason must be one of {BLOCKED_REASONS}")
    else:
        if reason == "implement-now":
            raise WatchdogError(f"status '{status}' cannot use reason 'implement-now'")
        if reason not in DECISION_REASONS:
            raise WatchdogError(f"reason must be one of {DECISION_REASONS} or {BLOCKED_REASONS}")
    now = ensure_utc(now or utcnow())
    now_iso = format_dt(now)
    with _open_store(cfg, state_dir) as store:
        active = store.active_run()
        if active is None:
            raise WatchdogError("no active run; run poll first")
        paper = store.get_paper(paper_id)
        if paper is None:
            raise WatchdogError(f"unknown paper {paper_id!r}")
        if paper["status"] != "in_progress":
            raise WatchdogError(f"only 'in_progress' papers can be completed; {paper_id} is '{paper['status']}'")
        if paper.get("last_run_id") != active["run_id"]:
            raise WatchdogError(f"paper {paper_id} was not claimed in the active run")
        store.set_paper_decision(
            paper_id,
            status=status,
            reason=reason,
            note=note,
            branch=branch,
            pr_url=pr_url,
            run_id=active["run_id"],
            now_iso=now_iso,
        )
        store.record_decision(
            run_id=active["run_id"],
            paper_id=paper_id,
            status=status,
            reason=reason,
            note=note,
            branch=branch,
            pr_url=pr_url,
            now_iso=now_iso,
        )
        return {"run_id": active["run_id"], "paper": store.get_paper(paper_id)}


def reopen(
    cfg: dict[str, Any],
    paper_id: str,
    *,
    note: str | None = None,
    now: datetime | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    validate_config(cfg)
    now = ensure_utc(now or utcnow())
    now_iso = format_dt(now)
    with _open_store(cfg, state_dir) as store:
        paper = store.get_paper(paper_id)
        if paper is None:
            raise WatchdogError(f"unknown paper {paper_id!r}")
        if paper["status"] not in REOPENABLE:
            raise WatchdogError(f"only {REOPENABLE} papers can be reopened; {paper_id} is '{paper['status']}'")
        store.set_paper_decision(
            paper_id,
            status="queued",
            reason="reopened",
            note=note,
            branch=paper.get("branch"),
            pr_url=paper.get("pr_url"),
            run_id=None,
            now_iso=now_iso,
        )
        store.record_decision(
            run_id=None,
            paper_id=paper_id,
            status="queued",
            reason="reopened",
            note=note,
            branch=None,
            pr_url=None,
            now_iso=now_iso,
        )
        return {"paper": store.get_paper(paper_id)}


def add(
    cfg: dict[str, Any],
    paper_id: str,
    *,
    now: datetime | None = None,
    fetcher: Fetcher | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Manually add an older arXiv paper by id and run the same prefilter."""
    validate_config(cfg)
    canonical = canonical_arxiv_id(paper_id)
    if not canonical:
        raise WatchdogError(f"invalid arXiv id {paper_id!r}")
    now = ensure_utc(now or utcnow())
    now_iso = format_dt(now)
    with _open_store(cfg, state_dir) as store:
        existing = store.get_paper(canonical)
        if existing is not None:
            return {"added": False, "paper": existing, "message": "already known"}
        paper = fetch_arxiv_by_id(cfg, canonical, fetcher=fetcher)
        store.upsert_paper(paper, now_iso)
        row = store.get_paper(paper.id)
        assert row is not None
        passed, reason, score = score_paper(row, cfg)
        store.set_paper_score(paper.id, score)
        status = "queued" if passed else "screened_out"
        store.set_paper_decision(paper.id, status=status, reason=None if passed else reason, note=None, now_iso=now_iso)
        updated = store.get_paper(paper.id)
        return {"added": True, "paper": updated}


def status(
    cfg: dict[str, Any],
    *,
    state_dir: str | Path | None = None,
    recent: int = 5,
) -> dict[str, Any]:
    validate_config(cfg)
    sdir = state_dir_for(cfg, state_dir)
    with _open_store(cfg, sdir) as store:
        active = store.active_run()
        runs = store.recent_runs(recent)
        last_polls = {
            name: store.meta_get(f"last_poll:{name}") for name in SOURCE_ORDER if store.meta_get(f"last_poll:{name}")
        }
        return {
            "state_dir": str(sdir),
            "mode": cfg["mode"],
            "counts": store.counts(),
            "active_run": active,
            "last_polls": last_polls,
            "recent_runs": runs,
            "lock_held": (sdir / "run.lock").exists(),
        }
