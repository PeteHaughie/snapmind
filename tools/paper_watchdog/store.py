"""SQLite ledger for papers, runs, decisions, and watermarks."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .models import Paper
from .sources import merge_papers

STATUSES = (
    "ingested",
    "screened_out",
    "queued",
    "proposed",
    "in_progress",
    "implemented",
    "blocked",
    "deferred",
    "rejected",
    "accepted",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL DEFAULT '',
    authors TEXT NOT NULL DEFAULT '[]',
    published TEXT,
    updated TEXT,
    sources TEXT NOT NULL DEFAULT '[]',
    urls TEXT NOT NULL DEFAULT '{}',
    hf_upvotes INTEGER NOT NULL DEFAULT 0,
    score REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    reason TEXT,
    note TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    last_run_id TEXT,
    branch TEXT,
    pr_url TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    mode TEXT NOT NULL,
    window_start TEXT,
    window_end TEXT,
    hardware TEXT NOT NULL DEFAULT '{}',
    report TEXT NOT NULL DEFAULT '{}',
    notes TEXT
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    paper_id TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    note TEXT,
    branch TEXT,
    pr_url TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_papers_status ON papers(status);
CREATE INDEX IF NOT EXISTS idx_decisions_run ON decisions(run_id);

CREATE TABLE IF NOT EXISTS pr_reviews (
    pr_number INTEGER PRIMARY KEY,
    pr_url TEXT,
    branch TEXT,
    head_oid TEXT,
    status TEXT NOT NULL DEFAULT 'watching',
    copilot_request_oid TEXT,
    copilot_requested_at TEXT,
    copilot_request_ok INTEGER,
    last_checked_at TEXT,
    last_pass_id TEXT,
    last_pass_finished_at TEXT,
    fix_rounds INTEGER NOT NULL DEFAULT 0,
    needs_human INTEGER NOT NULL DEFAULT 0,
    note TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_passes (
    pass_id TEXT PRIMARY KEY,
    pr_number INTEGER NOT NULL,
    pr_url TEXT,
    branch TEXT,
    head_oid TEXT,
    status TEXT NOT NULL,
    outcome TEXT,
    note TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_review_passes_pr ON review_passes(pr_number, status);
"""


def paper_from_row(row: sqlite3.Row) -> dict[str, Any]:
    data: dict[str, Any] = dict(row)
    defaults: dict[str, Any] = {"authors": [], "sources": [], "urls": {}}
    for key, default in defaults.items():
        raw = data.get(key)
        try:
            data[key] = json.loads(raw) if raw else default
        except (TypeError, json.JSONDecodeError):
            data[key] = default
    return data


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        columns = {row[1] for row in self.conn.execute("PRAGMA table_info(papers)").fetchall()}
        if "score" not in columns:  # pragma: no cover - migration for pre-score ledgers
            self.conn.execute("ALTER TABLE papers ADD COLUMN score REAL NOT NULL DEFAULT 0")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ─── papers ───

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return paper_from_row(row) if row else None

    def upsert_paper(self, paper: Paper, now_iso: str) -> str:
        """Insert a new paper or refresh metadata of a known one. Returns 'new' or 'seen'."""
        existing = self.get_paper(paper.id)
        if existing is None:
            self.conn.execute(
                """
                INSERT INTO papers (id, title, abstract, authors, published, updated, sources, urls,
                                    hf_upvotes, status, first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ingested', ?, ?)
                """,
                (
                    paper.id,
                    paper.title or paper.id,
                    paper.abstract,
                    json.dumps(paper.authors),
                    paper.published,
                    paper.updated,
                    json.dumps(paper.sources),
                    json.dumps(paper.urls),
                    paper.hf_upvotes,
                    now_iso,
                    now_iso,
                ),
            )
            self.conn.commit()
            return "new"
        current = _paper_from_dict(existing)
        merged = merge_papers(current, paper)
        self.conn.execute(
            """
            UPDATE papers SET title = ?, abstract = ?, authors = ?, published = ?, updated = ?,
                              sources = ?, urls = ?, hf_upvotes = ?, last_seen = ?
            WHERE id = ?
            """,
            (
                merged.title,
                merged.abstract,
                json.dumps(merged.authors),
                merged.published,
                merged.updated,
                json.dumps(merged.sources),
                json.dumps(merged.urls),
                merged.hf_upvotes,
                now_iso,
                paper.id,
            ),
        )
        self.conn.commit()
        return "seen"

    def papers_with_status(self, statuses: tuple[str, ...]) -> list[dict[str, Any]]:
        placeholders = ",".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"SELECT * FROM papers WHERE status IN ({placeholders}) ORDER BY COALESCE(published, '') DESC, id",
            statuses,
        ).fetchall()
        return [paper_from_row(row) for row in rows]

    def next_candidates(self, limit: int) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        rows = self.conn.execute(
            """
            SELECT * FROM papers
            WHERE status IN ('proposed', 'queued')
            ORDER BY CASE status WHEN 'proposed' THEN 0 ELSE 1 END,
                     score DESC,
                     COALESCE(published, '') DESC,
                     first_seen DESC,
                     id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [paper_from_row(row) for row in rows]

    def set_paper_decision(
        self,
        paper_id: str,
        *,
        status: str,
        reason: str | None,
        note: str | None,
        branch: str | None = None,
        pr_url: str | None = None,
        run_id: str | None = None,
        now_iso: str,
    ) -> None:
        self.conn.execute(
            """
            UPDATE papers SET status = ?, reason = ?, note = ?, last_run_id = COALESCE(?, last_run_id),
                              branch = COALESCE(?, branch), pr_url = COALESCE(?, pr_url)
            WHERE id = ?
            """,
            (status, reason, note, run_id, branch, pr_url, paper_id),
        )
        self.conn.commit()

    def set_paper_score(self, paper_id: str, score: float) -> None:
        self.conn.execute("UPDATE papers SET score = ? WHERE id = ?", (float(score), paper_id))
        self.conn.commit()

    def record_decision(
        self,
        *,
        run_id: str | None,
        paper_id: str,
        status: str,
        reason: str | None,
        note: str | None,
        branch: str | None,
        pr_url: str | None,
        now_iso: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO decisions (run_id, paper_id, status, reason, note, branch, pr_url, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, paper_id, status, reason, note, branch, pr_url, now_iso),
        )
        self.conn.commit()

    # ─── runs ───

    def run_exists(self, run_id: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return row is not None

    def create_run(
        self,
        *,
        run_id: str,
        started_at: str,
        mode: str,
        window_start: str | None,
        window_end: str | None,
        hardware: dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO runs (run_id, started_at, status, mode, window_start, window_end, hardware)
            VALUES (?, ?, 'active', ?, ?, ?, ?)
            """,
            (run_id, started_at, mode, window_start, window_end, json.dumps(hardware)),
        )
        self.conn.commit()

    def active_run(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM runs WHERE status = 'active' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return _run_from_row(row)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _run_from_row(row) if row else None

    def update_run_report(self, run_id: str, report: dict[str, Any]) -> None:
        self.conn.execute("UPDATE runs SET report = ? WHERE run_id = ?", (json.dumps(report), run_id))
        self.conn.commit()

    def finish_run(self, run_id: str, *, finished_at: str, status: str, notes: str | None = None) -> None:
        self.conn.execute(
            """
            UPDATE runs SET finished_at = ?, status = ?, notes = COALESCE(?, notes)
            WHERE run_id = ?
            """,
            (finished_at, status, notes, run_id),
        )
        self.conn.commit()

    def abandon_run(self, run_id: str, *, finished_at: str, notes: str) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at = ?, status = 'abandoned', notes = ? WHERE run_id = ?",
            (finished_at, notes, run_id),
        )
        self.conn.commit()

    def reset_in_progress(self, *, note: str) -> list[str]:
        rows = self.conn.execute("SELECT id FROM papers WHERE status = 'in_progress'").fetchall()
        ids = [row["id"] for row in rows]
        if ids:
            self.conn.execute(
                "UPDATE papers SET status = 'blocked', reason = 'budget-exceeded', note = ? WHERE status = 'in_progress'",
                (note,),
            )
            self.conn.commit()
        return ids

    def recent_runs(self, limit: int = 5) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        return [_run_from_row(row) for row in rows]

    def decisions_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM decisions WHERE run_id = ? ORDER BY id ASC", (run_id,)).fetchall()
        return [dict(row) for row in rows]

    def all_papers(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
        return [paper_from_row(row) for row in rows]

    def counts(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT status, COUNT(*) AS n FROM papers GROUP BY status").fetchall()
        return {row["status"]: row["n"] for row in rows}

    # ─── PR review tracking ───

    _PR_REVIEW_FIELDS = {
        "pr_url",
        "branch",
        "head_oid",
        "status",
        "copilot_request_oid",
        "copilot_requested_at",
        "copilot_request_ok",
        "last_checked_at",
        "last_pass_id",
        "last_pass_finished_at",
        "fix_rounds",
        "needs_human",
        "note",
        "updated_at",
    }

    def get_pr_review(self, pr_number: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM pr_reviews WHERE pr_number = ?", (pr_number,)).fetchone()
        return dict(row) if row else None

    def update_pr_review(self, pr_number: int, now_iso: str, **fields: Any) -> dict[str, Any]:
        unknown = set(fields) - self._PR_REVIEW_FIELDS
        if unknown:
            raise ValueError(f"unknown pr_reviews fields: {sorted(unknown)}")
        existing = self.get_pr_review(pr_number)
        if existing is None:
            self.conn.execute(
                "INSERT INTO pr_reviews (pr_number, status, updated_at) VALUES (?, 'watching', ?)",
                (pr_number, now_iso),
            )
        values = dict(fields)
        values["updated_at"] = now_iso
        assignments = ", ".join(f"{key} = ?" for key in values)
        self.conn.execute(
            f"UPDATE pr_reviews SET {assignments} WHERE pr_number = ?",
            (*values.values(), pr_number),
        )
        self.conn.commit()
        updated = self.get_pr_review(pr_number)
        assert updated is not None
        return updated

    def create_review_pass(
        self,
        *,
        pass_id: str,
        pr_number: int,
        pr_url: str | None,
        branch: str | None,
        head_oid: str | None,
        started_at: str,
    ) -> dict[str, Any]:
        self.conn.execute(
            """
            INSERT INTO review_passes (pass_id, pr_number, pr_url, branch, head_oid, status, started_at)
            VALUES (?, ?, ?, ?, ?, 'active', ?)
            """,
            (pass_id, pr_number, pr_url, branch, head_oid, started_at),
        )
        self.conn.commit()
        row = self.conn.execute("SELECT * FROM review_passes WHERE pass_id = ?", (pass_id,)).fetchone()
        assert row is not None
        return dict(row)

    def get_review_pass(self, pass_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM review_passes WHERE pass_id = ?", (pass_id,)).fetchone()
        return dict(row) if row else None

    def active_review_pass(self, pr_number: int | None = None) -> dict[str, Any] | None:
        if pr_number is None:
            row = self.conn.execute(
                "SELECT * FROM review_passes WHERE status = 'active' ORDER BY started_at ASC LIMIT 1"
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT * FROM review_passes WHERE pr_number = ? AND status = 'active' "
                "ORDER BY started_at DESC LIMIT 1",
                (pr_number,),
            ).fetchone()
        return dict(row) if row else None

    def finish_review_pass(
        self,
        pass_id: str,
        *,
        finished_at: str,
        status: str = "finished",
        outcome: str | None,
        note: str | None,
    ) -> dict[str, Any] | None:
        self.conn.execute(
            "UPDATE review_passes SET status = ?, outcome = ?, note = ?, finished_at = ? WHERE pass_id = ?",
            (status, outcome, note, finished_at, pass_id),
        )
        self.conn.commit()
        return self.get_review_pass(pass_id)

    # ─── meta ───

    def meta_get(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def meta_set(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self.conn.commit()


def _paper_from_dict(data: dict[str, Any]) -> Paper:
    return Paper(
        id=data["id"],
        title=data.get("title") or "",
        abstract=data.get("abstract") or "",
        authors=list(data.get("authors") or []),
        published=data.get("published"),
        updated=data.get("updated"),
        sources=list(data.get("sources") or []),
        urls=dict(data.get("urls") or {}),
        hf_upvotes=int(data.get("hf_upvotes") or 0),
    )


def _run_from_row(row: sqlite3.Row) -> dict[str, Any]:
    data: dict[str, Any] = dict(row)
    defaults: dict[str, Any] = {"hardware": {}, "report": {}}
    for key, default in defaults.items():
        try:
            data[key] = json.loads(data.get(key) or "{}")
        except (TypeError, json.JSONDecodeError):
            data[key] = default
    return data
