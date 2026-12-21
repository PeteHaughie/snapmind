from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tools.paper_watchdog import service
from tools.paper_watchdog.service import WatchdogError, prefilter_paper, score_paper
from tools.paper_watchdog.sources import SourceError
from tools.paper_watchdog.tests.helpers import arxiv_xml, base_config, fake_hardware, hf_json

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)

ARXIV_ENTRIES = [
    {
        "id": "2612.00001",
        "title": "Attention A",
        "summary": "A new attention method.",
        "published": "2026-12-21T10:00:00Z",
    },
    {
        "id": "2612.00002",
        "title": "Attention B",
        "summary": "Another attention method.",
        "published": "2026-12-21T09:00:00Z",
    },
    {
        "id": "2612.00003",
        "title": "Attention C",
        "summary": "Yet another attention method.",
        "published": "2026-12-21T08:00:00Z",
    },
]
HF_ENTRIES = [
    {
        "id": "2612.00002",
        "title": "Attention B",
        "summary": "Another attention method.",
        "published": "2026-12-21T00:00:00.000Z",
    },
    {
        "id": "2612.00004",
        "title": "Attention D",
        "summary": "HF-only attention method.",
        "published": "2026-12-21T07:00:00Z",
    },
]


def _fetchers(arxiv_entries: list[dict[str, Any]], hf_entries: list[dict[str, Any]]):
    return {
        "arxiv": lambda url: arxiv_xml(arxiv_entries),
        "hf_daily": lambda url: hf_json(hf_entries),
    }


def _poll(cfg: dict[str, Any], now: datetime = NOW, *, arxiv=None, hf=None, **kwargs):
    entries_a = ARXIV_ENTRIES if arxiv is None else arxiv
    entries_h = HF_ENTRIES if hf is None else hf
    return service.poll(
        cfg,
        now=now,
        fetchers=_fetchers(entries_a, entries_h),
        hardware=fake_hardware(),
        **kwargs,
    )


def test_poll_ingests_dedupes_caps_and_status(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=2)
    result = _poll(cfg)
    assert result["active"] is True
    assert result["mode"] == "shadow"
    assert result["counts"] == {"new": 4, "queued_new": 4, "screened_out_new": 0}
    assert result["sources"]["arxiv"] == {
        "fetched": 3,
        "new": 3,
        "error": None,
        "window_start": "2026-12-18T12:00:00Z",
    }
    assert result["sources"]["hf_daily"]["fetched"] == 2
    assert result["sources"]["hf_daily"]["new"] == 1
    assert [c["id"] for c in result["candidates"]] == ["2612.00001", "2612.00002"]
    assert result["proposed_carried"] == 0
    assert {c["status"] for c in result["candidates"]} == {"queued"}
    assert len(result["hardware"]) == 7  # injected fake hardware is preserved

    st = service.status(cfg, state_dir=cfg["state_dir"])
    assert st["counts"] == {"queued": 4}
    assert st["active_run"]["run_id"] == result["run_id"]
    assert st["lock_held"] is True
    assert st["last_polls"] == {"arxiv": "2026-12-21T12:00:00Z", "hf_daily": "2026-12-21T12:00:00Z"}

    finished = service.finish(cfg, now=NOW + timedelta(minutes=1), note="triage done")
    assert finished["status"] == "finished"
    digest = Path(finished["digest_path"]).read_text(encoding="utf-8")
    assert "Mode:** `shadow`" in digest
    assert "triage done" in digest
    st = service.status(cfg, state_dir=cfg["state_dir"])
    assert st["active_run"] is None
    assert st["lock_held"] is False


def test_second_poll_blocked_until_finish_and_queue_survives(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=2)
    first = _poll(cfg)
    with pytest.raises(WatchdogError, match="still active"):
        _poll(cfg)
    for candidate in first["candidates"]:
        service.decide(cfg, candidate["id"], status="rejected", reason="low-value", now=NOW)
    service.finish(cfg, now=NOW + timedelta(minutes=1))

    second = _poll(cfg, now=NOW + timedelta(minutes=5))
    assert second["active"] is True
    assert second["counts"] == {"new": 0, "queued_new": 0, "screened_out_new": 0}
    assert [c["id"] for c in second["candidates"]] == ["2612.00003", "2612.00004"]
    for candidate in second["candidates"]:
        service.decide(cfg, candidate["id"], status="rejected", reason="low-value", now=NOW)
    service.finish(cfg, now=NOW + timedelta(minutes=6))

    third = _poll(cfg, now=NOW + timedelta(minutes=10))
    assert third["active"] is False
    assert third["status"] == "finished"
    assert third["candidates"] == []
    assert Path(third["digest_path"]).exists()
    assert service.status(cfg, state_dir=cfg["state_dir"])["counts"] == {"rejected": 4}


def test_shadow_flow_records_proposed_and_gates_claim(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)
    result = _poll(cfg)
    ids = [c["id"] for c in result["candidates"]]
    assert len(ids) == 4

    out = service.decide(
        cfg, ids[0], status="proposed", reason="implement-now", note="would implement after shadow", now=NOW
    )
    assert out["paper"]["status"] == "proposed"
    service.decide(cfg, ids[1], status="rejected", reason="out-of-scope", note="pretraining recipe", now=NOW)
    service.decide(cfg, ids[2], status="deferred", reason="needs-training", note="needs learned weights", now=NOW)

    with pytest.raises(WatchdogError, match="shadow mode"):
        service.claim(cfg, ids[0], now=NOW)

    with pytest.raises(WatchdogError, match="requires reason 'implement-now'"):
        service.decide(cfg, ids[3], status="proposed", reason="out-of-scope", now=NOW)
    with pytest.raises(WatchdogError, match="cannot use reason 'implement-now'"):
        service.decide(cfg, ids[3], status="rejected", reason="implement-now", now=NOW)
    service.decide(cfg, ids[3], status="rejected", reason="low-value", note="incremental", now=NOW)
    with pytest.raises(WatchdogError, match="only queued/proposed/ingested"):
        service.decide(cfg, ids[1], status="deferred", reason="needs-detail", now=NOW)
    with pytest.raises(WatchdogError, match="unknown paper"):
        service.decide(cfg, "9999.99999", status="rejected", reason="other", now=NOW)

    finished = service.finish(cfg, now=NOW + timedelta(minutes=2), note="shadow triage")
    digest = Path(finished["digest_path"]).read_text(encoding="utf-8")
    assert ids[0] in digest and "status `proposed`" in digest
    assert "out-of-scope" in digest and "needs-training" in digest
    assert "would implement after shadow" in digest
    assert finished["counts"] == {"proposed": 1, "rejected": 2, "deferred": 1}


def test_implement_flow_claim_and_complete_with_evidence(tmp_path: Path):
    cfg = base_config(tmp_path, mode="implement", candidates_per_run=10)
    result = _poll(cfg)
    ids = [c["id"] for c in result["candidates"]]

    with pytest.raises(WatchdogError, match="only 'proposed' papers can be claimed"):
        service.claim(cfg, ids[0], now=NOW)
    service.decide(cfg, ids[0], status="proposed", reason="implement-now", now=NOW)
    service.decide(cfg, ids[1], status="proposed", reason="implement-now", now=NOW)
    claimed = service.claim(cfg, ids[0], now=NOW)
    assert claimed["paper"]["status"] == "in_progress"
    with pytest.raises(WatchdogError, match="implementation cap reached"):
        service.claim(cfg, ids[1], now=NOW)
    with pytest.raises(WatchdogError, match="requires --branch or --pr"):
        service.complete(cfg, ids[0], status="implemented", reason="implement-now", now=NOW)
    completed = service.complete(
        cfg,
        ids[0],
        status="implemented",
        reason="implement-now",
        note="tests pass",
        branch="watchdog/attention-a",
        pr_url="https://github.com/example/snapmind/pull/1",
        now=NOW,
    )
    assert completed["paper"]["status"] == "implemented"
    assert completed["paper"]["branch"] == "watchdog/attention-a"
    finished = service.finish(cfg, now=NOW + timedelta(minutes=5))
    digest = Path(finished["digest_path"]).read_text(encoding="utf-8")
    assert "`watchdog/attention-a`" in digest
    assert "https://github.com/example/snapmind/pull/1" in digest
    assert finished["counts"] == {"implemented": 1, "proposed": 1, "queued": 2}


def test_blocked_then_reopen_returns_paper_to_queue(tmp_path: Path):
    cfg = base_config(tmp_path, mode="implement", candidates_per_run=10)
    result = _poll(cfg)
    pid = result["candidates"][0]["id"]
    service.decide(cfg, pid, status="proposed", reason="implement-now", now=NOW)
    service.claim(cfg, pid, now=NOW)
    with pytest.raises(WatchdogError, match="blocked reason"):
        service.complete(cfg, pid, status="blocked", reason="out-of-scope", now=NOW)
    service.complete(cfg, pid, status="blocked", reason="test-failed", note="numeric mismatch", now=NOW)
    finished = service.finish(cfg, now=NOW + timedelta(minutes=1))
    assert finished["counts"]["blocked"] == 1

    with pytest.raises(WatchdogError, match="only .* can be reopened"):
        service.reopen(cfg, result["candidates"][1]["id"], now=NOW)
    reopened = service.reopen(cfg, pid, note="paper clarified", now=NOW + timedelta(hours=1))
    assert reopened["paper"]["status"] == "queued"
    assert reopened["paper"]["reason"] == "reopened"

    nxt = _poll(cfg, now=NOW + timedelta(hours=2), arxiv=[], hf=[])
    assert nxt["active"] is True
    ids = [c["id"] for c in nxt["candidates"]]
    assert pid in ids
    service.finish(cfg, now=NOW + timedelta(hours=2, minutes=1))


def test_partial_source_failure_does_not_advance_that_watermark(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)

    def failing_arxiv(url: str) -> str:
        raise SourceError("boom")

    first = service.poll(
        cfg,
        now=NOW,
        fetchers={"arxiv": failing_arxiv, "hf_daily": lambda url: hf_json([HF_ENTRIES[1]])},
        hardware=fake_hardware(),
    )
    assert first["active"] is True
    assert "boom" in first["sources"]["arxiv"]["error"]
    assert first["sources"]["hf_daily"]["new"] == 1
    st = service.status(cfg, state_dir=cfg["state_dir"])
    assert st["last_polls"] == {"hf_daily": "2026-12-21T12:00:00Z"}
    service.finish(cfg, now=NOW + timedelta(minutes=1), note="partial failure run")

    second = _poll(cfg, now=NOW + timedelta(hours=1), arxiv=[ARXIV_ENTRIES[0]], hf=[])
    assert second["active"] is True
    assert second["sources"]["arxiv"]["new"] == 1
    assert second["sources"]["arxiv"]["error"] is None
    assert "2612.00001" in [c["id"] for c in second["candidates"]]
    st = service.status(cfg, state_dir=cfg["state_dir"])
    # Both sources succeeded on the second poll, so both watermarks advance.
    assert st["last_polls"] == {"arxiv": "2026-12-21T13:00:00Z", "hf_daily": "2026-12-21T13:00:00Z"}
    service.finish(cfg, now=NOW + timedelta(hours=1, minutes=1))


def test_all_sources_failing_auto_finishes_failed(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)

    def fail(url: str) -> str:
        raise SourceError("offline")

    result = service.poll(cfg, now=NOW, fetchers={"arxiv": fail, "hf_daily": fail}, hardware=fake_hardware())
    assert result["active"] is False
    assert result["status"] == "failed"
    assert result["candidates"] == []
    assert Path(result["digest_path"]).exists()
    st = service.status(cfg, state_dir=cfg["state_dir"])
    assert st["active_run"] is None and st["lock_held"] is False
    assert st["recent_runs"][0]["status"] == "failed"


def test_empty_poll_auto_finishes(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)
    result = _poll(cfg, arxiv=[], hf=[])
    assert result["active"] is False
    assert result["status"] == "finished"
    assert Path(result["digest_path"]).read_text(encoding="utf-8").count("No decisions recorded") == 1


def test_stale_lock_taken_over_and_force_abandons_fresh_run(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10, lock_ttl_minutes=10)
    first = _poll(cfg)
    with pytest.raises(WatchdogError):
        _poll(cfg, now=NOW + timedelta(minutes=5))

    forced = _poll(cfg, now=NOW + timedelta(minutes=6), force=True)
    assert forced["run_id"] != first["run_id"]
    runs = service.status(cfg, state_dir=cfg["state_dir"])["recent_runs"]
    statuses = {r["run_id"]: r["status"] for r in runs}
    assert statuses[first["run_id"]] == "abandoned"
    assert statuses[forced["run_id"]] == "active"

    taken = _poll(cfg, now=NOW + timedelta(minutes=30))
    assert taken["run_id"] not in (first["run_id"], forced["run_id"])
    runs = service.status(cfg, state_dir=cfg["state_dir"])["recent_runs"]
    statuses = {r["run_id"]: r["status"] for r in runs}
    assert statuses[forced["run_id"]] == "abandoned"
    assert statuses[taken["run_id"]] == "active"
    service.finish(cfg, now=NOW + timedelta(minutes=31))


def test_finish_without_active_run_raises(tmp_path: Path):
    cfg = base_config(tmp_path)
    with pytest.raises(WatchdogError, match="no active run"):
        service.finish(cfg, now=NOW)
    with pytest.raises(WatchdogError, match="no active run"):
        service.decide(cfg, "2612.00001", status="rejected", reason="other", now=NOW)


def test_finish_while_in_progress_records_blocked(tmp_path: Path):
    cfg = base_config(tmp_path, mode="implement", candidates_per_run=10)
    result = _poll(cfg)
    pid = result["candidates"][0]["id"]
    service.decide(cfg, pid, status="proposed", reason="implement-now", now=NOW)
    service.claim(cfg, pid, now=NOW)
    finished = service.finish(cfg, now=NOW + timedelta(minutes=1), note="agent stopped")
    blocked = [d for d in finished["decisions"] if d["paper_id"] == pid and d["status"] == "blocked"]
    assert len(blocked) == 1
    assert blocked[0]["reason"] == "budget-exceeded"
    assert finished["counts"]["blocked"] == 1
    assert "in_progress" not in finished["counts"]


def test_manual_add_runs_prefilter_and_dedupes(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)

    def survey_fetcher(url: str) -> str:
        return arxiv_xml(
            [
                {
                    "id": "2612.00100",
                    "title": "A Survey of attention",
                    "summary": "attention survey",
                    "published": "2026-12-01T00:00:00Z",
                }
            ]
        )

    def off_scope_fetcher(url: str) -> str:
        return arxiv_xml(
            [
                {
                    "id": "2612.00101",
                    "title": "Boring",
                    "summary": "no matching term",
                    "published": "2026-12-01T00:00:00Z",
                }
            ]
        )

    def good_fetcher(url: str) -> str:
        return arxiv_xml(
            [
                {
                    "id": "2612.00102",
                    "title": "Fresh attention",
                    "summary": "A new attention mechanism.",
                    "published": "2026-12-01T00:00:00Z",
                }
            ]
        )

    r1 = service.add(cfg, "2612.00100", now=NOW, fetcher=survey_fetcher)
    assert r1["added"] is True and r1["paper"]["status"] == "screened_out"
    assert r1["paper"]["reason"] == "excluded keyword: survey"
    r2 = service.add(cfg, "2612.00101", now=NOW, fetcher=off_scope_fetcher)
    assert r2["paper"]["status"] == "screened_out"
    assert r2["paper"]["reason"].startswith("relevance score")
    r3 = service.add(cfg, "2612.00102", now=NOW, fetcher=good_fetcher)
    assert r3["added"] is True and r3["paper"]["status"] == "queued"
    again = service.add(cfg, "2612.00102", now=NOW, fetcher=good_fetcher)
    assert again["added"] is False and again["message"] == "already known"

    polled = _poll(cfg, arxiv=[], hf=[])
    assert polled["active"] is True
    assert [c["id"] for c in polled["candidates"]] == ["2612.00102"]
    service.finish(cfg, now=NOW + timedelta(minutes=1))


def test_prefilter_unit():
    cfg = base_config(
        Path("."),
        prefilter={
            "weighted_keywords": {"attention": 2, "kv cache": 4, "rope": 3, "transformer": 1},
            "exclude_keywords": ["survey"],
            "min_score": 4,
            "title_bonus_multiplier": 1.0,
        },
    )
    passed, reason = prefilter_paper({"title": "A survey of attention", "abstract": "kv cache"}, cfg)
    assert passed is False and reason == "excluded keyword: survey"
    passed, reason = prefilter_paper({"title": "Some method", "abstract": "nothing relevant"}, cfg)
    assert passed is False and reason.startswith("relevance score")
    passed, reason, score = score_paper({"title": "Attention", "abstract": "A new KV cache policy"}, cfg)
    assert passed is True and reason is None
    # title bonus: attention 2 base + 2 title, kv cache 4 base = 8
    assert score == 8.0
    # word boundaries: "rope" must not match "Europe" or "properties"
    passed, _ = prefilter_paper({"title": "Europe", "abstract": "properties of graphs"}, cfg)
    assert passed is False
    cfg["prefilter"]["weighted_keywords"] = {}
    cfg["prefilter"]["min_score"] = 0
    passed, _ = prefilter_paper({"title": "Anything", "abstract": ""}, cfg)
    assert passed is True
