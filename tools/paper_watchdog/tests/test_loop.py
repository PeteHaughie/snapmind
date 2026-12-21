from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tools.paper_watchdog import service
from tools.paper_watchdog.loop import LoopError, dispatch_loop, loop_postrun, loop_verify
from tools.paper_watchdog.opencode_api import OpenCodeError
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
]
HF_ENTRIES = [
    {
        "id": "2612.00003",
        "title": "Attention C",
        "summary": "HF attention method.",
        "published": "2026-12-21T08:00:00Z",
        "daily": "2026-12-21T00:00:00Z",
    },
]


def _fetchers(arxiv_entries: list[dict[str, Any]], hf_entries: list[dict[str, Any]]):
    return {
        "arxiv": lambda url: arxiv_xml(arxiv_entries),
        "hf_daily": lambda url: hf_json(hf_entries),
    }


class FakeOpenCodeAPI:
    """In-memory stand-in that also writes the Loop state shard like the real plugin."""

    def __init__(self, project_root: Path, *, write_state: bool = True, pause_reason: str | None = None):
        self.project_root = project_root
        self.write_state = write_state
        self.pause_reason = pause_reason
        self.sessions: dict[str, dict[str, Any]] = {}
        self.commands: list[tuple[str, str, str]] = []
        self.created: list[dict[str, Any]] = []
        self._counter = 0

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        return self.sessions.get(session_id)

    def create_session(self, *, title: str, agent: str, directory: Path, model: dict[str, Any] | None = None) -> str:
        self._counter += 1
        sid = f"ses_fake{self._counter}"
        self.sessions[sid] = {
            "id": sid,
            "title": title,
            "agent": agent,
            "location": {"directory": str(directory)},
            "model": model,
        }
        self.created.append({"session_id": sid, "title": title, "agent": agent, "directory": directory, "model": model})
        return sid

    def _state_path(self, sid: str) -> Path:
        return self.project_root / ".opencode" / "opencode-loop" / f"{sid}.json"

    def run_command(self, session_id: str, name: str, text: str = "", *, directory: Path | None = None) -> None:
        if session_id not in self.sessions:
            raise OpenCodeError(f"SessionNotFoundError: {session_id}")
        self.commands.append((session_id, name, text))
        if not self.write_state:
            return
        state_path = self._state_path(session_id)
        if name == "loop-clear":
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps({"version": 4, "jobs": []}), encoding="utf-8")
            return
        if name != "loop":
            return
        job_name = re.search(r"--name\s+(\S+)", text)
        prompt_file = re.search(r"--prompt-file\s+(\S+)", text)
        assert job_name and prompt_file
        job = {
            "id": "job1",
            "name": job_name.group(1),
            "enabled": True,
            "paused": self.pause_reason is not None,
            "pauseReason": self.pause_reason,
            "promptFile": prompt_file.group(1),
            "progressFile": (re.search(r"--progress-file\s+(\S+)", text) or [None, ""])[1],
            "stopFile": (re.search(r"--stop-file\s+(\S+)", text) or [None, ""])[1],
            "verifyCommand": (re.search(r"--verify\s+'([^']+)'", text) or [None, ""])[1],
            "postrunCommand": (re.search(r"--postrun\s+'([^']+)'", text) or [None, ""])[1],
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"version": 4, "jobs": [job]}), encoding="utf-8")


def test_loop_verify_and_postrun_follow_ledger_state(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)
    state = cfg["state_dir"]
    polled = service.poll(
        cfg,
        now=NOW,
        fetchers=_fetchers(ARXIV_ENTRIES, HF_ENTRIES),
        hardware=fake_hardware(),
    )
    run_id = polled["run_id"]
    assert polled["active"] is True

    check = loop_verify(cfg, run_id, state_dir=state, project_root=tmp_path)
    assert check["ok"] is False
    assert "still active" in check["message"]
    assert "finish" in check["message"]

    post = loop_postrun(cfg, run_id, now=NOW, state_dir=state, project_root=tmp_path)
    assert post["stop"] is False
    done = Path(state) / "loops" / run_id / "DONE"
    assert not done.exists()

    service.finish(cfg, now=NOW + timedelta(minutes=2), note="done")
    check = loop_verify(cfg, run_id, state_dir=state, project_root=tmp_path)
    assert check["ok"] is True
    assert "closed" in check["message"]

    post = loop_postrun(cfg, run_id, now=NOW + timedelta(minutes=3), state_dir=state, project_root=tmp_path)
    assert post["stop"] is True and post["run_status"] == "finished"
    assert done.exists()
    marker = json.loads(done.read_text(encoding="utf-8"))
    assert marker["run_id"] == run_id and marker["run_status"] == "finished"
    # Idempotent and also stops unknown runs.
    assert loop_postrun(cfg, run_id, now=NOW, state_dir=state, project_root=tmp_path)["stop"] is True
    unknown = loop_postrun(cfg, "unknown-run", now=NOW, state_dir=state, project_root=tmp_path)
    assert unknown["stop"] is True and unknown["run_status"] == "unknown"
    assert (Path(state) / "loops" / "unknown-run" / "DONE").exists()


def test_dispatch_with_no_candidates_skips_api_and_auto_finishes(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)
    api = FakeOpenCodeAPI(tmp_path)
    result = dispatch_loop(
        cfg,
        now=NOW,
        fetchers=_fetchers([], []),
        state_dir=cfg["state_dir"],
        hardware=fake_hardware(),
        api=api,
        project_root=tmp_path,
    )
    assert result["dispatched"] is False
    assert result["poll"]["status"] == "finished"
    assert api.commands == [] and api.sessions == {}
    st = service.status(cfg, state_dir=cfg["state_dir"])
    assert st["active_run"] is None and st["lock_held"] is False


def test_dispatch_loop_creates_files_session_and_verified_job(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)
    state = Path(cfg["state_dir"])
    api = FakeOpenCodeAPI(tmp_path)
    result = dispatch_loop(
        cfg,
        now=NOW,
        fetchers=_fetchers(ARXIV_ENTRIES, HF_ENTRIES),
        state_dir=cfg["state_dir"],
        hardware=fake_hardware(),
        api=api,
        project_root=tmp_path,
    )
    assert result["dispatched"] is True
    run_id = result["run_id"]
    assert result["job_id"] == "job1"
    assert result["mode"] == "shadow"
    assert result["agent"] == "paper-watchdog"
    assert result["model"] == {"providerID": "opencode", "id": "deepseek-v4.1-flash", "variant": "default"}
    session_id = result["session_id"]
    assert session_id.startswith("ses")

    # Session pinned to agent/model/directory.
    assert len(api.created) == 1
    created = api.created[0]
    assert created["agent"] == "paper-watchdog"
    assert created["title"] == "SnapMind paper watchdog loop"
    assert created["directory"] == tmp_path.resolve()
    assert created["model"] == {"providerID": "opencode", "id": "deepseek-v4.1-flash", "variant": "default"}

    # Loop state shard persisted; clear ran before the new job command.
    assert [c[1] for c in api.commands] == ["loop-clear", "loop"]
    assert api.commands[0][0] == session_id
    state_path = tmp_path / ".opencode" / "opencode-loop" / f"{session_id}.json"
    assert state_path.exists()
    job = json.loads(state_path.read_text(encoding="utf-8"))["jobs"][0]
    assert job["name"] == "snapmind-watchdog" and job["enabled"] and not job["paused"]

    # Generated files and command text.
    loop_dir = state / "loops" / run_id
    progress = (loop_dir / "PROGRESS.md").read_text(encoding="utf-8")
    prompt = (loop_dir / "PROMPT.md").read_text(encoding="utf-8")
    assert run_id in progress and "do **not** call `poll`" in progress.lower()
    assert "- [ ]" in progress and "Shadow mode" in progress
    assert run_id in prompt and "docs/watchdog/RUNBOOK.md" in prompt
    assert "do not create, edit, or delete the stop file" in prompt.lower()
    text = api.commands[1][2]
    assert "0s --name snapmind-watchdog" in text
    assert "--max-runs 8" in text and "--max-runtime 60m" in text
    assert "--ask-never" in text and "--no-overlap" in text
    assert f"--stop-file {result['stop_file']}" in text
    assert f"loop-verify --run {run_id}" in text
    assert f"loop-postrun --run {run_id}" in text
    assert "--dry-run" not in text

    # Finish closes the run; next verify passes; postrun creates stop file and loop stops.
    service.finish(cfg, now=NOW + timedelta(minutes=1), note="triage complete")
    assert loop_verify(cfg, run_id, state_dir=cfg["state_dir"], project_root=tmp_path)["ok"] is True
    post = loop_postrun(cfg, run_id, now=NOW + timedelta(minutes=2), state_dir=cfg["state_dir"], project_root=tmp_path)
    assert post["stop"] is True
    assert Path(post["stop_file"]).exists()

    # Next dispatch reuses the session and clears the old job first.
    second = dispatch_loop(
        cfg,
        now=NOW + timedelta(hours=1),
        fetchers=_fetchers([], []),
        state_dir=cfg["state_dir"],
        hardware=fake_hardware(),
        api=api,
        project_root=tmp_path,
    )
    assert second["dispatched"] is True
    assert second["session_id"] == session_id
    assert len(api.created) == 1
    assert [c[1] for c in api.commands] == ["loop-clear", "loop", "loop-clear", "loop"]


def test_dispatch_recreates_deleted_session_and_uses_implement_prompt(tmp_path: Path):
    cfg = base_config(tmp_path, mode="implement", candidates_per_run=10)
    api = FakeOpenCodeAPI(tmp_path)
    first = dispatch_loop(
        cfg,
        now=NOW,
        fetchers=_fetchers(ARXIV_ENTRIES[:1], []),
        state_dir=cfg["state_dir"],
        hardware=fake_hardware(),
        api=api,
        project_root=tmp_path,
    )
    assert first["dispatched"] is True
    service.finish(cfg, now=NOW + timedelta(minutes=1))
    progress = (Path(cfg["state_dir"]) / "loops" / first["run_id"] / "PROGRESS.md").read_text(encoding="utf-8")
    assert "In implement mode: claim at most one" in progress
    assert "open a draft PR" in progress
    assert "Shadow mode" not in progress

    # Simulate a deleted session: dispatcher creates a new one and overwrites the record.
    api.sessions.clear()
    second = dispatch_loop(
        cfg,
        now=NOW + timedelta(hours=1),
        fetchers=_fetchers([], []),
        state_dir=cfg["state_dir"],
        hardware=fake_hardware(),
        api=api,
        project_root=tmp_path,
    )
    assert second["dispatched"] is True
    assert second["session_id"] != first["session_id"]
    session_record = json.loads((Path(cfg["state_dir"]) / "loop_session.json").read_text(encoding="utf-8"))
    assert session_record["session_id"] == second["session_id"]


def test_dispatch_errors_when_loop_job_not_registered_or_paused(tmp_path: Path):
    cfg = base_config(tmp_path, candidates_per_run=10)
    api = FakeOpenCodeAPI(tmp_path, write_state=False)
    with pytest.raises(LoopError, match="was not registered"):
        dispatch_loop(
            cfg,
            now=NOW,
            fetchers=_fetchers(ARXIV_ENTRIES[:1], []),
            state_dir=cfg["state_dir"],
            hardware=fake_hardware(),
            api=api,
            project_root=tmp_path,
            verify_timeout=0.05,
        )
    service.finish(cfg, now=NOW + timedelta(minutes=1))

    paused = FakeOpenCodeAPI(tmp_path, pause_reason="dry-run")
    with pytest.raises(LoopError, match="paused"):
        dispatch_loop(
            cfg,
            now=NOW + timedelta(hours=1),
            fetchers=_fetchers([], []),
            state_dir=cfg["state_dir"],
            hardware=fake_hardware(),
            api=paused,
            project_root=tmp_path,
            verify_timeout=0.05,
        )
    service.finish(cfg, now=NOW + timedelta(hours=1, minutes=1))


def test_dispatch_refuses_when_loop_disabled(tmp_path: Path):
    cfg = base_config(tmp_path)
    cfg["loop"]["enabled"] = False
    with pytest.raises(LoopError, match="loop.enabled is false"):
        dispatch_loop(cfg, now=NOW, state_dir=cfg["state_dir"], hardware=fake_hardware(), project_root=tmp_path)


def test_cli_loop_hooks_exit_codes(tmp_path: Path, capsys):
    from tools.paper_watchdog.cli import main

    cfg = base_config(tmp_path, candidates_per_run=10)
    state = cfg["state_dir"]
    polled = service.poll(cfg, now=NOW, fetchers=_fetchers(ARXIV_ENTRIES[:1], []), hardware=fake_hardware())
    run_id = polled["run_id"]
    assert main(["loop-verify", "--run", run_id, "--state-dir", state]) == 1
    assert "still active" in capsys.readouterr().out
    assert main(["loop-postrun", "--run", run_id, "--state-dir", state]) == 0
    post = json.loads(capsys.readouterr().out)
    assert post["stop"] is False
    service.finish(cfg, now=NOW + timedelta(minutes=1))
    assert main(["loop-verify", "--run", run_id, "--state-dir", state]) == 0
    assert "closed" in capsys.readouterr().out
    assert main(["loop-postrun", "--run", run_id, "--state-dir", state]) == 0
    post = json.loads(capsys.readouterr().out)
    assert post["stop"] is True and Path(post["stop_file"]).exists()
