from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tools.paper_watchdog.opencode_api import OpenCodeAPI, OpenCodeError


class FakeProc:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _capture(monkeypatch, proc: FakeProc) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return proc

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_create_session_payload_and_parsing(monkeypatch):
    calls = _capture(monkeypatch, FakeProc(0, json.dumps({"data": {"id": "ses_abc123"}})))
    api = OpenCodeAPI(binary="opencode-test")
    sid = api.create_session(
        title="T",
        agent="paper-watchdog",
        directory=Path("/tmp/project"),
        model={"providerID": "opencode", "id": "m", "variant": "default"},
    )
    assert sid == "ses_abc123"
    args = calls[0]
    assert args[:4] == ["opencode-test", "api", "post", "/api/session"]
    assert "-H" in args and "x-opencode-directory: /tmp/project" in args
    payload = json.loads(args[args.index("--data") + 1])
    assert payload == {
        "title": "T",
        "agent": "paper-watchdog",
        "location": {"directory": "/tmp/project"},
        "model": {"providerID": "opencode", "id": "m", "variant": "default"},
    }


def test_run_command_and_errors(monkeypatch):
    calls = _capture(monkeypatch, FakeProc(0, ""))
    api = OpenCodeAPI(binary="opencode-test")
    api.run_command("ses_abc", "loop-clear", "", directory=Path("/tmp/project"))
    args = calls[0]
    assert args[:4] == ["opencode-test", "api", "post", "/api/session/ses_abc/command"]
    assert json.loads(args[args.index("--data") + 1]) == {"name": "loop-clear", "text": ""}

    _capture(monkeypatch, FakeProc(1, '{"message": "Session not found"}', "HTTP 404"))
    with pytest.raises(OpenCodeError, match="Session not found"):
        api.run_command("ses_missing", "loop-status", "")


def test_get_session_returns_none_on_error_or_bad_json(monkeypatch):
    api = OpenCodeAPI(binary="opencode-test")
    _capture(monkeypatch, FakeProc(1, "nope"))
    assert api.get_session("ses_x") is None
    _capture(monkeypatch, FakeProc(0, "not json"))
    assert api.get_session("ses_x") is None
    _capture(monkeypatch, FakeProc(0, json.dumps({"data": {"id": "ses_x"}})))
    assert api.get_session("ses_x") == {"id": "ses_x"}


def test_create_session_rejects_missing_id(monkeypatch):
    _capture(monkeypatch, FakeProc(0, json.dumps({"data": {}})))
    api = OpenCodeAPI(binary="opencode-test")
    with pytest.raises(OpenCodeError, match="no session id"):
        api.create_session(title="T", agent="a", directory=Path("/tmp"))
