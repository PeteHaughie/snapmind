"""Thin client for the local OpenCode HTTP API via the ``opencode api`` CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


class OpenCodeError(RuntimeError):
    """Raised when an ``opencode api`` call fails or returns unexpected data."""


def default_opencode_binary() -> str:
    found = shutil.which("opencode")
    if found:
        return found
    candidate = Path.home() / ".opencode" / "bin" / "opencode"
    if candidate.exists():
        return str(candidate)
    return "opencode"


class OpenCodeAPI:
    """Minimal wrapper around the local OpenCode server used by the loop dispatcher."""

    def __init__(self, binary: str | None = None, *, timeout: float = 30.0):
        self.binary = binary or default_opencode_binary()
        self.timeout = timeout

    def _call(
        self,
        method: str,
        path: str,
        *,
        directory: Path | None = None,
        data: dict[str, Any] | None = None,
    ) -> str:
        args = [self.binary, "api", method, path]
        if directory is not None:
            args += ["-H", f"x-opencode-directory: {directory}"]
        if data is not None:
            args += ["--data", json.dumps(data)]
        env = os.environ.copy()
        # The automation service may start with a minimal PATH; make the usual
        # OpenCode/uv locations reachable for child processes.
        extra_paths = [str(Path.home() / ".opencode" / "bin"), "/opt/homebrew/bin", "/usr/local/bin"]
        env["PATH"] = os.pathsep.join([*extra_paths, env.get("PATH", "")])
        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise OpenCodeError(f"opencode api {method} {path} failed to run: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stdout.strip() or proc.stderr.strip() or "no output")[:800]
            raise OpenCodeError(f"opencode api {method} {path} exited {proc.returncode}: {detail}")
        return proc.stdout

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        try:
            output = self._call("get", f"/api/session/{session_id}")
        except OpenCodeError:
            return None
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            return None
        data = payload.get("data") if isinstance(payload, dict) else None
        return data if isinstance(data, dict) else None

    def create_session(
        self,
        *,
        title: str,
        agent: str,
        directory: Path,
        model: dict[str, Any] | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "title": title,
            "agent": agent,
            "location": {"directory": str(directory)},
        }
        if model is not None:
            body["model"] = model
        output = self._call("post", "/api/session", directory=directory, data=body)
        try:
            payload = json.loads(output)
        except json.JSONDecodeError as exc:
            raise OpenCodeError(f"session creation returned invalid JSON: {output[:300]!r}") from exc
        data = payload.get("data") if isinstance(payload, dict) else None
        session_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(session_id, str) or not session_id.startswith("ses"):
            raise OpenCodeError(f"session creation returned no session id: {output[:300]!r}")
        return session_id

    def run_command(self, session_id: str, name: str, text: str = "", *, directory: Path | None = None) -> None:
        self._call(
            "post",
            f"/api/session/{session_id}/command",
            directory=directory,
            data={"name": name, "text": text},
        )

    def delete_session(self, session_id: str) -> None:
        self._call("delete", f"/api/session/{session_id}")
