"""Markdown run digest rendering and writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return text if text else "—"


def render_digest(
    run: dict[str, Any],
    decisions: list[dict[str, Any]],
    counts: dict[str, int],
    paper_titles: dict[str, str],
    *,
    note: str | None = None,
) -> str:
    lines: list[str] = [f"# Paper watchdog run `{run['run_id']}`", ""]
    lines.append(f"- **Mode:** `{run.get('mode')}`")
    lines.append(f"- **Status:** `{run.get('status')}`")
    lines.append(f"- **Started:** {run.get('started_at')}")
    lines.append(f"- **Finished:** {run.get('finished_at') or '—'}")
    lines.append(f"- **Window:** {run.get('window_start') or '—'} → {run.get('window_end') or '—'}")
    if note:
        lines.append(f"- **Run note:** {note}")
    elif run.get("notes"):
        lines.append(f"- **Run note:** {run['notes']}")

    hardware = run.get("hardware") or {}
    if hardware:
        lines += ["", "## Hardware", ""]
        for key in (
            "platform",
            "machine",
            "processor",
            "cpu_count",
            "ram_gb",
            "disk_free_gb",
            "mps_available",
            "cuda_available",
            "torch_version",
            "python",
        ):
            if key in hardware:
                lines.append(f"- **{key}:** {_cell(hardware[key])}")
        extra = {
            k: v
            for k, v in hardware.items()
            if k
            not in {
                "platform",
                "machine",
                "processor",
                "cpu_count",
                "ram_gb",
                "disk_free_gb",
                "mps_available",
                "cuda_available",
                "torch_version",
                "python",
            }
        }
        if extra:
            lines.append(f"- **other:** `{json.dumps(extra, sort_keys=True)}`")

    report = run.get("report") or {}
    sources = report.get("sources") or {}
    if sources:
        lines += ["", "## Sources", "", "| Source | Fetched | New | Error | Window start |", "|---|---:|---:|---|---|"]
        for name, info in sources.items():
            lines.append(
                f"| {_cell(name)} | {_cell(info.get('fetched'))} | {_cell(info.get('new'))} | "
                f"{_cell(info.get('error'))} | {_cell(info.get('window_start'))} |"
            )

    lines += ["", "## Decisions", ""]
    if decisions:
        for decision in decisions:
            title = paper_titles.get(decision["paper_id"], "")
            lines.append(f"- **`{decision['paper_id']}`** — {_cell(title)}")
            bits = [f"status `{decision['status']}`"]
            if decision.get("reason"):
                bits.append(f"reason `{decision['reason']}`")
            lines.append(f"  - {', '.join(bits)}")
            if decision.get("note"):
                lines.append(f"  - note: {decision['note']}")
            if decision.get("branch"):
                lines.append(f"  - branch: `{decision['branch']}`")
            if decision.get("pr_url"):
                lines.append(f"  - PR: {decision['pr_url']}")
    else:
        lines.append("_No decisions recorded._")

    lines += ["", "## Ledger", ""]
    if counts:
        for status in sorted(counts):
            lines.append(f"- `{status}`: {counts[status]}")
    else:
        lines.append("_Empty._")
    lines.append("")
    return "\n".join(lines)


def write_digest(
    state_dir: Path,
    run: dict[str, Any],
    decisions: list[dict[str, Any]],
    counts: dict[str, int],
    paper_titles: dict[str, str],
    *,
    note: str | None = None,
) -> Path:
    digest_dir = state_dir / "digests"
    digest_dir.mkdir(parents=True, exist_ok=True)
    text = render_digest(run, decisions, counts, paper_titles, note=note)
    path = digest_dir / f"{run['run_id']}.md"
    path.write_text(text, encoding="utf-8")
    (state_dir / "latest-digest.md").write_text(text, encoding="utf-8")
    return path
