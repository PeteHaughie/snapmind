"""Helpers for building fake paper source payloads and configs in tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from tools.paper_watchdog.config import DEFAULT_CONFIG


def arxiv_xml(entries: list[dict[str, Any]]) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<feed xmlns="http://www.w3.org/2005/Atom">',
        "<title>fake feed</title>",
    ]
    for entry in entries:
        pid = entry.get("id", "2612.00001")
        versioned = pid if "v" in pid.split(".")[-1] else f"{pid}v1"
        authors = entry.get("authors", ["Ada Lovelace"])
        author_xml = "".join(f"<author><name>{name}</name></author>" for name in authors)
        parts.append(
            "<entry>"
            f"<id>http://arxiv.org/abs/{versioned}</id>"
            f"<title>{entry.get('title', 'Untitled')}</title>"
            f"<summary>{entry.get('summary', 'An attention method.')}</summary>"
            f"<published>{entry.get('published', '2026-12-20T10:00:00Z')}</published>"
            f"<updated>{entry.get('updated', entry.get('published', '2026-12-20T10:00:00Z'))}</updated>"
            f"{author_xml}"
            "</entry>"
        )
    parts.append("</feed>")
    return "".join(parts)


def hf_json(entries: list[dict[str, Any]]) -> str:
    payload = []
    for entry in entries:
        pid = entry.get("id", "2612.00002")
        payload.append(
            {
                "paper": {
                    "id": pid,
                    "title": entry.get("title", "Untitled"),
                    "summary": entry.get("summary", "An attention method."),
                    "publishedAt": entry.get("published", "2026-12-20T00:00:00.000Z"),
                    "submittedOnDailyAt": entry.get("daily", "2026-12-20T00:00:00.000Z"),
                    "upvotes": entry.get("upvotes", 3),
                    "authors": [{"name": name} for name in entry.get("authors", ["Ada Lovelace"])],
                }
            }
        )
    return json.dumps(payload)


def base_config(tmp_path: Path, **caps: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["state_dir"] = str(tmp_path / ".watchdog")
    cfg["prefilter"]["weighted_keywords"] = {"attention": 2, "kv cache": 4}
    cfg["prefilter"]["exclude_keywords"] = ["survey"]
    cfg["prefilter"]["min_score"] = 2
    # Keep fixture ordering deterministic by published time rather than score.
    cfg["prefilter"]["title_bonus_multiplier"] = 0.0
    cfg.update({k: v for k, v in caps.items() if k not in ("caps", "prefilter", "arxiv", "hf_daily")})
    cfg["caps"].update({k: v for k, v in caps.items() if k in cfg["caps"]})
    for section in ("prefilter", "arxiv", "hf_daily"):
        if section in caps:
            cfg[section].update(caps[section])
    return cfg


def fake_hardware() -> dict[str, Any]:
    return {
        "platform": "test",
        "machine": "test64",
        "processor": "fake",
        "cpu_count": 8,
        "ram_gb": 32.0,
        "mps_available": True,
        "cuda_available": False,
    }
