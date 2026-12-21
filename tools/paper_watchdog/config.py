"""Configuration loading and validation for the paper watchdog."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "shadow",
    "state_dir": ".watchdog",
    "sources": {"arxiv": True, "hf_daily": True},
    "arxiv": {
        "categories": ["cs.CL", "cs.LG"],
        "search_terms": ["KV cache", "attention", "inference", "decoding", "quantization"],
        "lookback_days": 3,
        "overlap_hours": 12,
        "max_results": 200,
    },
    "hf_daily": {"limit": 100, "lookback_days": 3, "overlap_hours": 12},
    "prefilter": {
        "min_score": 4,
        "title_bonus_multiplier": 1.0,
        "weighted_keywords": {},
        "exclude_keywords": [],
    },
    "caps": {
        "candidates_per_run": 20,
        "full_texts_per_run": 2,
        "implementations_per_run": 1,
        "repair_attempts": 2,
        "minutes": 60,
        "lock_ttl_minutes": 180,
    },
    "http": {"timeout_seconds": 30, "retries": 2},
    "loop": {
        "enabled": True,
        "agent": "paper-watchdog",
        "model": {"provider_id": "opencode", "model_id": "deepseek-v4.1-flash", "variant": "default"},
        "session_title": "SnapMind paper watchdog loop",
        "job_name": "snapmind-watchdog",
        "max_runs": 8,
        "max_runtime_minutes": 60,
    },
    "review": {
        "enabled": True,
        "delay_minutes": 60,
        "copilot": True,
        "max_fix_rounds": 12,
        "session_title": "SnapMind watchdog PR reviews",
        "job_name": "snapmind-pr-review",
        "max_runs": 8,
        "max_runtime_minutes": 60,
    },
}

VALID_MODES = {"shadow", "implement"}
VALID_SOURCES = {"arxiv", "hf_daily"}


class ConfigError(ValueError):
    """Raised when watchdog configuration is invalid."""


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def default_config_path() -> Path:
    return Path(__file__).with_name("config.json")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config from ``path`` or the package's config.json, merged over defaults."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg_path = Path(path) if path is not None else default_config_path()
    if cfg_path.exists():
        try:
            override = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            raise ConfigError(f"Invalid JSON in {cfg_path}: {exc}") from exc
        if not isinstance(override, dict):
            raise ConfigError(f"{cfg_path} must contain a JSON object")
        cfg = _deep_merge(cfg, override)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    mode = cfg.get("mode")
    if mode not in VALID_MODES:
        raise ConfigError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
    sources = cfg.get("sources", {})
    unknown = set(sources) - VALID_SOURCES
    if unknown:
        raise ConfigError(f"Unknown sources: {sorted(unknown)}")
    caps = cfg.get("caps", {})
    for key in ("candidates_per_run", "full_texts_per_run", "implementations_per_run", "repair_attempts"):
        value = caps.get(key)
        if not isinstance(value, int) or value < 0:
            raise ConfigError(f"caps.{key} must be a non-negative integer, got {value!r}")
    for key in ("minutes", "lock_ttl_minutes"):
        value = caps.get(key)
        if not isinstance(value, int) or value <= 0:
            raise ConfigError(f"caps.{key} must be a positive integer, got {value!r}")
    if cfg.get("state_dir") in (None, ""):
        raise ConfigError("state_dir must be non-empty")
    loop = cfg.get("loop")
    if loop is not None:
        if not isinstance(loop, dict):
            raise ConfigError("loop must be an object")
        if not isinstance(loop.get("enabled", True), bool):
            raise ConfigError("loop.enabled must be a boolean")
        for key in ("agent", "session_title", "job_name"):
            if not isinstance(loop.get(key), str) or not loop.get(key, "").strip():
                raise ConfigError(f"loop.{key} must be a non-empty string")
        for key in ("max_runs", "max_runtime_minutes"):
            value = loop.get(key)
            if not isinstance(value, int) or value <= 0:
                raise ConfigError(f"loop.{key} must be a positive integer, got {value!r}")
        model = loop.get("model")
        if model is not None:
            if not isinstance(model, dict):
                raise ConfigError("loop.model must be an object or null")
            for key in ("provider_id", "model_id"):
                if not isinstance(model.get(key), str) or not model.get(key, "").strip():
                    raise ConfigError(f"loop.model.{key} must be a non-empty string")
    review = cfg.get("review")
    if review is not None:
        if not isinstance(review, dict):
            raise ConfigError("review must be an object")
        for key in ("enabled", "copilot"):
            if not isinstance(review.get(key, False), bool):
                raise ConfigError(f"review.{key} must be a boolean")
        for key in ("delay_minutes", "max_fix_rounds", "max_runs", "max_runtime_minutes"):
            value = review.get(key)
            if not isinstance(value, int) or value <= 0:
                raise ConfigError(f"review.{key} must be a positive integer, got {value!r}")
        for key in ("session_title", "job_name"):
            if not isinstance(review.get(key), str) or not review.get(key, "").strip():
                raise ConfigError(f"review.{key} must be a non-empty string")
