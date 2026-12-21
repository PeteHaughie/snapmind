from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.paper_watchdog.cli import main
from tools.paper_watchdog.config import ConfigError, load_config, validate_config


def test_load_package_config_is_valid():
    cfg = load_config()
    assert cfg["mode"] in {"shadow", "implement"}
    assert cfg["sources"] == {"arxiv": True, "hf_daily": True}
    assert cfg["caps"]["implementations_per_run"] == 1
    assert len(cfg["prefilter"]["weighted_keywords"]) > 0


def test_load_config_override_and_invalid(tmp_path: Path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"mode": "implement", "caps": {"candidates_per_run": 3}}), encoding="utf-8")
    cfg = load_config(path)
    assert cfg["mode"] == "implement"
    assert cfg["caps"]["candidates_per_run"] == 3
    # Unspecified values still come from defaults.
    assert cfg["caps"]["lock_ttl_minutes"] == 180

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"mode": "yolo"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="mode"):
        load_config(bad)


def test_validate_config_rejects_bad_caps():
    cfg = load_config()
    cfg["caps"]["candidates_per_run"] = -1
    with pytest.raises(ConfigError, match="non-negative"):
        validate_config(cfg)
    cfg = load_config()
    cfg["sources"]["unknown"] = True
    with pytest.raises(ConfigError, match="Unknown sources"):
        validate_config(cfg)
    cfg = load_config()
    cfg["loop"]["max_runs"] = 0
    with pytest.raises(ConfigError, match="loop.max_runs"):
        validate_config(cfg)
    cfg = load_config()
    cfg["loop"]["agent"] = ""
    with pytest.raises(ConfigError, match="loop.agent"):
        validate_config(cfg)
    cfg = load_config()
    cfg["loop"]["model"] = {"provider_id": "opencode", "model_id": ""}
    with pytest.raises(ConfigError, match="loop.model.model_id"):
        validate_config(cfg)


def test_cli_status_on_empty_state(tmp_path: Path, capsys):
    state = tmp_path / "state"
    code = main(["status", "--state-dir", str(state)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == load_config()["mode"]
    assert payload["counts"] == {}
    assert payload["active_run"] is None
    assert payload["lock_held"] is False


def test_cli_rejects_bad_now_and_missing_active_run(tmp_path: Path, capsys):
    code = main(["status", "--state-dir", str(tmp_path / "s"), "--now", "not-a-date"])
    assert code == 2
    assert "could not parse --now" in capsys.readouterr().err
    code = main(["finish", "--state-dir", str(tmp_path / "s")])
    assert code == 2
    assert "no active run" in capsys.readouterr().err


def test_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "paper_watchdog" in capsys.readouterr().out
