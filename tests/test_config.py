"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from sign_bridge.config import AppConfig, load_config


def _write(tmp_path: Path, text: str) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(text, encoding="utf-8")
    return cfg


def test_empty_file_gives_library_defaults(tmp_path: Path) -> None:
    cfg = load_config(str(_write(tmp_path, "")))
    assert cfg == AppConfig()
    assert cfg.app.default_language == "asl"


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="themee"):
        load_config(str(_write(tmp_path, "ui:\n  themee: dark\n")))


def test_out_of_range_values_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="base_font_px"):
        load_config(str(_write(tmp_path, "ui:\n  base_font_px: 4\n")))


def test_config_is_frozen() -> None:
    cfg = AppConfig()
    with pytest.raises(ValidationError):
        cfg.ui.show_fps = False  # type: ignore[misc]


def test_env_variable_points_at_config_and_resolves_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write(tmp_path, "paths:\n  models_dir: trained\n")
    monkeypatch.setenv("SIGN_BRIDGE_CONFIG", str(cfg_path))
    load_config.cache_clear()
    try:
        cfg = load_config()
        assert cfg.paths.models_dir == Path("trained")
        assert cfg.resolve(cfg.paths.models_dir) == (tmp_path / "trained").resolve()
    finally:
        load_config.cache_clear()
