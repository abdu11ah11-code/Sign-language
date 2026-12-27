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


def test_config_is_found_in_a_parent_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sign_bridge.config import _find_config_path

    cfg_path = _write(tmp_path, "")
    nested = tmp_path / "notebooks" / "deep"
    nested.mkdir(parents=True)
    monkeypatch.delenv("SIGN_BRIDGE_CONFIG", raising=False)
    monkeypatch.chdir(nested)
    assert _find_config_path() == cfg_path.resolve()
    assert AppConfig().resolve(Path("models")) == (tmp_path / "models").resolve()


def test_env_variable_wins_over_the_upward_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sign_bridge.config import _find_config_path

    _write(tmp_path, "")
    other = tmp_path / "elsewhere"
    other.mkdir()
    chosen = _write(other, "")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SIGN_BRIDGE_CONFIG", str(chosen))
    assert _find_config_path() == chosen.resolve()
