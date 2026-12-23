"""Tests for evaluation metrics and the latest-model pointer helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sign_bridge.models.evaluator import evaluate, load_feature_mode, load_model_meta


class _FixedModel:
    """Returns one-hot probabilities for a fixed list of predictions."""

    def __init__(self, preds: list[int], n_classes: int) -> None:
        self._probs = np.eye(n_classes, dtype=np.float32)[preds]

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert len(x) == len(self._probs)
        return self._probs


def test_evaluate_reports_accuracy_and_f1() -> None:
    labels = ["A", "B", "C"]
    y = np.array([0, 0, 1, 1, 2, 2])
    model = _FixedModel([0, 0, 1, 2, 2, 2], n_classes=3)

    report = evaluate(model, np.zeros((6, 4, 2)), y, labels)

    assert report["accuracy"] == pytest.approx(5 / 6)
    assert report["per_class_f1"]["A"] == pytest.approx(1.0)
    assert report["per_class_f1"]["B"] == pytest.approx(2 / 3)
    assert report["per_class_f1"]["C"] == pytest.approx(0.8)
    assert report["macro_f1"] == pytest.approx((1.0 + 2 / 3 + 0.8) / 3)


def test_evaluate_gives_zero_f1_to_classes_never_seen() -> None:
    report = evaluate(_FixedModel([0, 0], 2), np.zeros((2, 1, 1)), np.array([0, 0]), ["A", "B"])
    assert report["per_class_f1"]["B"] == 0.0


def test_evaluate_writes_artifacts(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    stem = tmp_path / "asl_run"
    evaluate(_FixedModel([0, 1], 2), np.zeros((2, 1, 1)), np.array([0, 1]), ["A", "B"],
             output_stem=stem)

    assert Path(f"{stem}.confusion.png").is_file()
    csv = Path(f"{stem}.per_class_f1.csv").read_text(encoding="utf-8").splitlines()
    assert csv[0] == "sign,f1"
    assert len(csv) == 3


def _config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # ``AppConfig.resolve`` resolves against the discovered config file, so the
    # temporary config is also exported through ``SIGN_BRIDGE_CONFIG``.
    (tmp_path / "models").mkdir()
    cfg = tmp_path / "config.yaml"
    cfg.write_text("paths:\n  models_dir: models\n", encoding="utf-8")
    monkeypatch.setenv("SIGN_BRIDGE_CONFIG", str(cfg))
    return str(cfg)


def test_pointer_helpers_without_a_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config(tmp_path, monkeypatch)
    assert load_model_meta("asl", cfg) == {}
    assert load_feature_mode("asl", cfg) == "holistic"


def test_pointer_helpers_read_the_latest_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, monkeypatch)
    meta = {"stem": "asl_x", "feature_mode": "hands_lips", "window_size": 48}
    (tmp_path / "models" / "psl_latest.json").write_text(json.dumps(meta), encoding="utf-8")

    assert load_model_meta("psl", cfg) == meta
    assert load_feature_mode("psl", cfg) == "hands_lips"
    assert load_feature_mode("asl", cfg) == "holistic"
