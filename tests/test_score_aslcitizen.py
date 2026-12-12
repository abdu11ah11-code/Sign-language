"""The scoring used for the ASL Citizen results (accuracy, macro F1/precision/recall)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sign_bridge.models.score_aslcitizen import scores  # noqa: E402


def test_perfect_answers_score_100() -> None:
    y = np.array([0, 1, 2, 2])
    r = scores(y, np.eye(4)[y])
    assert r["top1"] == r["macro_f1"] == r["macro_precision"] == r["macro_recall"] == 100.0
    assert r["clips"] == 4 and r["signs"] == 3


def test_macro_scores_average_only_signs_in_the_test() -> None:
    # Sign 3 never occurs in the test, so it must not pull the averages down.
    y = np.array([0, 0, 1, 1])
    probs = np.eye(4)[[0, 1, 1, 1]]           # one clip of sign 0 read as sign 1
    r = scores(y, probs)
    assert r["top1"] == 75.0
    assert r["signs"] == 2
    assert r["macro_recall"] == pytest.approx(75.0)            # (0.5 + 1.0) / 2
    assert r["macro_precision"] == pytest.approx(83.33, abs=0.01)  # (1.0 + 2/3) / 2


def test_top5_counts_the_right_sign_anywhere_in_the_best_five() -> None:
    y = np.array([0])
    probs = np.array([[0.1, 0.3, 0.2, 0.15, 0.12, 0.13]])    # sign 0 is 6th of 6
    assert scores(y, probs)["top5"] == 0.0
    probs = np.array([[0.14, 0.3, 0.2, 0.15, 0.12, 0.09]])   # sign 0 is 4th
    assert scores(y, probs)["top5"] == 100.0
