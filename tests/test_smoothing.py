"""Tests for temporal smoothing / sign locking."""

from __future__ import annotations

from sign_bridge.inference.smoothing import PredictionSmoother


def test_locks_after_consistent_high_confidence() -> None:
    sm = PredictionSmoother(lock_frames=5, confidence_threshold=0.8, agreement=0.7)
    result = None
    for _ in range(5):
        result = sm.update("HELLO", 0.9)
    assert result is not None and result.is_stable
    assert result.label == "HELLO"


def test_does_not_lock_below_confidence() -> None:
    sm = PredictionSmoother(lock_frames=5, confidence_threshold=0.8, agreement=0.7)
    result = None
    for _ in range(6):
        result = sm.update("HELLO", 0.5)  # consistently low
    assert result is not None and not result.is_stable


def test_does_not_lock_when_jittery() -> None:
    sm = PredictionSmoother(lock_frames=6, confidence_threshold=0.8, agreement=0.7)
    labels = ["A", "B", "A", "C", "A", "B"]  # no 70% majority
    result = None
    for lbl in labels:
        result = sm.update(lbl, 0.95)
    assert result is not None and not result.is_stable


def test_reset_clears_history() -> None:
    sm = PredictionSmoother(lock_frames=3, confidence_threshold=0.8, agreement=0.7)
    for _ in range(3):
        sm.update("YES", 0.9)
    sm.reset()
    assert sm.latest == (None, 0.0)
    # One post-reset update cannot meet lock_frames=3 yet.
    assert not sm.update("YES", 0.9).is_stable


def test_old_predictions_leave_the_window() -> None:
    sm = PredictionSmoother(lock_frames=4, confidence_threshold=0.8, agreement=0.75)
    for _ in range(4):
        sm.update("NO", 0.9)
    result = None
    for _ in range(4):
        result = sm.update("YES", 0.9)
    # The four NO predictions have been pushed out, so YES alone fills the window.
    assert result is not None and result.label == "YES" and result.is_stable


def test_confidence_is_the_mean_of_the_majority_label_only() -> None:
    sm = PredictionSmoother(lock_frames=4, confidence_threshold=0.8, agreement=0.7)
    for label, conf in [("A", 0.9), ("A", 0.8), ("A", 0.85), ("B", 0.1)]:
        result = sm.update(label, conf)
    assert result.label == "A"
    assert abs(result.confidence - 0.85) < 1e-9  # B's 0.1 is not averaged in
    assert result.is_stable                      # 3/4 = 75% agree, mean 0.8


def test_latest_is_the_last_raw_prediction() -> None:
    sm = PredictionSmoother(lock_frames=5)
    assert sm.latest == (None, 0.0)
    sm.update("A", 0.9)
    sm.update("B", 0.4)
    assert sm.latest == ("B", 0.4)


def test_zero_length_window_never_locks() -> None:
    result = PredictionSmoother(lock_frames=0).update("A", 1.0)
    assert result.label is None and not result.is_stable
