"""Landmark-space augmentation transforms."""

from __future__ import annotations

import numpy as np

from sign_bridge.data.augment import (
    LAYOUTS,
    augment_dataset,
    mirror,
    rotate,
    scale,
    temporal_jitter,
)


def _window(t: int = 16, feats: int = 162, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(t, feats)).astype(np.float32)
    w[:, :63] = 0.0  # left hand undetected in every frame
    return w


def test_mirror_twice_is_identity() -> None:
    w = _window()
    np.testing.assert_allclose(mirror(mirror(w)), w, atol=1e-6)


def test_mirror_twice_is_identity_with_lips() -> None:
    layout = LAYOUTS["holistic_lips"]
    w = _window(feats=188)
    np.testing.assert_allclose(mirror(mirror(w, layout), layout), w, atol=1e-6)


def test_mirror_moves_missing_left_hand_to_right_slot() -> None:
    out = mirror(_window())
    assert np.all(out[:, 63:126] == 0.0)
    assert np.any(out[:, :63] != 0.0)


def test_rotate_and_scale_keep_undetected_points_at_zero() -> None:
    rng = np.random.default_rng(1)
    w = _window()
    assert np.all(rotate(w, 30.0, rng)[:, :63] == 0.0)
    assert np.all(scale(w, 20.0, rng)[:, :63] == 0.0)


def test_rotate_preserves_xy_distance_from_origin() -> None:
    w = _window()
    out = rotate(w, 45.0, np.random.default_rng(2))
    before = np.linalg.norm(w.reshape(16, -1, 3)[..., :2], axis=-1)
    after = np.linalg.norm(out.reshape(16, -1, 3)[..., :2], axis=-1)
    np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-6)


def test_temporal_jitter_keeps_window_length() -> None:
    w = _window(t=24)
    out = temporal_jitter(w, 5, np.random.default_rng(3))
    assert out.shape == w.shape
    assert out.dtype == np.float32


def test_temporal_jitter_with_zero_frames_returns_copy_of_input() -> None:
    w = _window()
    np.testing.assert_array_equal(temporal_jitter(w, 0, np.random.default_rng(4)), w)


def test_augment_dataset_appends_copies_after_originals() -> None:
    x = np.stack([_window(seed=i) for i in range(3)])
    y = np.array([0, 1, 2])
    x_aug, y_aug = augment_dataset(x, y, copies_per_sample=2, seed=7)
    assert x_aug.shape == (9, *x.shape[1:])
    np.testing.assert_array_equal(x_aug[:3], x)
    np.testing.assert_array_equal(y_aug, [0, 1, 2, 0, 1, 2, 0, 1, 2])


def test_augment_dataset_is_reproducible_and_noop_without_copies() -> None:
    x = np.stack([_window(seed=i) for i in range(2)])
    y = np.array([0, 1])
    a, _ = augment_dataset(x, y, copies_per_sample=1, seed=11)
    b, _ = augment_dataset(x, y, copies_per_sample=1, seed=11)
    np.testing.assert_array_equal(a, b)
    same_x, same_y = augment_dataset(x, y, copies_per_sample=0)
    assert same_x is x and same_y is y
