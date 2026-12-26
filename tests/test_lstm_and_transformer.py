"""The two older architectures: the LSTM and the plain transformer encoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from sign_bridge.models.lstm_classifier import build_lstm  # noqa: E402
from sign_bridge.models.transformer_clf import PositionalEncoding, build_transformer  # noqa: E402


def test_lstm_gives_one_probability_row_per_window() -> None:
    model = build_lstm(4, window_size=10, feature_dim=12, lstm_units=(8, 4), dense_units=8)
    assert model.input_shape == (None, 10, 12)
    assert [layer.name for layer in model.layers if layer.name.startswith("lstm_")] == [
        "lstm_0",
        "lstm_1",
    ]
    out = model.predict_on_batch(np.zeros((3, 10, 12), np.float32))
    assert out.shape == (3, 4)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_transformer_gives_one_probability_row_per_window() -> None:
    model = build_transformer(
        5, window_size=8, feature_dim=6, d_model=16, num_heads=2, ff_dim=16, num_blocks=1
    )
    out = model.predict_on_batch(np.random.default_rng(0).normal(size=(2, 8, 6)))
    assert out.shape == (2, 5)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_positional_encoding_alternates_sine_and_cosine() -> None:
    layer = PositionalEncoding(4, 6)
    enc = layer(tf.zeros((1, 3, 6))).numpy()[0]
    assert enc.shape == (3, 6)
    assert np.allclose(enc[0, 0::2], 0.0) and np.allclose(enc[0, 1::2], 1.0)  # position 0
    assert enc[1, 0] == pytest.approx(np.sin(1.0), abs=1e-6)
    assert layer.get_config()["max_len"] == 4 and layer.get_config()["d_model"] == 6


def test_transformer_survives_save_and_load(tmp_path: Path) -> None:
    model = build_transformer(
        3, window_size=6, feature_dim=4, d_model=8, num_heads=2, ff_dim=8, num_blocks=1
    )
    x = np.random.default_rng(1).normal(size=(2, 6, 4)).astype(np.float32)
    path = tmp_path / "t.keras"
    model.save(path)
    loaded = tf.keras.models.load_model(path, compile=False)
    assert np.allclose(model.predict_on_batch(x), loaded.predict_on_batch(x), atol=1e-5)
