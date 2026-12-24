"""Tests for the model spec helpers (models/registry.py) that need no Keras."""

from __future__ import annotations

import pytest

from sign_bridge.config import load_config
from sign_bridge.models.registry import (
    ARCHITECTURES,
    build_from_spec,
    default_params,
    make_spec,
)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_default_params_carry_the_training_learning_rate(arch: str) -> None:
    cfg = load_config()
    params = default_params(arch, cfg)
    assert params["learning_rate"] == cfg.training.learning_rate


def test_lstm_params_come_from_the_model_section() -> None:
    cfg = load_config()
    params = default_params("lstm", cfg)
    assert params["lstm_units"] == list(cfg.model.lstm_units)
    assert isinstance(params["lstm_units"], list)          # JSON-able, unlike a tuple
    assert params["dense_units"] == cfg.model.dense_units
    assert params["dropout"] == cfg.model.dropout


def test_transformer_params_come_from_their_own_section() -> None:
    cfg = load_config()
    params = default_params("transformer", cfg)
    tr = cfg.model.transformer
    assert (params["d_model"], params["num_heads"], params["ff_dim"], params["num_blocks"]) == (
        tr.d_model, tr.num_heads, tr.ff_dim, tr.num_blocks)


def test_conv_transformer_params_come_from_their_own_section() -> None:
    cfg = load_config()
    params = default_params("conv_transformer", cfg)
    ct = cfg.model.conv_transformer
    assert params["dim"] == ct.dim
    assert params["label_smoothing"] == ct.label_smoothing
    assert params["weight_decay"] == ct.weight_decay


def test_unknown_architecture_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown architecture 'gru'"):
        default_params("gru", load_config())
    with pytest.raises(ValueError, match="Unknown architecture 'gru'"):
        build_from_spec(make_spec("gru", 2, 8, 4, {}))


def test_make_spec_coerces_sizes_and_copies_params() -> None:
    params = {"dropout": 0.1}
    spec = make_spec("lstm", 3.0, "16", 188, params)  # type: ignore[arg-type]
    assert spec == {"architecture": "lstm", "num_classes": 3, "window_size": 16,
                    "feature_dim": 188, "params": {"dropout": 0.1}}
    params["dropout"] = 0.9
    assert spec["params"]["dropout"] == 0.1                # later edits don't leak in
