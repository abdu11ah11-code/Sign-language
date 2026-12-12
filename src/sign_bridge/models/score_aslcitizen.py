"""``sign-score-aslcitizen``: score the installed ASL model on the ASL Citizen test signers.

Reproduces the numbers on the results page: top-1 and top-5 accuracy, and macro
F1, precision and recall. The test split holds 11 signers who appear nowhere in
training. Macro scores are averaged over the signs that occur in the test set
(204 of the 250), because a sign with no test clips has no recall to measure.

Run from the project folder after ``sign-import-aslcitizen`` and
``sign-check-aslcitizen``::

    sign-score-aslcitizen                       # the installed model (all ensemble members)
    sign-score-aslcitizen --json scores.json    # also save the numbers
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from sign_bridge.logging_conf import configure_logging
from sign_bridge.typing import NDArray


def scores(y_true: NDArray, probs: NDArray) -> dict[str, float]:
    """Accuracy and macro F1 / precision / recall (in %) over the signs present in ``y_true``.

    Args:
        y_true: True class index per clip.
        probs: ``(clips, classes)`` probabilities.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    y_true = np.asarray(y_true)
    pred = probs.argmax(axis=1)
    top5 = np.argsort(probs, axis=1)[:, -5:]
    present = np.unique(y_true)
    kw: dict[str, Any] = {"labels": present, "average": "macro", "zero_division": 0}
    return {
        "clips": int(len(y_true)),
        "signs": int(len(present)),
        "top1": round(100 * float((pred == y_true).mean()), 2),
        "top5": round(100 * float((top5 == y_true[:, None]).any(axis=1).mean()), 2),
        "macro_f1": round(100 * float(f1_score(y_true, pred, **kw)), 2),
        "macro_precision": round(100 * float(precision_score(y_true, pred, **kw)), 2),
        "macro_recall": round(100 * float(recall_score(y_true, pred, **kw)), 2),
    }


def score(data: Path) -> dict[str, float]:
    """Score the installed ASL model on the test split of an ASL Citizen import folder."""
    from sign_bridge.data.asl_citizen import training_clips
    from sign_bridge.data.preprocess import normalize_window, resample_clip
    from sign_bridge.models.evaluator import load_latest_model, load_model_meta

    model, labels, scaler = load_latest_model("asl")
    meta = load_model_meta("asl")
    mode = str(meta.get("feature_mode", "holistic_lips_clip"))
    window = int(meta.get("window_size", 64))
    test = training_clips(data, labels, ("test",))
    x = np.stack([normalize_window(resample_clip(c.astype(np.float32), window), mode)
                  for c in test.clips])
    x = scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype(np.float32)
    probs = model.predict(x, batch_size=256, verbose=0)
    result = scores(np.asarray(test.labels), probs)
    result["models"] = len(model) if hasattr(model, "__len__") else 1
    return result


def main() -> None:
    """Entry point for ``sign-score-aslcitizen``."""
    configure_logging(logging.WARNING)
    parser = argparse.ArgumentParser(
        prog="sign-score-aslcitizen",
        description="Score the installed ASL model on the ASL Citizen test signers.")
    parser.add_argument("--data", type=Path, default=Path("data/asl_citizen"),
                        help="the import folder (default: data/asl_citizen)")
    parser.add_argument("--json", type=Path, help="also write the scores to this file")
    args = parser.parse_args()

    r = score(args.data)
    print(f"\nASL Citizen test: {r['clips']:,} clips, {r['signs']} signs, "
          f"{r['models']} model(s) answering together\n")
    for name, key in (("Accuracy (top-1)", "top1"), ("Top-5 accuracy", "top5"),
                      ("Macro F1", "macro_f1"), ("Macro precision", "macro_precision"),
                      ("Macro recall", "macro_recall")):
        print(f"  {name:18s} {r[key]:6.2f}%")
    if args.json:
        args.json.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"\nSaved to {args.json}")


if __name__ == "__main__":
    main()
