"""Replay the published CNN on FER2013, without training or writing any results."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from tensorflow import keras
from audit_split import audit
from fusion import Predictor
from prepare import names


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    audit()
    summary = json.loads(Path("metrics.json").read_text(encoding="utf-8"))
    selected = summary["best"]
    require(summary["classes"] == names, "Class order changed")
    model = keras.models.load_model("best.keras", compile=False)
    require(model.count_params() == selected["params"], "Wrong model size")
    predictor = Predictor(model, selected)
    with np.load("data.npz") as data:
        x, y, paths = data["x"], data["y"], data["paths"]
        val, test = data["va"], data["te"]
    with open("predictions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(test) == summary["total"], "Test size mismatch")
    require(
        all(
            row["path"] == paths[i] and row["true"] == names[y[i]]
            for row, i in zip(rows, test)
        ),
        "Test order or labels changed",
    )
    print(
        f"Model: {model.count_params()} parameters, TTA: {selected['tta']}", flush=True
    )
    for label, ids in [("Validation", val), ("Test", test)]:
        parts = []
        for start in range(0, len(ids), 32):
            batch = x[ids[start : start + 32]]
            parts.append(predictor(batch))
            if start % 1024 == 0:
                print(f"{label}: {start + len(batch)}/{len(ids)}", flush=True)
        scores = np.concatenate(parts)
        require(np.isfinite(scores).all(), "Invalid model scores")
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-5)
        pred = scores.argmax(axis=1)
        truth = y[ids]
        correct = int((pred == truth).sum())
        acc = accuracy_score(truth, pred)
        macro = f1_score(truth, pred, average="macro", zero_division=0)
        print(
            f"{label}: {correct}/{len(ids)}, accuracy {acc:.4%}, macro F1 {macro:.4%}",
            flush=True,
        )
        if label == "Validation":
            np.testing.assert_allclose(
                [acc, macro], [selected["accuracy"], selected["macro"]], atol=1e-7
            )
            continue
        report = summary["report"]
        np.testing.assert_allclose(
            [acc, macro],
            [report["accuracy"], report["macro avg"]["f1-score"]],
            atol=1e-7,
        )
        require(correct == summary["correct"], "Correct count mismatch")
        np.testing.assert_array_equal(confusion_matrix(truth, pred), summary["cm"])
        np.testing.assert_array_equal(
            [names[k] for k in pred], [r["pred"] for r in rows]
        )
        saved = np.array([[float(r[n]) for n in names] for r in rows])
        np.testing.assert_allclose(scores, saved, rtol=1e-5, atol=2e-5)
        print(
            f"All test rows matched. Maximum score difference: {abs(scores - saved).max():.3g}"
        )


if __name__ == "__main__":
    verify()
