"""Score one frozen FER2013 configuration and write its artifacts to a separate directory."""

import argparse
from pathlib import Path
import json
import csv
import os
import shutil

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "7")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from tensorflow import keras
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from inference import probabilities
from audit_split import audit
from prepare import names
from compare import read


def plots(out, history, cm):
    from matplotlib import pyplot as plt

    h = np.genfromtxt(history, delimiter=",", names=True, ndmin=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(
        axes, ("accuracy", "loss"), ("Độ chính xác", "Hàm mất mát")
    ):
        for pre, label, color in [
            ("", "Train", "#006e60"),
            ("val_", "Validation", "#b74c18"),
        ]:
            ax.plot(
                h["epoch"] + 1, h[pre + key], marker="o", ms=4, color=color, label=label
            )
        ax.set(title=title, xlabel="Vòng tinh chỉnh v3")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "history.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn dữ liệu")
    fig.tight_layout()
    fig.savefig(out / "cm.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("v3"), help="Training and selection directory"
    )
    parser.add_argument("--dest", type=Path, default=Path("results-v3"))
    parser.add_argument("--previous", type=Path, default=Path("predictions-v2.csv"))
    args = parser.parse_args()
    audit()
    folder = args.out
    dest = args.dest
    selection = json.loads((folder / "selection.json").read_text())
    best = selection["best"]
    if best["weights"] == {"v2": 1.0}:
        raise SystemExit("No validation improvement. Keep the published model.")
    model = keras.models.load_model(folder / "candidate.keras", compile=False)
    if model.count_params() != best["params"]:
        raise ValueError("Checkpoint does not match validation selection")
    with np.load("data.npz") as d:
        idx = d["te"]
        x = d["x"][idx]
        y = d["y"][idx]
        paths = d["paths"][idx]
    keys, old_y, old = read(args.previous)
    if keys != [(p, names[k]) for p, k in zip(paths, y)] or not np.array_equal(
        y, old_y
    ):
        raise ValueError("v2 reference must use exactly the same test rows")
    dest.mkdir(parents=True, exist_ok=False)
    pieces = []
    for i in range(0, len(x), 32):
        pieces.append(probabilities(model, x[i : i + 32], best["tta"]))
        if i % 1024 == 0:
            print(f"Test: {min(i+32,len(y))}/{len(y)}", flush=True)
    scores = np.concatenate(pieces)
    np.testing.assert_allclose(scores.sum(1), 1, atol=1e-5)
    new = scores.argmax(1)
    cm = confusion_matrix(y, new)

    def report(pred):
        return classification_report(
            y, pred, target_names=names, output_dict=True, zero_division=0
        )

    r = report(new)
    previous = report(old)
    summary = dict(
        version=3,
        classes=names,
        correct=int(cm.trace()),
        total=len(y),
        report=r,
        cm=cm.tolist(),
        best=dict(best, model="best.keras"),
        experiments=selection["experiments"],
    )
    comparison = dict(
        previous_commit="6434ae6694f6eb89cf69071124eb94a2b67a38ad",
        test_images=len(y),
        previous_report=previous,
        fixed=int(((new == y) & (old != y)).sum()),
        regressed=int(((new != y) & (old == y)).sum()),
        unchanged_correct=int(((new == y) & (old == y)).sum()),
        both_wrong=int(((new != y) & (old != y)).sum()),
        delta_accuracy_pp=100 * (r["accuracy"] - previous["accuracy"]),
        delta_macro_f1_pp=100
        * (r["macro avg"]["f1-score"] - previous["macro avg"]["f1-score"]),
    )
    print(
        "Test",
        summary["correct"],
        len(y),
        r["accuracy"],
        r["macro avg"]["f1-score"],
        flush=True,
    )
    for filename, obj in [("metrics.json", summary), ("comparison.json", comparison)]:
        (dest / filename).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    with (dest / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "pred", "confidence"] + names)
        for path, t, p, row in zip(paths, y, new, scores):
            writer.writerow([path, names[t], names[p], row.max(), *row])
    shutil.copyfile(folder / "candidate.keras", dest / "best.keras")
    plots(dest, folder / "train.csv", cm)


if __name__ == "__main__":
    main()
