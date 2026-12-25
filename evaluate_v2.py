"""Choose one configuration using validation. Evaluate the selected model once on test."""

import argparse, os

os.environ.update(
    TF_NUM_INTRAOP_THREADS="6", TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2"
)
from pathlib import Path
import json, csv
import numpy as np
from tensorflow import keras
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from prepare import names
from inference import views, probabilities
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(y, p):
    return classification_report(
        y, np.argmax(p, axis=1), target_names=names, output_dict=True, zero_division=0
    )


def select(x, y, va, folder):
    hist = np.genfromtxt(folder / "train.csv", delimiter=",", names=True, ndmin=1)
    runs = []
    seen = set()
    for key, idx in [
        ("val", hist["val_accuracy"].argmax()),
        ("loss", hist["val_loss"].argmin()),
    ]:
        if idx in seen:
            continue
        seen.add(idx)
        m = keras.models.load_model(folder / (key + ".keras"), compile=False)
        total = 0.0
        for count, view in enumerate(views(x[va], "shift"), 1):
            p = m.predict(view, batch_size=128, verbose=0)
            total = total + p
            if count not in (1, 2, 10):
                continue
            mode = {1: "plain", 2: "flip", 10: "shift"}[count]
            r = report(y[va], total / count)
            run = dict(
                model=key + ".keras",
                epoch=int(idx) + 1,
                flip=count > 1,
                tta=mode,
                views=count,
                accuracy=r["accuracy"],
                macro=r["macro avg"]["f1-score"],
                params=m.count_params(),
            )
            runs.append(run)
            print(run, flush=True)
    return max(runs, key=lambda a: (a["accuracy"], a["macro"], -a["views"])), runs


def plots(stages, cm):
    folder = stages[0]
    h = np.genfromtxt(folder / "train.csv", delimiter=",", names=True, ndmin=1)
    if len(stages) > 1:
        extra = np.genfromtxt(
            stages[1] / "train.csv", delimiter=",", names=True, ndmin=1
        )
        extra["epoch"] += len(h)
        boundary = len(h) + 0.5
        h = np.concatenate([h, extra])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, key, title in zip(ax, ["accuracy", "loss"], ["Độ chính xác", "Hàm mất mát"]):
        for pre, label, color in [
            ("", "Train", "#146458"),
            ("val_", "Validation", "#b94b15"),
        ]:
            a.plot(h["epoch"] + 1, h[pre + key], label=label, color=color)
        a.set(title=title, xlabel="Vòng huấn luyện")
        if len(stages) > 1:
            a.axvline(
                boundary, color="#526b86", linestyle=":", label="Bắt đầu tinh chỉnh"
            )
        a.legend()
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig("history.png", dpi=150)
    fig, a = plt.subplots(figsize=(8, 5.6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=a, cmap="Blues", colorbar=False, values_format="d"
    )
    a.set(xlabel="Nhãn dự đoán", ylabel="Nhãn dữ liệu")
    fig.tight_layout()
    fig.savefig("cm.png", dpi=160)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("v2"))
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument(
        "--fine",
        type=Path,
        help="Compare additional fine-tuning checkpoints on validation",
    )
    args = parser.parse_args()
    folder = args.out
    d = np.load("data.npz")
    x, y, va = d["x"], d["y"], d["va"]
    stages = [folder]
    if args.fine:
        stages.append(args.fine)
    runs = []
    for path in stages:
        _, trials = select(x, y, va, path)
        for trial in trials:
            trial["stage"] = str(path)
        runs.extend(trials)
    best = max(runs, key=lambda a: (a["accuracy"], a["macro"], -a["views"]))
    (folder / "selection.json").write_text(
        json.dumps(dict(best=best, experiments=runs), indent=2)
    )
    if args.validation_only:
        return
    m = keras.models.load_model(Path(best["stage"]) / best["model"], compile=False)
    m.save("best.keras")
    te = d["te"]
    p = np.concatenate(
        [
            probabilities(m, x[te[i : i + 32]], best["tta"])
            for i in range(0, len(te), 32)
        ]
    )
    pred = p.argmax(1)
    cm = confusion_matrix(y[te], pred)
    r = report(y[te], p)
    summary = dict(
        version=2,
        classes=names,
        report=r,
        cm=cm.tolist(),
        correct=int(cm.trace()),
        total=len(te),
        experiments=runs,
        best=best,
    )
    Path("metrics.json").write_text(json.dumps(summary, indent=2))
    print("Test", summary["correct"], summary["total"], r, flush=True)
    with open("predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "confidence"] + names)
        for path, a, b, row in zip(d["paths"][te], y[te], pred, p):
            w.writerow([path, names[a], names[b], row.max(), *row])
    plots(stages, cm)


if __name__ == "__main__":
    main()
