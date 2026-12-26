"""Score one frozen FER2013 configuration and write its artifacts to a separate directory."""

import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import csv
import os

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "7")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from fusion import Predictor

import hashlib
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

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
        ax.set(title=title, xlabel="Vòng huấn luyện bộ phân loại v4 (seed 42)")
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
        "--out",
        type=Path,
        default=Path("run4"),
        help="Training and selection directory",
    )
    parser.add_argument("--dest", type=Path, default=Path("results-v4"))
    parser.add_argument("--previous", type=Path, default=Path("predictions-v3.csv"))
    parser.add_argument(
        "--workers", type=int, default=1, help="CPU workers for the two ONNX encoders"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    audit()
    folder = args.out
    dest = args.dest
    selection = json.loads((folder / "selection.json").read_text())
    best = selection["best"]
    # Use immutable outputs from the frozen v3 branch. The full replay in
    # verify_v2.py does not use this cache and recomputes every branch.
    if (
        hashlib.sha256(args.previous.read_bytes()).hexdigest()
        != "ab5a90ed98c8d9c2883e94a7d79daaaf32cdb9a355d11a80ab604d0cd14dd462"
    ):
        raise ValueError("Expected the published v3 predictions")
    if (
        hashlib.sha256(Path("best.keras").read_bytes()).hexdigest()
        != "aa4ea0299f29c5727456097900d201eb8165133ca88d20b0308dc3dfdae6c4bc"
    ):
        raise ValueError("Expected the released v3 base")
    if best["correct"] <= selection["base"]["correct"]:
        raise ValueError("No validation improvement")
    best = dict(
        best, model="best.keras", params=1424357, tta="scale", views=14, flip=True
    )
    predictor = Predictor(None, best, folder)
    with open(args.previous, newline="") as f:
        base = np.array(
            [[float(r[k]) for k in names] for r in csv.DictReader(f)], dtype="float32"
        )
    with np.load("data.npz") as d:
        idx = d["te"]
        x = d["x"][idx]
        y = d["y"][idx]
        paths = d["paths"][idx]
    keys, old_y, old = read(args.previous)
    if keys != [(p, names[k]) for p, k in zip(paths, y)] or not np.array_equal(
        y, old_y
    ):
        raise ValueError("v3 reference must use exactly the same test rows")
    dest.mkdir(parents=True, exist_ok=False)
    # Keep the Keras branch sequential. Only the frozen CPU encoders run concurrently.
    pieces = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0, len(x), 96):
            inputs = x[i : i + 96]
            existing = base[i : i + 96]
            gamma = best["detail_weight"]
            if gamma:
                from inference import probabilities

                extra = np.concatenate(
                    [
                        probabilities(
                            predictor.detail, inputs[j : j + 24], best["detail_tta"]
                        )
                        for j in range(0, len(inputs), 24)
                    ]
                )
                existing = (1 - gamma) * existing + gamma * extra

            def batch(j):
                return predictor.transfer(inputs[j : j + 8], existing[j : j + 8])

            pieces.extend(pool.map(batch, range(0, len(inputs), 8)))
            if i % 480 == 0 or i + 96 >= len(x):
                print(f"Test: {min(i+96,len(y))}/{len(y)}", flush=True)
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
        version=4,
        classes=names,
        correct=int(cm.trace()),
        total=len(y),
        report=r,
        cm=cm.tolist(),
        best=dict(best, model="best.keras"),
        experiments=selection["experiments"],
    )
    comparison = dict(
        previous_commit="43457e05c3d0e601c0d2d5276856b9864d2208c9",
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

    plots(dest, folder / "train42.csv", cm)


if __name__ == "__main__":
    main()
