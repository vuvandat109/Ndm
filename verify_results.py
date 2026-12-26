"""Audit the published numbers using only Python's standard library (no model run)."""

import csv
import json
import math
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    summary = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    labels = summary["classes"]

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    with (root / "split.csv").open(encoding="utf-8", newline="") as file:
        manifest = [r["path"] for r in csv.DictReader(file) if r["set"] == "test"]
    require(
        len(set(manifest)) == len(manifest) == 7178, "Unexpected FER2013 test manifest"
    )
    cm = [[0] * len(labels) for _ in labels]
    with (root / "predictions.csv").open(encoding="utf-8", newline="") as file:
        for path, row in zip(manifest, csv.DictReader(file), strict=True):
            require(row["path"] == path and row["true"] == path.split("/")[-2], path)
            scores = [float(row[name]) for name in labels]
            require(
                all(0 <= p <= 1 for p in scores) and abs(sum(scores) - 1) < 1e-5, path
            )
            i = labels.index(row["true"])
            j = scores.index(max(scores))
            require(
                labels[j] == row["pred"]
                and abs(scores[j] - float(row["confidence"])) < 1e-6,
                path,
            )
            cm[i][j] += 1
    require(cm == summary["cm"], "Confusion matrix mismatch")
    correct = sum(cm[i][i] for i in range(len(cm)))
    accuracy = correct / len(manifest)
    macro = sum(
        2 * row[i] / (sum(row) + sum(col[i] for col in cm)) for i, row in enumerate(cm)
    ) / len(labels)
    require(
        summary["correct"] == correct and summary["total"] == len(manifest),
        "Count mismatch",
    )
    require(math.isclose(accuracy, summary["report"]["accuracy"]), "Accuracy mismatch")
    require(
        math.isclose(macro, summary["report"]["macro avg"]["f1-score"]),
        "Macro F1 mismatch",
    )
    if summary["version"] == 4:
        selection = json.loads((root / "v4/selection.json").read_text(encoding="utf-8"))
        comparison = json.loads(
            (root / "v4/comparison.json").read_text(encoding="utf-8")
        )
        require(
            all(summary["best"].get(k) == v for k, v in selection["best"].items()),
            "Validation configuration mismatch",
        )
        require(
            comparison["fixed"] - comparison["regressed"] == correct - 4765,
            "Comparison mismatch",
        )
    print(
        f"CNN v{summary['version']} | {correct}/{len(manifest)} | Accuracy {accuracy:.2%} | Macro F1 {macro:.2%}"
    )


if __name__ == "__main__":
    main()
