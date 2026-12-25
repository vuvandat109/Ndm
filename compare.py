"""Compare ordered sets of predictions on the same images. No training or re-ranking."""

from pathlib import Path
import csv, json, sys
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from prepare import names


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["path"], r["true"]) for r in rows]
    assert len(set(i[0] for i in keys)) == len(keys)
    scores = np.array([[float(row[n]) for n in names] for row in rows])
    assert np.allclose(scores.sum(1), 1, atol=1e-5)
    y = np.array([names.index(r["true"]) for r in rows])
    pred = np.array([names.index(r["pred"]) for r in rows])
    assert np.array_equal(scores.argmax(1), pred)
    return keys, y, pred


if __name__ == "__main__":
    a, y, old = read(sys.argv[1])
    b, _, new = read("predictions.csv")
    if a != b:
        raise ValueError(
            "Comparison requires identical testing files, order and ground truth"
        )
    m = json.loads(Path("metrics.json").read_text())
    assert np.array_equal(confusion_matrix(y, new), np.array(m["cm"]))
    assert len(a) == m["total"] and sum(new == y) == m["correct"]
    oldreport = classification_report(
        y, old, target_names=names, output_dict=True, zero_division=0
    )
    res = {
        "previous_commit": "06072b522746f43d5b4b22f2a704ccbba623b169",
        "test_images": len(y),
        "previous_report": oldreport,
        "fixed": int(((new == y) & (old != y)).sum()),
        "regressed": int(((new != y) & (old == y)).sum()),
        "unchanged_correct": int(((new == y) & (old == y)).sum()),
        "both_wrong": int(((new != y) & (old != y)).sum()),
        "delta_accuracy_pp": 100 * (m["report"]["accuracy"] - oldreport["accuracy"]),
        "delta_macro_f1_pp": 100
        * (m["report"]["macro avg"]["f1-score"] - oldreport["macro avg"]["f1-score"]),
    }
    print({k: v for k, v in res.items() if k != "previous_report"})
    Path("v2/comparison.json").write_text(json.dumps(res, indent=2))
