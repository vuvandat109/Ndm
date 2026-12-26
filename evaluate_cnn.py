"""Evaluate one frozen CNN candidate with unchanged V4 transfer and TTA."""

import argparse
import csv
import json
from pathlib import Path
import hashlib
import numpy as np
from tune_cnn import keras, evaluate
from fusion import Predictor
from audit_split import audit
from prepare import names


def load_candidate(folder):
    path = folder / "candidate.keras"
    if path.exists():
        return keras.models.load_model(path, compile=False)
    if (
        hashlib.sha256(Path("best.keras").read_bytes()).hexdigest()
        != "aa4ea0299f29c5727456097900d201eb8165133ca88d20b0308dc3dfdae6c4bc"
    ):
        raise ValueError("Expected the original V4 CNN")
    model = keras.models.load_model("best.keras", compile=False)
    weights = model.get_weights()
    with np.load(folder / "weights.npz", allow_pickle=False) as patch:
        if set(patch.files) != {"w40", "w45", "w46"}:
            raise ValueError("Expected only last convolution and Dense weights")
        for key in patch.files:
            weights[int(key[1:])] = patch[key]
    model.set_weights(weights)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("cnn-run"))
    folder = parser.parse_args().folder
    audit()
    with np.load("data.npz") as d:
        ids = d["te"]
        x, y, paths = [d[k][ids] for k in ("x", "y", "paths")]
    with open("predictions.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    if [r["path"] for r in rows] != list(paths):
        raise ValueError("Test manifest mismatch")
    original = np.array([names.index(r["pred"]) for r in rows])
    config = json.loads(Path("metrics.json").read_text())["best"]
    model = load_candidate(folder)
    predictor = Predictor(model, config)
    scores = np.concatenate([predictor(x[i : i + 32]) for i in range(0, len(x), 32)])
    np.testing.assert_allclose(scores.sum(1), 1.0, atol=1e-5)
    pred = scores.argmax(1)
    report = evaluate(y, scores)
    report.update(
        total=len(y),
        original=int((original == y).sum()),
        fixed=int(((pred == y) & (original != y)).sum()),
        regressed=int(((pred != y) & (original == y)).sum()),
    )
    print(report)
    (folder / "test.json").write_text(json.dumps(report, indent=2))
    with (folder / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "true", "pred", "confidence", *names])
        for path, t, p, row in zip(paths, y, pred, scores, strict=True):
            writer.writerow([path, names[t], names[p], row.max(), *row])


if __name__ == "__main__":
    main()
