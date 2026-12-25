"""Verify that the split matches the recorded manifest, without altering it."""

import csv, hashlib, json
from pathlib import Path
import numpy as np
from prepare import names


def audit():
    with np.load("data.npz") as data:
        x, y, paths = [data[k] for k in ("x", "y", "paths")]
        ids = [data[k] for k in ("tr", "va", "te")]
    if not np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(y))):
        raise ValueError("The split is not a partition of the dataset")
    manifest = Path("split.csv")
    with manifest.open(newline="") as f:
        recorded = [(row["path"], row["set"]) for row in csv.DictReader(f)]
    keys = ["train", "val", "test"]
    actual = [(paths[i], key) for key, idx in zip(keys, ids) for i in idx]
    if actual != recorded or any(
        names[j] != s.split("/")[-2] for j, s in zip(y, paths)
    ):
        raise ValueError("Split manifest or class order mismatch")
    sets = [{hashlib.sha256(x[i].tobytes()).digest() for i in idx} for idx in ids]
    overlaps = {
        keys[i] + "_" + keys[j]: len(sets[i] & sets[j])
        for i, j in [(0, 1), (0, 2), (1, 2)]
    }
    if any(overlaps.values()):
        raise ValueError(str(overlaps))
    summary = {
        "images": dict(zip(keys, map(len, ids))),
        "unique_pixels": dict(zip(keys, map(len, sets))),
        "overlap": overlaps,
    }
    print(summary)
    return summary


if __name__ == "__main__":
    Path("split_audit.json").write_text(json.dumps(audit(), indent=2))
