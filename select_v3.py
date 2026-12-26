"""Compare a fixed list of candidates on validation; never score the test set here."""

import os

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pathlib import Path
import argparse, json, hashlib
import numpy as np
from sklearn.metrics import f1_score, log_loss
from tensorflow import keras
from inference import views

VIEWS = {2: "flip", 10: "shift", 14: "scale"}
BASE = {"v2": Path("base_v2.keras"), "v1": Path("base_v1.keras")}


def valid_scores(path, x, cache=None):
    if cache:
        digest = hashlib.sha256()
        for f in (path, Path("inference.py"), Path(__file__)):
            digest.update(f.read_bytes())
        digest.update(x.tobytes())
        key = cache / (digest.hexdigest() + ".npz")
        if key.exists():
            with np.load(key) as data:
                return {mode: data[mode] for mode in VIEWS.values()}
    model = keras.models.load_model(path, compile=False)
    result = {}
    total = 0.0
    for count, a in enumerate(views(x, "scale"), 1):
        p = np.concatenate(
            [
                model(a[i : i + 128], training=False).numpy()
                for i in range(0, len(a), 128)
            ]
        )
        total = total + p
        if count in VIEWS:
            result[VIEWS[count]] = total / count
    if cache:
        cache.mkdir(exist_ok=True, parents=True)
        np.savez(key, **result)
    return result


def evaluate(y, p):
    pred = p.argmax(1)
    return dict(
        accuracy=float(np.mean(y == pred)),
        correct=int(np.sum(y == pred)),
        macro=float(f1_score(y, pred, average="macro")),
        nll=float(
            log_loss(y, p.astype("float64") / p.astype("float64").sum(1, keepdims=True))
        ),
    )


def build(paths, weights):
    """Use only standard Keras layers so the web app still loads one file."""
    inp = keras.Input((48, 48, 1), name="gray")
    terms = []
    for key, weight in weights.items():
        net = keras.models.load_model(paths[key], compile=False)
        net.name = "cnn_" + key
        terms.append(keras.layers.Rescaling(weight, name="weight_" + key)(net(inp)))
    output = keras.layers.Add()(terms) if len(terms) > 1 else terms[0]
    return keras.Model(inp, output, name="fer_v3")


def select(folder, cache=None, prime=False):
    with np.load("data.npz") as d:
        ix = d["va"]
        x = d["x"][ix]
        y = d["y"][ix]
    paths = dict(BASE)
    scores = {}
    for key, path in paths.items():
        scores[key] = valid_scores(path, x, cache)
        print(
            key,
            {mode: evaluate(y, p)["accuracy"] for mode, p in scores[key].items()},
            flush=True,
        )
    if prime:
        return
    h = np.genfromtxt(folder / "train.csv", delimiter=",", names=True, ndmin=1)
    epochs = {}
    for key, i in [
        ("val", h["val_accuracy"].argmax()),
        ("loss", h["val_loss"].argmin()),
        ("final", len(h) - 1),
    ]:
        if int(i) + 1 in epochs.values():
            continue
        epochs[key] = int(i) + 1
        paths[key] = folder / (
            (key if key != "final" else f"epoch-{len(h)}") + ".keras"
        )
        scores[key] = valid_scores(paths[key], x, cache)
        print(
            key,
            {mode: evaluate(y, p)["accuracy"] for mode, p in scores[key].items()},
            flush=True,
        )
    runs = []

    def trial(weights, mode, n):
        p = sum(w * scores[key][mode] for key, w in weights.items())
        row = dict(weights=weights, tta=mode, views=n, **evaluate(y, p))
        runs.append(row)
        return row

    baseline = trial({"v2": 1.0}, "shift", 10)
    for key in epochs:
        for n, mode in VIEWS.items():
            trial({key: 1.0}, mode, n)
            trial({key: 0.5, "v2": 0.5}, mode, n)
            trial({key: 0.45, "v2": 0.4, "v1": 0.15}, mode, n)
    # Hold back candidates that lose macro F1 to the published v2 on validation.
    eligible = [r for r in runs if r["macro"] >= baseline["macro"]]
    best = max(
        eligible,
        key=lambda r: (r["correct"], -r["nll"], -r["views"] * len(r["weights"])),
    )
    model = build(paths, best["weights"])
    best = dict(best, params=model.count_params(), model="candidate.keras", flip=True)
    print("Selected", best, flush=True)
    model.save(folder / "candidate.keras")
    (folder / "selection.json").write_text(
        json.dumps(
            dict(best=best, validation_images=len(y), epochs=epochs, experiments=runs),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("v3"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--prime",
        action="store_true",
        help="Only cache validation outputs of previous models",
    )
    args = parser.parse_args()
    select(args.out, args.cache, args.prime)
