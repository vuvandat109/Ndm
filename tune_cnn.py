"""Fine-tune only the last convolution and classifier of cnn_val in FER v4."""

import os

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "5")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
from pathlib import Path
import numpy as np
from tensorflow import keras
from audit_split import audit
from inference import views
from select_v3 import evaluate
from fusion import blend, Predictor


def forward(model, x, batch=128):
    return np.concatenate(
        [
            model(x[i : i + batch], training=False).numpy()
            for i in range(0, len(x), batch)
        ]
    )


def split(net):
    last = max(
        i
        for i, layer in enumerate(net.layers)
        if isinstance(layer, keras.layers.Conv2D)
    )
    prefix = keras.Sequential(net.layers[:last])
    suffix = keras.Sequential(net.layers[last:])
    for layer in suffix.layers:
        layer.trainable = isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense))
    return prefix, suffix


def features(model, prefix, x, v):
    train = np.concatenate([forward(prefix, a) for a in views(x, "flip")])
    print("train", train.shape, flush=True)
    valid = []
    other = 0.0
    for i, a in enumerate(views(v, "scale"), 1):
        valid.append(forward(prefix, a))
        other += 0.40 * forward(model.get_layer("cnn_v2"), a) + 0.15 * forward(
            model.get_layer("cnn_v1"), a
        )
        print("view", i, flush=True)
    return train, np.concatenate(valid), other / len(valid)


def train(model, suffix, train, valid, other, transfer, y, target, config, out):
    rng = np.random.default_rng(42)
    labels = np.eye(7, dtype=np.float32)[np.tile(y, 2)]
    original = suffix.get_weights()
    results = []

    from scipy.special import softmax

    prior = np.log(np.bincount(y) / len(y)).astype(np.float32)

    def score(epoch, fraction, raw, scale=1.0, balance=0.0):
        # Interpolate only the fitted weights, without adding inference layers.
        p = raw
        if scale != 1 or balance != 0:
            p = softmax(
                scale * np.log(np.maximum(raw, 1e-30)) - balance * prior, axis=1
            )
        p = p.reshape(14, len(target), 7).mean(0)
        cnn = other + 0.45 * p
        row = dict(
            epoch=epoch,
            fraction=fraction,
            scale=scale,
            balance=balance,
            cnn=evaluate(target, cnn),
            fused=evaluate(target, blend(cnn, transfer, config)),
        )
        print(row, flush=True)
        results.append(row)
        return row

    base = score(0, 0.0, forward(suffix, valid, 512))
    if base["cnn"]["correct"] != 1775 or base["fused"]["correct"] != 1936:
        raise ValueError("Baseline mismatch")
    best = base
    chosen = original
    suffix.compile(
        keras.optimizers.AdamW(learning_rate=0.00015, weight_decay=0.01),
        keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
    )
    for epoch, rate in enumerate([0.00015, 0.00008, 0.00004], 1):
        suffix.optimizer.learning_rate.assign(rate)
        ids = rng.permutation(len(train))
        for i in range(0, len(ids), 256):
            idx = ids[i : i + 256]
            suffix.train_on_batch(train[idx], labels[idx])
        fitted = suffix.get_weights()
        for fraction in (0.25, 0.5, 1.0):
            suffix.set_weights(
                [a + fraction * (b - a) for a, b in zip(original, fitted)]
            )
            raw = forward(suffix, valid, 512)
            for scale in (0.85, 1.0, 1.15, 1.30, 1.5):
                for balance in (0.0, 0.10, 0.25):
                    row = score(epoch, fraction, raw, scale, balance)
                    if all(
                        row[k]["correct"] > base[k]["correct"]
                        and row[k]["macro"] >= base[k]["macro"]
                        for k in ("cnn", "fused")
                    ) and (
                        row["fused"]["correct"],
                        row["cnn"]["correct"],
                        -row["fused"]["nll"],
                    ) > (
                        best["fused"]["correct"],
                        best["cnn"]["correct"],
                        -best["fused"]["nll"],
                    ):
                        chosen = suffix.get_weights()
                        # Fold calibration into the CNN final Dense kernel and bias.
                        chosen[-2] *= scale
                        chosen[-1] = chosen[-1] * scale - balance * prior
                        best = row
        suffix.set_weights(fitted)
    suffix.set_weights(chosen)
    (out / "selection.json").write_text(
        json.dumps(dict(best=best, trials=results), indent=2)
    )
    if best is not base:
        model.save(out / "candidate.keras")
    print("Selected", best, flush=True)


def main():
    import argparse
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("cnn-new"))
    out = parser.parse_args().out
    audit()
    if (
        hashlib.sha256(Path("best.keras").read_bytes()).hexdigest()
        != "aa4ea0299f29c5727456097900d201eb8165133ca88d20b0308dc3dfdae6c4bc"
    ):
        raise ValueError("Expected the original V4 CNN")
    out.mkdir(parents=True, exist_ok=False)
    with np.load("data.npz") as d:
        x, y, tr, va = (d[k] for k in ("x", "y", "tr", "va"))
    config = json.loads(Path("metrics.json").read_text())["best"]
    keras.utils.set_random_seed(42)
    model = keras.models.load_model("best.keras", compile=False)
    prefix, suffix = split(model.get_layer("cnn_val"))
    a, b, c = features(model, prefix, x[tr], x[va])
    # Read the fixed transfer probabilities once for the entire search.
    predictor = Predictor(None, dict(config, transfer_weight=1.0))
    transfer = np.concatenate(
        [
            predictor.transfer(x[ids], np.ones((len(ids), 7)))
            for ids in np.array_split(va, (len(va) + 31) // 32)
        ]
    )
    train(model, suffix, a, b, c, transfer, y[tr], y[va], config, out)


if __name__ == "__main__":
    main()
