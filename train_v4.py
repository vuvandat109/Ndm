"""Train new classifiers on FER2013 train and select the fusion on validation."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json, csv, hashlib
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from audit_split import audit
from get_encoders import ensure
from transfer import Encoder
from fusion import project, predict_head, blend

BACKBONES = ["mbf_va_mtl", "afew"]
BASE = "aa4ea0299f29c5727456097900d201eb8165133ca88d20b0308dc3dfdae6c4bc"


def cache(folder, name, split, idx, images, flip=False):
    path = folder / f"{name}-{split}-0-{int(flip)}.npz"
    if not path.exists():
        logits, features = Encoder(ensure(name)).run(
            images[:, :, ::-1, :] if flip else images
        )
        np.savez(path, indices=idx, features=features, logits=logits)
    with np.load(path) as data:
        np.testing.assert_array_equal(data["indices"], idx)
        return data["logits"], data["features"]


def summarize(p, y):
    pred = p.argmax(axis=1)
    return dict(
        correct=int((pred == y).sum()),
        accuracy=float((pred == y).mean()),
        macro=float(f1_score(y, pred, average="macro")),
        nll=float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-9)).mean()),
    )


def linear(x, y, c):
    fit = LogisticRegression(solver="lbfgs", C=c, max_iter=250, tol=2e-5).fit(x, y)
    return dict(
        kernel=fit.coef_.T.astype("float32"), bias=fit.intercept_.astype("float32")
    )


def residual(x, y, v, t, seed, epochs=20):
    """Fine-tune a softmax head with a ReLU residual branch, dropout and AdamW."""
    rng = np.random.default_rng(seed)
    labels = np.eye(7, dtype="float32")[y]
    d = x.shape[1]
    params = dict(
        kernel=np.zeros((d, 7), "f"),
        bias=np.zeros(7, "f"),
        hidden=rng.normal(0, 0.45, (d, 128)).astype("f"),
        offset=np.zeros(128, "f"),
        out=rng.normal(0, 0.04, (128, 7)).astype("f"),
    )
    first = {k: np.zeros_like(a) for k, a in params.items()}
    second = {k: np.zeros_like(a) for k, a in params.items()}
    step = 0
    history = []
    best_loss = np.inf
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        rate = 0.0003 + 0.0097 * (1 + np.cos(np.pi * epoch / (epochs - 1))) / 2
        for i in range(0, len(y), 512):
            step += 1
            idx = order[i : i + 512]
            a = x[idx]
            a *= (rng.random(a.shape, dtype="f") >= 0.25) / 0.75
            h = np.maximum(0, a @ params["hidden"] + params["offset"])
            mask = (rng.random(h.shape, dtype="f") >= 0.35).astype("f") / 0.65
            p = softmax(
                a @ params["kernel"] + params["bias"] + (h * mask) @ params["out"],
                axis=1,
            )
            e = (p - labels[idx]) / len(idx)
            dh = (e @ params["out"].T) * mask * (h > 0)
            gradients = dict(
                kernel=a.T @ e,
                bias=e.sum(0),
                hidden=a.T @ dh,
                offset=dh.sum(0),
                out=(h * mask).T @ e,
            )
            for key, g in gradients.items():
                first[key] *= 0.9
                first[key] += 0.1 * g
                second[key] *= 0.999
                second[key] += 0.001 * g * g
                update = (first[key] / (1 - 0.9**step)) / (
                    np.sqrt(second[key] / (1 - 0.999**step)) + 1e-8
                )
                params[key] -= rate * (update + 0.01 * params[key])
        info = summarize(predict_head(v, params), t)
        train = summarize(predict_head(x, params), y)
        row = dict(
            epoch=epoch + 1,
            accuracy=train["accuracy"],
            loss=train["nll"],
            val_accuracy=info["accuracy"],
            val_loss=info["nll"],
        )
        history.append(row)
        print(
            seed,
            epoch + 1,
            round(train["accuracy"], 4),
            round(info["accuracy"], 4),
            round(info["nll"], 5),
            flush=True,
        )
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            best = {k: p.copy() for k, p in params.items()}
    return best, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("run4"))
    parser.add_argument("--cache", type=Path, default=Path("v4"))
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    args.cache.mkdir(parents=True, exist_ok=True)
    audit()
    if hashlib.sha256(Path("best.keras").read_bytes()).hexdigest() != BASE:
        raise ValueError("Expected the released v3 model as base")
    with np.load("data.npz") as data:
        tr, va = data["tr"], data["va"]
        x, y = data["x"][tr], data["y"][tr]
        v, t = data["x"][va], data["y"][va]
    train = project([cache(args.cache, n, "tr", tr, x) for n in BACKBONES])
    valid = project([cache(args.cache, n, "va", va, v) for n in BACKBONES])
    flipped = project([cache(args.cache, n, "va", va, v, True) for n in BACKBONES])
    detail_path = args.cache / "detail.npy"
    if not (args.cache / "detail.keras").exists():
        raise FileNotFoundError("Need v4/detail.keras from the second CNN")
    if not detail_path.exists():
        from tensorflow import keras
        from inference import probabilities

        extra = keras.models.load_model(args.cache / "detail.keras", compile=False)
        np.save(
            detail_path,
            np.concatenate(
                [
                    probabilities(extra, v[i : i + 32], "shift")
                    for i in range(0, len(v), 32)
                ]
            ),
        )
    detail = np.load(detail_path)
    base_path = args.cache / "base.npy"
    if not base_path.exists():
        from tensorflow import keras
        from inference import probabilities

        model = keras.models.load_model("best.keras", compile=False)
        base = np.concatenate(
            [probabilities(model, v[i : i + 32], "scale") for i in range(0, len(v), 32)]
        )
        np.save(base_path, base)
    base = np.load(base_path)
    base_stats = summarize(base, t)
    if base_stats["correct"] != 1775 or abs(base_stats["nll"] - 0.9280626) > 0.0001:
        raise ValueError("v3 validation mismatch")
    heads = {}
    for c in [0.2, 1, 8]:
        heads[f"linear{c}"] = linear(train, y, c)
    for seed in (42, 2026):
        w, history = residual(train, y, valid, t, seed)
        heads[f"mlp{seed}"] = w
        with (folder / f"train{seed}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    scores = {k: predict_head(valid, w) for k, w in heads.items()}
    mirror = {k: predict_head(flipped, w) for k, w in heads.items()}
    candidates = [
        ["linear0.2"],
        ["linear1"],
        ["linear8"],
        ["mlp42", "mlp2026"],
        ["linear1", "mlp42", "mlp2026"],
    ]
    trials = []
    for names in candidates:
        for flip in (False, True):
            p = np.mean(
                [scores[n] for n in names]
                + ([mirror[n] for n in names] if flip else []),
                axis=0,
            )
            for kind in ("linear", "log"):
                for gamma in (0.0, 0.4):
                    for alpha in (0.35, 0.5, 0.65, 0.8):
                        config = dict(
                            encoders=BACKBONES,
                            heads=[n + ".npz" for n in names],
                            fusion=kind,
                            transfer_weight=alpha,
                            detail_weight=gamma,
                            detail_tta="shift",
                            transfer_flip=flip,
                        )
                        q = blend((1 - gamma) * base + gamma * detail, p, config)
                        trials.append(dict(**config, **summarize(q, t)))
    eligible = [
        r
        for r in trials
        if r["macro"] >= base_stats["macro"] and r["correct"] > base_stats["correct"]
    ]
    if not eligible:
        raise ValueError("No validation improvement, keep v3")
    # Within three validation images (0.11 pp), favor lower log loss.
    peak = max(r["correct"] for r in eligible)
    best = min(
        (r for r in eligible if r["correct"] >= peak - 3), key=lambda r: r["nll"]
    )
    if best["detail_weight"]:
        import shutil

        shutil.copyfile(args.cache / "detail.keras", folder / "detail.keras")
    for file in best["heads"]:
        np.savez_compressed(folder / file, **heads[Path(file).stem])
    results = dict(
        best=best,
        validation_images=len(t),
        base=base_stats,
        detail=summarize(detail, t),
        classifiers={k: summarize(p, t) for k, p in scores.items()},
        experiments=trials,
    )
    (folder / "selection.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Validation", best, flush=True)


if __name__ == "__main__":
    main()
