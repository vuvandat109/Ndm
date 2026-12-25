"""Train FER CNN on tr only. Select the best validation checkpoint with evaluate_v2.py."""

import os

os.environ.update(
    TF_NUM_INTRAOP_THREADS="7", TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2"
)
import numpy as np, tensorflow as tf, cv2, math, argparse
from tensorflow import keras as k
from tensorflow.keras import layers as L
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=36)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", default="v2")
parser.add_argument(
    "--fine-tune",
    type=Path,
    help="Start from this Keras checkpoint in a separate output folder",
)
args = parser.parse_args()
if args.fine_tune and args.fine_tune.resolve().parent == Path(args.out).resolve():
    parser.error("Use a separate folder for fine-tuning")
k.utils.set_random_seed(args.seed)
rng = np.random.default_rng(args.seed)
cv2.setNumThreads(1)
d = np.load("data.npz")
x, y, tr, va = [d[i] for i in ["x", "y", "tr", "va"]]
out = Path(args.out)
out.mkdir(exist_ok=True)
batch_size = 128


def batches():
    while True:
        ids = rng.permutation(tr)
        for start in range(0, len(ids), batch_size):
            ix = ids[start : start + batch_size]
            b = x[ix].copy()
            for im, (flip, angle, scale, dx, dy, cut, u, v) in zip(
                b, rng.random((len(ix), 8))
            ):
                a = im[:, :, 0]
                mat = cv2.getRotationMatrix2D(
                    (23.5, 23.5),
                    (18 if args.fine_tune else 24) * (angle - 0.5),
                    0.91 + 0.18 * scale,
                )
                mat[:, 2] += [5 * dx - 2.5, 5 * dy - 2.5]
                a[:] = cv2.warpAffine(
                    a[:, ::-1] if flip < 0.5 else a,
                    mat,
                    (48, 48),
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                if cut < (0.15 if args.fine_tune else 0.25):
                    i, j = int(u * 40), int(v * 40)
                    a[i : i + 8, j : j + 8] = 127
            yield b, y[ix].astype(np.int32)


ds = tf.data.Dataset.from_generator(
    batches,
    output_signature=(
        tf.TensorSpec((None, 48, 48, 1), tf.uint8),
        tf.TensorSpec((None,), tf.int32),
    ),
).prefetch(3)
m = k.Sequential(
    [
        k.Input((48, 48, 1)),
        L.LayerNormalization(axis=(1, 2, 3), scale=False, center=False, epsilon=1.0),
    ]
)
for i, (c, n) in enumerate([(24, 2), (48, 2), (96, 3), (160, 2)]):
    for j in range(n):
        stem = i == j == 0
        m.add(
            L.Conv2D(
                c,
                5 if stem else 3,
                strides=2 if stem else 1,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
            )
        )
        m.add(L.BatchNormalization(momentum=0.9))
        m.add(L.Activation("relu"))
    if i < 3:
        m.add(L.MaxPool2D())
        m.add(L.SpatialDropout2D([0.05, 0.1, 0.15][i]))
m.add(L.GlobalAveragePooling2D())
m.add(L.Dropout(0.25))
m.add(L.Dense(7, activation="softmax"))


if args.fine_tune:
    m = k.models.load_model(args.fine_tune, compile=False)


def rate(e):
    if args.fine_tune:
        return (
            0.00002
            + 0.00078 * (1 + math.cos(math.pi * e / max(1, args.epochs - 1))) / 2
        )
    if e < 3:
        return [0.00065, 0.00135, 0.002][e]
    return (
        0.000025
        + 0.001975 * (1 + math.cos(math.pi * (e - 2) / max(1, args.epochs - 3))) / 2
    )


m.compile(
    k.optimizers.AdamW(learning_rate=0.001, weight_decay=0.01),
    "sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
m.summary()
m.fit(
    ds,
    shuffle=False,
    steps_per_epoch=math.ceil(len(tr) / batch_size),
    epochs=args.epochs,
    validation_data=(x[va], y[va]),
    validation_batch_size=128,
    verbose=2,
    callbacks=[
        k.callbacks.LearningRateScheduler(rate),
        k.callbacks.CSVLogger(out / "train.csv"),
        k.callbacks.ModelCheckpoint(
            str(out / "val.keras"), monitor="val_accuracy", save_best_only=True
        ),
        k.callbacks.ModelCheckpoint(
            str(out / "loss.keras"), monitor="val_loss", save_best_only=True
        ),
    ],
)
