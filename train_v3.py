"""Fine-tune the released v2 weights using only the training split of FER2013."""

import os

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "7")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
from pathlib import Path
import math
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from audit_split import audit

BATCH = 128


def augment(images, rng):
    for im, (flip, angle, scale, dx, dy, erase, u, v, sharp, size) in zip(
        images, rng.random((len(images), 10))
    ):
        a = im[:, :, 0]
        # Include pixel-aligned images so that the CNN also sees the original texture.
        if sharp < 0.30:
            mat = np.array([[1.0, 0.0, int(dx * 5) - 2], [0.0, 1.0, int(dy * 5) - 2]])
        else:
            mat = cv2.getRotationMatrix2D(
                (23.5, 23.5), 24 * (angle - 0.5), 0.88 + 0.24 * scale
            )
            mat[:, 2] += [6 * dx - 3, 6 * dy - 3]
        a[:] = cv2.warpAffine(
            a[:, ::-1] if flip < 0.5 else a,
            mat,
            (48, 48),
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if erase < 0.28:
            side = 6 + int(7 * size)
            i, j = int(u * (49 - side)), int(v * (49 - side))
            a[i : i + side, j : j + side] = int(a.mean())
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("base_v2.keras"))
    parser.add_argument("--out", type=Path, default=Path("v3"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.epochs < 2 or (args.out / "train.csv").exists():
        parser.error("Use >=2 epochs and a fresh output folder")
    audit()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cv2.setNumThreads(1)
    with np.load("data.npz") as d:
        x, y, tr, va = [d[i] for i in ("x", "y", "tr", "va")]
    y = np.eye(7, dtype=np.float32)[y]

    def batches():
        while True:
            ids = rng.permutation(tr)
            for start in range(0, len(ids), BATCH):
                idx = ids[start : start + BATCH]
                yield augment(x[idx], rng), y[idx]

    train = tf.data.Dataset.from_generator(
        batches,
        output_signature=(
            tf.TensorSpec((None, 48, 48, 1), tf.uint8),
            tf.TensorSpec((None, 7), tf.float32),
        ),
    ).prefetch(3)
    model = keras.models.load_model(args.base, compile=False)
    model.compile(
        keras.optimizers.AdamW(learning_rate=0.0012, weight_decay=0.025),
        keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
        metrics=["accuracy"],
        steps_per_execution=5,
    )

    def rate(epoch):
        return (
            0.000035
            + 0.001165 * (1 + math.cos(math.pi * epoch / (args.epochs - 1))) / 2
        )

    class Snapshots(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if epoch + 1 in (args.epochs // 2, 3 * args.epochs // 4, args.epochs):
                self.model.save(out / f"epoch-{epoch+1}.keras")

    model.fit(
        train,
        shuffle=False,
        steps_per_epoch=math.ceil(len(tr) / BATCH),
        epochs=args.epochs,
        validation_data=(x[va], y[va]),
        validation_batch_size=BATCH,
        verbose=2,
        callbacks=[
            keras.callbacks.LearningRateScheduler(rate),
            keras.callbacks.CSVLogger(out / "train.csv"),
            keras.callbacks.ModelCheckpoint(
                out / "val.keras", monitor="val_accuracy", save_best_only=True
            ),
            keras.callbacks.ModelCheckpoint(
                out / "loss.keras", monitor="val_loss", save_best_only=True
            ),
            Snapshots(),
        ],
    )


if __name__ == "__main__":
    main()
