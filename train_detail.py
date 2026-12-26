"""Train a second CNN on the exact V2 manifest, without access to test labels in fit."""

import os

os.environ.update(
    TF_NUM_INTRAOP_THREADS="7", TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2"
)
import math
from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras as k
from tensorflow.keras import layers as L

EPOCHS = 52  # horizon of the original cosine schedule, snapshot taken at epoch 31
BATCH = 128
SEED = 611
out = Path("detail-run")


def batches(x, y, ids):
    rng = np.random.default_rng(SEED)
    while True:
        order = rng.permutation(ids)
        for a in range(0, len(ids), BATCH):
            ix = order[a : a + BATCH]
            images = x[ix].copy()
            for frame, r in zip(images, rng.random((len(ix), 9))):
                im = frame[:, :, 0]
                if r[0] < 0.5:
                    im[:] = im[:, ::-1]
                if r[1] < 0.85:
                    mat = cv2.getRotationMatrix2D(
                        (23.5, 23.5), 20 * r[2] - 10, 0.93 + 0.16 * r[3]
                    )
                    mat[:, 2] += 4 * (r[4:6] - 0.5)
                    im[:] = cv2.warpAffine(
                        im, mat, (48, 48), borderMode=cv2.BORDER_REFLECT_101
                    )
                if r[6] < 0.2:
                    i, j = (r[7:9] * 39).astype(int)
                    im[i : i + 9, j : j + 9] = 127
            yield images, y[ix].astype("int32")


def build():
    m = k.Sequential(name="fer_detail")
    m.add(k.Input((48, 48, 1)))
    m.add(L.LayerNormalization(axis=(1, 2, 3), scale=False, center=False, epsilon=1.0))
    for c, n, drop in [
        (16, 1, 0.0),
        (32, 2, 0.05),
        (64, 2, 0.1),
        (128, 3, 0.15),
        (192, 2, 0),
    ]:
        for j in range(n):
            m.add(
                L.Conv2D(
                    c, 3, padding="same", use_bias=False, kernel_initializer="he_normal"
                )
            )
            m.add(L.BatchNormalization(momentum=0.9))
            m.add(L.Activation("relu"))
        if c != 192:
            m.add(L.MaxPooling2D())
        if drop:
            m.add(L.SpatialDropout2D(drop))
    m.add(L.GlobalAveragePooling2D())
    m.add(L.Dropout(0.25))
    m.add(L.Dense(7, activation="softmax"))
    return m


def lr(e):
    if e < 3:
        return [0.0005, 0.001, 0.0015][e]
    return 0.00002 + 0.00148 * (1 + math.cos(math.pi * (e - 3) / (EPOCHS - 4))) / 2


def train():
    cv2.setNumThreads(1)
    k.utils.set_random_seed(SEED)
    out.mkdir(exist_ok=False)
    d = np.load("data.npz")
    x, y, tr, va = [d[i] for i in ("x", "y", "tr", "va")]
    ds = tf.data.Dataset.from_generator(
        lambda: batches(x, y, tr),
        output_signature=(
            tf.TensorSpec((None, 48, 48, 1), tf.uint8),
            tf.TensorSpec((None,), tf.int32),
        ),
    ).prefetch(3)
    m = build()
    m.compile(
        k.optimizers.AdamW(weight_decay=0.015),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    m.summary()
    m.fit(
        ds,
        shuffle=False,
        steps_per_epoch=math.ceil(len(tr) / BATCH),
        epochs=31,
        validation_data=(x[va], y[va]),
        validation_batch_size=BATCH,
        verbose=2,
        callbacks=[
            k.callbacks.LearningRateScheduler(lr),
            k.callbacks.CSVLogger(out / "train.csv"),
            k.callbacks.ModelCheckpoint(
                out / "accuracy.keras", monitor="val_accuracy", save_best_only=True
            ),
            k.callbacks.ModelCheckpoint(
                out / "loss.keras", monitor="val_loss", save_best_only=True
            ),
        ],
    )


if __name__ == "__main__":
    train()
    k.models.load_model(out / "accuracy.keras", compile=False).save(
        out / "detail.keras"
    )
