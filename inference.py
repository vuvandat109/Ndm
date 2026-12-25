"""Shared preprocessing for Keras evaluation and FastAPI, NHWC uint8."""

import numpy as np


def views(x, mode):
    yield x
    if mode == "plain":
        return
    yield x[:, :, ::-1, :]
    if mode == "flip":
        return
    if mode != "shift":
        raise ValueError("Unsupported TTA mode " + mode)
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    for i, j in [(0, 1), (2, 1), (1, 0), (1, 2)]:
        a = padded[:, i : i + 48, j : j + 48, :]
        yield a
        yield a[:, :, ::-1, :]


def probabilities(model, x, mode):
    multiple = np.concatenate(list(views(x, mode)), axis=0)
    scores = model(multiple, training=False).numpy()
    return scores.reshape(-1, len(x), 7).mean(axis=0)
