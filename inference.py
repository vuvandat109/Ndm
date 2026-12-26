"""Shared preprocessing for Keras evaluation and FastAPI, NHWC uint8."""

import numpy as np


def views(x, mode):
    yield x
    if mode == "plain":
        return
    yield x[:, :, ::-1, :]
    if mode == "flip":
        return
    if mode not in ("shift", "scale"):
        raise ValueError("Unsupported TTA mode " + mode)
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    for i, j in [(0, 1), (2, 1), (1, 0), (1, 2)]:
        a = padded[:, i : i + 48, j : j + 48, :]
        yield a
        yield a[:, :, ::-1, :]

    if mode == "scale":
        import cv2

        # Centre zoom in and out, with their horizontal reflections.
        for scale in (0.94, 1.06):
            mat = cv2.getRotationMatrix2D((23.5, 23.5), 0, scale)
            a = np.empty_like(x)
            for i, im in enumerate(x):
                a[i, :, :, 0] = cv2.warpAffine(
                    im[:, :, 0], mat, (48, 48), borderMode=cv2.BORDER_REFLECT_101
                )
            yield a
            yield a[:, :, ::-1, :]


def probabilities(model, x, mode):
    multiple = np.concatenate(list(views(x, mode)), axis=0)
    scores = model(multiple, training=False).numpy()
    return scores.reshape(-1, len(x), 7).mean(axis=0)
