"""Shared prediction code for the transfer experiment and FastAPI."""

from pathlib import Path
import numpy as np
from scipy.special import softmax
from inference import probabilities
from get_encoders import ensure

ROOT = Path(__file__).resolve().parent


def project(features):
    """Normalize each branch separately before concatenating features."""
    vectors = []
    for logits, code in features:
        norm = np.linalg.norm(code, axis=1, keepdims=True)
        vectors.extend([code / np.maximum(1e-6, norm), logits / 40])
    return np.concatenate(vectors, axis=1).astype(np.float32)


def predict_head(x, w):
    # Parameters from a seven-way linear head, optionally with a residual MLP.
    scores = x @ w["kernel"] + w["bias"]
    if "hidden" in w:
        features = np.maximum(0, x @ w["hidden"] + w["offset"])
        scores += features @ w["out"]
    return softmax(scores, axis=1)


def blend(base, transfer, config):
    alpha = config["transfer_weight"]
    if config["fusion"] == "linear":
        return (1 - alpha) * base + alpha * transfer
    if config["fusion"] == "log":
        return softmax(
            (1 - alpha) * np.log(np.maximum(base, 1e-8))
            + alpha * np.log(np.maximum(transfer, 1e-8)),
            axis=1,
        )
    raise ValueError("Unknown fusion mode")


class Predictor:
    def __init__(self, base, config, folder=ROOT / "v4"):
        self.base = base
        self.config = config
        if config.get("detail_weight", 0):
            from tensorflow import keras

            self.detail = keras.models.load_model(
                folder / "detail.keras", compile=False
            )
        if "encoders" in config:
            from transfer import Encoder

            self.encoders = [Encoder(ensure(name)) for name in config["encoders"]]
            self.heads = []
            for filename in config["heads"]:
                with np.load(folder / filename, allow_pickle=False) as data:
                    self.heads.append(dict(data))

    def __call__(self, images):
        base = probabilities(self.base, images, self.config["tta"])
        if "encoders" not in self.config:
            return base
        return self.combine(images, base)

    def combine(self, images, base):
        gamma = self.config.get("detail_weight", 0)
        if gamma:
            extra = probabilities(self.detail, images, self.config["detail_tta"])
            base = (1 - gamma) * base + gamma * extra
        return self.transfer(images, base)

    def transfer(self, images, base):
        branches = []
        for view in (
            [images, images[:, :, ::-1, :]]
            if self.config["transfer_flip"]
            else [images]
        ):
            x = project([model(view) for model in self.encoders])
            branches.extend(predict_head(x, w) for w in self.heads)
        return blend(base, np.mean(branches, axis=0), self.config)
