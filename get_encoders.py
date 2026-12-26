"""Fetch the upstream ONNX encoders by commit, never the FER2013 images."""

from pathlib import Path
import hashlib
import os
import requests

ROOT = Path(__file__).resolve().parent
REV = "8de2d590c5d6174cd6c381848db64da54daff46f"
URL = f"https://raw.githubusercontent.com/HSE-asavchenko/face-emotion-recognition/{REV}/models/affectnet_emotions/onnx/"
SOURCES = {
    "afew": (
        URL + "enet_b0_8_best_afew.onnx",
        "7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f",
    ),
    "mbf_va_mtl": (
        URL + "mbf_va_mtl.onnx",
        "0323ace52ea6dbe9aa4a909d20933f7b8629c3fb41249e338f4316abf2a4828c",
    ),
}


def ensure(name, download=True):
    url, expected = SOURCES[name]
    dest = ROOT / "v4" / (name + ".onnx")
    if not dest.exists():
        if not download:
            raise FileNotFoundError("Run python get_encoders.py first")
        print("Downloading", url, flush=True)
        response = requests.get(url, timeout=(15, 120))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"Bad download for {name}")
        dest.parent.mkdir(exist_ok=True)
        temp = dest.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(response.content)
        temp.replace(dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
        raise ValueError(
            f"Unexpected weights: {dest}. Check this file before retrying."
        )
    return dest


if __name__ == "__main__":
    for key in SOURCES:
        print("Verified", ensure(key))
