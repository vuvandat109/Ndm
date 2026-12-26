"""Download pinned comparison files for the v3/v4 experiments."""

from pathlib import Path
import hashlib
import requests

V1 = "06072b522746f43d5b4b22f2a704ccbba623b169"
V2 = "6434ae6694f6eb89cf69071124eb94a2b67a38ad"
FILES = {
    "base_v1.keras": (
        V1,
        "best.keras",
        "41810265bc4b94eb85b1acf545a940c0598218daef87fb036e440209ba552ee7",
    ),
    "base_v2.keras": (
        V2,
        "best.keras",
        "d9ac1604caf44d3c66abd0a3dbbf546d34b58f0ba915a2b1f6a260b3466232c1",
    ),
    "predictions-v2.csv": (
        V2,
        "predictions.csv",
        "c81c8eefa6fb53e2baa9a7795b0f7c6afb6adb37a0747cc5a0948a5ce1047912",
    ),
}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v3", action="store_true", help="Only fetch the v3 reference for v4"
    )
    args = parser.parse_args()
    files = (
        {
            "predictions-v3.csv": (
                "43457e05c3d0e601c0d2d5276856b9864d2208c9",
                "predictions.csv",
                "ab5a90ed98c8d9c2883e94a7d79daaaf32cdb9a355d11a80ab604d0cd14dd462",
            )
        }
        if args.v3
        else FILES
    )
    for filename, (ref, name, checksum) in files.items():
        path = Path(filename)
        if path.exists():
            content = path.read_bytes()
        else:
            response = requests.get(
                f"https://raw.githubusercontent.com/vuvandat109/Ndm/{ref}/{name}",
                timeout=120,
            )
            response.raise_for_status()
            content = response.content
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(
                f"Unexpected content for {filename}, check the file before retrying."
            )
        if not path.exists():
            with path.open("xb") as f:
                f.write(content)
        print("Verified", filename)


if __name__ == "__main__":
    main()
