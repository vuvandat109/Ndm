from pathlib import Path
import os, time, io, threading, json

os.environ.update(
    TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2"
)
import cv2, numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import FileResponse
from tensorflow import keras
from prepare import names
from fusion import Predictor

root = Path(__file__).parent
app = FastAPI(title="FER Lab")
model = keras.models.load_model(root / "best.keras", compile=False)
cascade = cv2.CascadeClassifier(str(root / "face.xml"))
assert not cascade.empty()
summary = json.loads((root / "metrics.json").read_text())
config = summary["best"]
mode = config.get("tta", "flip" if config["flip"] else "plain")
assert (
    summary["classes"] == names and config["params"] == model.count_params()
), "Mismatched model and metrics"
predictor = Predictor(model, config)
lock = threading.Lock()
cv2.setNumThreads(2)


@app.get("/")
def home():
    return FileResponse(root / "index.html")


@app.get("/metrics")
def metrics():
    return summary


@app.post("/predict")
def predict(file: UploadFile = File(...), cropped: bool = False):
    start = time.monotonic()
    b = file.file.read(8_000_001)
    if len(b) > 8_000_000:
        raise HTTPException(413, "Tệp vượt 8 MB")
    try:
        with Image.open(io.BytesIO(b)) as im:
            if im.width * im.height > 16000000 or im.format not in [
                "JPEG",
                "PNG",
                "WEBP",
            ]:
                raise ValueError()
            gray = ImageOps.exif_transpose(im).convert("L")
            gray.thumbnail((1280, 1280))
            a = np.array(gray)
    except (ValueError, OSError, Image.DecompressionBombError, UnidentifiedImageError):
        raise HTTPException(
            400, "Cần ảnh JPG, PNG hoặc WebP hợp lệ, tối đa 16 megapixel"
        )
    h, w = a.shape
    with lock:
        boxes = (
            [(0, 0, w, h)]
            if cropped
            else cascade.detectMultiScale(cv2.equalizeHist(a), 1.1, 5, minSize=(40, 40))
        )
        faces = []
        if len(boxes):
            batch = np.stack(
                [
                    cv2.resize(
                        a[y : y + j, x : x + i], (48, 48), interpolation=cv2.INTER_AREA
                    )
                    for x, y, i, j in boxes
                ]
            )
            scores = predictor(batch[..., None])
            for rect, row in zip(boxes, scores):
                faces.append(
                    dict(
                        box=list(map(int, rect)),
                        scores=row.tolist(),
                        label=names[row.argmax()],
                    )
                )
    return dict(
        width=w, height=h, faces=faces, ms=round((time.monotonic() - start) * 1000, 1)
    )


@app.get("/chart/{name}")
def chart(name: str):
    if name not in ["cm", "history"]:
        raise HTTPException(404)
    return FileResponse(root / (name + ".png"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
