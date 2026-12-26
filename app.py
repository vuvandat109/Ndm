from pathlib import Path
import base64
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


def read_image(file, *, webcam=False):
    b = file.file.read(8_000_001)
    if len(b) > 8_000_000:
        raise HTTPException(413, "Tệp vượt 8 MB")
    try:
        with Image.open(io.BytesIO(b)) as im:
            if webcam and (im.format != "JPEG" or max(im.size) > 480):
                raise HTTPException(400, "Khung webcam phải là JPEG tối đa 480 px")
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
    return a


def face_batch(a, boxes):
    return np.stack(
        [
            cv2.resize(a[y : y + h, x : x + w], (48, 48), interpolation=cv2.INTER_AREA)
            for x, y, w, h in boxes
        ]
    )[..., None]


# The webcam detector never waits for TensorFlow or the ONNX encoders.
camera_lock = threading.Lock()
camera_detector = cv2.CascadeClassifier(
    str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml")
)
camera_fallback = cv2.CascadeClassifier(str(root / "face.xml"))
camera_contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
MAX_CAMERA_FACES = 12


@app.post("/webcam/detect")
def detect_camera(file: UploadFile = File(...), sample: bool = True):
    start = time.monotonic()
    a = read_image(file, webcam=True)
    h, w = a.shape
    with camera_lock:
        boxes = ()
        if not camera_detector.empty():
            boxes = camera_detector.detectMultiScale(
                camera_contrast.apply(a), 1.10, 4, minSize=(26, 26)
            )
        if not len(boxes):
            boxes = camera_fallback.detectMultiScale(
                cv2.equalizeHist(a), 1.1, 5, minSize=(28, 28)
            )
    boxes = sorted(boxes, key=lambda b: int(b[2]) * int(b[3]), reverse=True)[
        :MAX_CAMERA_FACES
    ]
    # Return only tiny grayscale crops when the browser is ready for inference.
    # No server-side session, frame cache or queue of old frames.
    batch = (
        base64.b64encode(face_batch(a, boxes)).decode("ascii")
        if boxes and sample
        else None
    )
    return dict(
        width=w,
        height=h,
        boxes=[list(map(int, b)) for b in boxes],
        batch=batch,
        ms=round((time.monotonic() - start) * 1000, 1),
    )


@app.post("/webcam/scores")
def camera_scores(file: UploadFile = File(...)):
    start = time.monotonic()
    pixels = 48 * 48
    data = file.file.read(MAX_CAMERA_FACES * pixels + 1)
    if not data or len(data) % pixels:
        raise HTTPException(400, "Dữ liệu khuôn mặt không hợp lệ")
    batch = np.frombuffer(data, dtype=np.uint8).reshape(-1, 48, 48, 1)
    with lock:
        scores = predictor(batch)
    return dict(scores=scores.tolist(), ms=round((time.monotonic() - start) * 1000, 1))


@app.post("/predict")
def predict(file: UploadFile = File(...), cropped: bool = False):
    start = time.monotonic()
    a = read_image(file)
    h, w = a.shape
    with lock:
        boxes = (
            [(0, 0, w, h)]
            if cropped
            else cascade.detectMultiScale(cv2.equalizeHist(a), 1.1, 5, minSize=(40, 40))
        )
        faces = []
        if len(boxes):
            scores = predictor(face_batch(a, boxes))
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
