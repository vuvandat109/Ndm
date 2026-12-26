"""Run from project directory after prepare.py with the matching model and metrics."""

import base64
import json, cv2, numpy as np, time
from fastapi.testclient import TestClient
from app import app, cascade, names

c = TestClient(app)


def req(a, mode=False):
    return c.post(
        "/predict",
        params={"cropped": mode},
        files={
            "file": ("image.png", cv2.imencode(".png", a)[1].tobytes(), "image/png")
        },
    )


d = dict(np.load("data.npz"))
x = d["x"][..., 0]
a = np.zeros((160, 160), np.uint8)


def run(name, ok):
    assert ok, name
    print("PASS", name)


run("Trang chính", c.get("/").status_code == 200)
run("Không có mặt", not req(a).json()["faces"])
run(
    "Tệp sai định dạng",
    c.post("/predict", files={"file": ("bad.jpg", b"bad")}).status_code == 400,
)
run("Thiếu tệp", c.post("/predict").status_code == 422)
run(
    "Vượt dung lượng",
    c.post("/predict", files={"file": ("x", b"0" * 8000001)}).status_code == 413,
)
run("Chặn truy cập biểu đồ khác", c.get("/chart/secret").status_code == 404)
run("Ảnh ma trận", c.get("/chart/cm").status_code == 200)
r = c.get("/metrics").json()
run("Số mẫu test", sum(map(sum, r["cm"])) == len(d["te"]) == r["total"])
p = req(x[0], True).json()["faces"][0]
run("Tổng điểm Softmax", len(p["scores"]) == 7 and abs(sum(p["scores"]) - 1) < 1e-5)
run("Thứ tự nhãn", names[np.argmax(p["scores"])] == p["label"])
import csv

with open("predictions.csv") as f:
    saved = next(csv.DictReader(f))
run(
    "Điểm web khớp dự đoán offline",
    np.allclose([float(saved[n]) for n in names], p["scores"], atol=1e-5),
)
for im in x[:100]:
    pic = cv2.copyMakeBorder(
        cv2.resize(im, (180, 180)), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=160
    )
    double = np.hstack([pic, pic])
    if len(req(pic).json()["faces"]) == 1 and len(req(double).json()["faces"]) == 2:
        break
run("Một mặt mẫu", len(req(pic).json()["faces"]) == 1)
run("Hai mặt mẫu ghép", len(req(double).json()["faces"]) == 2)
times = [req(pic).json()["ms"] for i in range(30)]
print("30 requests, server median / p95 ms:", np.percentile(times, [50, 95]))
from inference import views

sample = x[:3, ..., None]
run(
    "TTA giữ nguyên kích thước",
    all(v.shape == sample.shape for v in views(sample, "scale")),
)
run(
    "Số góc nhìn TTA",
    [len(list(views(sample, m))) for m in ["plain", "flip", "shift", "scale"]]
    == [1, 2, 10, 14],
)
with open("predictions.csv") as f:
    saved_rows = list(csv.DictReader(f))
run(
    "Đường dẫn và nhãn test",
    [(r["path"], r["true"]) for r in saved_rows]
    == [(d["paths"][i], names[d["y"][i]]) for i in d["te"]],
)
run("Kết quả tổng hợp", sum(a["true"] == a["pred"] for a in saved_rows) == r["correct"])
run(
    "API khớp mẫu thuộc cả 7 lớp",
    all(
        np.allclose(
            req(x[i], True).json()["faces"][0]["scores"],
            [float(saved_rows[j][n]) for n in names],
            atol=2e-5,
        )
        for j, i in [
            (j, d["te"][j])
            for j in [int(np.flatnonzero(d["y"][d["te"]] == k)[0]) for k in range(7)]
        ]
    ),
)

run(
    "Đúng số lượt suy diễn theo cấu hình",
    len(list(views(sample, r["best"]["tta"]))) == r["best"]["views"],
)
run("Biểu đồ quá trình học", c.get("/chart/history").status_code == 200)
run(
    "Accuracy khớp số dự đoán đúng",
    abs(r["report"]["accuracy"] - r["correct"] / r["total"]) < 1e-10,
)
run(
    "Macro F1 khớp trung bình bảy lớp",
    abs(
        r["report"]["macro avg"]["f1-score"]
        - np.mean([r["report"][name]["f1-score"] for name in names])
    )
    < 1e-10,
)
if r["version"] == 4:
    from app import predictor, root
    from get_encoders import ensure
    from compare import read
    from sklearn.metrics import confusion_matrix, f1_score
    import hashlib

    cfg = r["best"]
    keys, y, pred = read("predictions.csv")
    run(
        "Ma trận nhầm lẫn khớp toàn bộ ảnh test",
        np.array_equal(confusion_matrix(y, pred), r["cm"]),
    )
    run(
        "Macro F1 tính lại từ từng ảnh",
        abs(f1_score(y, pred, average="macro") - r["report"]["macro avg"]["f1-score"])
        < 1e-10,
    )
    run(
        "Tất cả tệp ONNX đúng phiên bản",
        all(ensure(name, False).is_file() for name in cfg["encoders"]),
    )
    ref = json.loads((root / "v4/selection.json").read_text())["best"]
    run(
        "Cấu hình triển khai khớp validation",
        all(cfg[k] == value for k, value in ref.items()),
    )
    run(
        "Trọng số v3 không đổi",
        hashlib.sha256((root / "best.keras").read_bytes()).hexdigest()
        == "aa4ea0299f29c5727456097900d201eb8165133ca88d20b0308dc3dfdae6c4bc",
    )
    batch = x[d["te"][::499], ..., None]
    actual = predictor(batch)
    expected = np.array([[float(row[n]) for n in names] for row in saved_rows[::499]])
    run(
        "Dự đoán theo lô khớp kết quả từng ảnh",
        np.allclose(actual, expected, atol=2e-5),
    )


def webcam_test(frame):
    """Check the fast detector separately from the expression request."""
    files = {
        "file": ("frame.jpg", cv2.imencode(".jpg", frame)[1].tobytes(), "image/jpeg")
    }
    boxes = c.post("/webcam/detect?sample=false", files=files).json()
    if not boxes["boxes"]:
        return False
    run("Webcam chỉ dò mặt", boxes["batch"] is None)
    detection = c.post("/webcam/detect", files=files).json()
    batch = base64.b64decode(detection["batch"])
    run(
        "Mỗi mặt webcam có 48 × 48 điểm ảnh",
        len(batch) == len(detection["boxes"]) * 48 * 48,
    )
    scores = c.post("/webcam/scores", files={"file": ("batch.bin", batch)}).json()[
        "scores"
    ]
    crop = np.frombuffer(batch, dtype=np.uint8).reshape(-1, 48, 48)[0]
    run(
        "Webcam và ảnh cắt cho cùng điểm",
        np.allclose(scores[0], req(crop, True).json()["faces"][0]["scores"], atol=2e-5),
    )
    for size in (0, 100, 13 * 48 * 48):
        run(
            "Chặn dữ liệu webcam sai kích thước",
            c.post(
                "/webcam/scores", files={"file": ("batch.bin", bytes(size))}
            ).status_code
            == 400,
        )
    empty = c.post(
        "/webcam/detect",
        files={"file": ("blank.jpg", cv2.imencode(".jpg", a)[1].tobytes())},
    ).json()
    run(
        "Webcam không tự gán nhãn khi khung trống",
        not empty["boxes"] and empty["batch"] is None,
    )

    return True


# Reuse FER2013 examples, without assuming the two detectors accept the same photo.
for image in x[:100]:
    frame = cv2.copyMakeBorder(
        cv2.resize(image, (180, 180)), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=160
    )
    if webcam_test(frame):
        break
else:
    raise AssertionError("Không tìm được khuôn mặt mẫu cho webcam")
