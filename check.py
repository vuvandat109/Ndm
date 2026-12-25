"""Run from project directory after prepare.py and evaluate_v2.py."""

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
    all(v.shape == sample.shape for v in views(sample, "shift")),
)
run(
    "Số góc nhìn TTA",
    [len(list(views(sample, m))) for m in ["plain", "flip", "shift"]] == [1, 2, 10],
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
