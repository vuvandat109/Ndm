# Nhận dạng biểu cảm khuôn mặt bằng CNN

**CNN v3 đạt 66,38% trên 7.178 ảnh test FER2013**, tăng 0,43 điểm phần trăm so với v2. [Xem báo cáo PDF](docs/Ket-qua-FER2013-v3.pdf) · [Tải báo cáo Word](docs/Ket-qua-FER2013-v3.docx)

Ứng dụng FER Lab phân loại ảnh khuôn mặt thành bảy nhãn của FER2013. Kho đã có trọng số **best.keras** nên bạn có thể chạy thử ngay sau khi cài thư viện. Không cần tải tập ảnh nếu chỉ dùng giao diện.

## Chạy trên Windows

Cài Python 3.12 x64 có Python Launcher. Chọn Code → Download ZIP, giải nén rồi nhấp đúp **start.bat**. Lần đầu cần mạng để cài thư viện. Sau khi máy chủ khởi động, mở http://127.0.0.1:8000 nếu trình duyệt chưa tự mở. Dừng bằng Ctrl+C.

Cách chạy bằng PowerShell nếu đã có Git

```powershell
git clone https://github.com/vuvandat109/Ndm.git
cd Ndm
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Trên Linux dùng Python 3.12, tạo môi trường ảo rồi chạy pip install -r requirements.txt và python app.py.

* Chọn ảnh JPG, PNG, WebP tối đa 8 MB và 16 megapixel. Với ảnh chỉ chứa khuôn mặt cắt sát như FER2013, chọn ô tương ứng trước khi tải.
* Với ảnh thông thường hoặc webcam, Haar Cascade phát hiện khuôn mặt chính diện. Nếu có nhiều mặt, chọn số khung để xem điểm. Cho phép camera khi trình duyệt hỏi. Webcam dùng localhost hoặc HTTPS.
* Xem **Kết quả test** để đọc precision, recall, F1, ma trận nhầm lẫn và đường học. Điểm Softmax trên từng ảnh chưa được hiệu chuẩn. Không dùng nhãn để kết luận tâm lý con người.
* Chỉ dùng ảnh đã được đồng ý. Máy chủ mặc định lắng nghe trên máy cá nhân, không lưu ảnh bằng mã nhận dạng. Không đưa API này lên Internet khi chưa bổ sung xác thực và giới hạn tài nguyên.

## Kết quả FER2013

Trên cùng 7.178 ảnh test FER2013, v3 dự đoán đúng 4.765 ảnh, đạt 66,38% accuracy và 62,81% Macro F1. So với v2, chênh lệch là +31 ảnh đúng, +0,43 điểm phần trăm accuracy và +0,59 điểm phần trăm Macro F1.

| Bản | Đúng / 7.178 | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| [v1](https://github.com/vuvandat109/Ndm/tree/06072b522746f43d5b4b22f2a704ccbba623b169) | 4.364 | 60,80% | 56,28% |
| [v2](https://github.com/vuvandat109/Ndm/tree/6434ae6694f6eb89cf69071124eb94a2b67a38ad) | 4.734 | 65,95% | 62,22% |
| v3 | 4.765 | 66,38% | 62,81% |

V3 sửa được 149 lỗi của v2 và dự đoán sai 118 ảnh mà v2 từng đoán đúng. Cả hai cùng đúng 4.616 ảnh và cùng sai 2.295 ảnh.

[Chỉ số](metrics.json) · [Dự đoán từng ảnh](predictions.csv) · [Đối chiếu với v2](v3/comparison.json) · [Báo cáo PDF](docs/Ket-qua-FER2013-v3.pdf) · [Báo cáo Word](docs/Ket-qua-FER2013-v3.docx)

### Chất lượng trên từng lớp

| Lớp | Số ảnh | Precision | Recall | F1 v2 | F1 v3 | Δ F1 (điểm %) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| angry | 958 | 59,42% | 60,23% | 58,85% | 59,82% | +0,97 |
| disgust | 111 | 73,77% | 40,54% | 50,00% | 52,33% | +2,33 |
| fear | 1.024 | 51,33% | 41,60% | 47,38% | 45,95% | -1,42 |
| happy | 1.774 | 85,75% | 87,82% | 86,35% | 86,77% | +0,43 |
| neutral | 1.233 | 58,64% | 69,10% | 62,92% | 63,44% | +0,52 |
| sad | 1.247 | 54,57% | 53,17% | 53,23% | 53,86% | +0,63 |
| surprise | 831 | 77,50% | 77,50% | 76,81% | 77,50% | +0,69 |

Lớp happy có F1 cao nhất (86,77%), còn fear có F1 thấp nhất (45,95%). Lỗi thường gặp nhất là dự đoán neutral cho 236 ảnh có nhãn sad. F1 tăng ở 6 trong 7 lớp. Riêng lớp fear giảm 1,42 điểm phần trăm so với v2. Precision và recall trong bảng là của v3. Các con số áp dụng cho ảnh đã cắt mặt, chưa phản ánh độ chính xác từ webcam.

![Ma trận nhầm lẫn của v3](cm.png)

## Mô hình mặc định

**45% CNN tinh chỉnh vòng 11 + 40% CNN v2 + 15% CNN v1.** Mỗi ảnh đi qua 3 mạng. Điểm của từng lớp là trung bình có trọng số của các đầu ra Softmax. Cấu hình dùng 14 lượt cho mỗi mạng, gồm ảnh gốc, bốn bản dịch một pixel và hai bản đổi tỷ lệ 94% và 106%, mỗi ảnh kèm bản lật ngang. Tệp `best.keras` chứa toàn bộ 1.424.357 tham số cần cho cấu hình này. So với v2 chạy một mạng với 10 lượt cho mỗi ảnh, v3 cần nhiều phép tính hơn. Web và lệnh đánh giá dùng chung `inference.py`.

CNN tinh chỉnh nhận ảnh xám 48 × 48. Mạng chuẩn hóa từng ảnh, sau đó dùng 9 lớp tích chập chia thành 4 khối với 24, 48, 96 và 160 kênh. Mỗi lớp tích chập đi kèm Batch Normalization và ReLU. Ba khối đầu có max pooling và Spatial Dropout. Khối cuối dùng Global Average Pooling, Dropout 25% và Softmax 7 lớp.

Từ trọng số v2, mô hình học thêm 16 vòng với AdamW, batch 128, seed 2026. Tốc độ học giảm theo cosine từ 0,0012 xuống 0,000035. Hệ số weight decay là 0,025 và mức làm mềm nhãn là 0,04. Trong tập train, 30% lượt lấy mẫu chỉ dịch theo số nguyên pixel để giữ chi tiết. Các lượt còn lại có thể xoay đến 12°, dịch đến 3 pixel và đổi tỷ lệ từ 88% đến 112%. Mỗi ảnh có xác suất lật ngang 50% và xác suất che một hình vuông cạnh 6–12 pixel là 28%.

![Quá trình tinh chỉnh](history.png)

Chương trình so sánh 19 cấu hình trên 2.695 ảnh validation. Các vòng được xét gồm vòng có accuracy cao nhất, vòng có loss thấp nhất và vòng cuối, loại các vòng trùng nhau. Mỗi vòng có ba phương án dự đoán (riêng, kết hợp với v2, kết hợp với v2 và v1) và ba số lượt xem ảnh (2, 10, 14). Giữ các cấu hình có Macro F1 trên validation ít nhất bằng v2. Ưu tiên số ảnh đúng, sau đó đến log loss thấp hơn và cuối cùng là ít lượt tính hơn. Tập test chỉ dùng để đánh giá cấu hình đã chọn. Trên validation, cấu hình được chọn dự đoán đúng 1.775/2.695 ảnh (65,86%), so với 1.750/2.695 ảnh (64,94%) của v2.

[Nhật ký 16 vòng](v3/train.csv) · [So sánh trên validation](v3/selection.json) · [Kiểm thử API](test-log.txt)

### Dữ liệu và giới hạn

Từ [FER2013 của msambare](https://www.kaggle.com/datasets/msambare/fer2013), chương trình giữ nguyên test và loại 1.767 ảnh trùng pixel khỏi train trước khi chia. Có 24.247 ảnh train, 2.695 validation và 7.178 test. Không có ảnh trùng pixel giữa các tập. Tập test chứa 7.092 ma trận pixel khác nhau. Giữ nguyên 86 bản lặp giúp so sánh cùng điều kiện với v1. Kiểm tra này không loại trừ ảnh gần giống hoặc cùng danh tính. Tập test này đã được dùng để báo cáo v1 và v2. Cần dữ liệu độc lập để xác nhận khả năng tổng quát hóa trên thiết bị mới.


## Kiểm tra bản đã tải

Để chạy giao diện, chỉ cần làm theo phần đầu. Để đối chiếu dự đoán, đặt `fer2013.zip` từ Kaggle cạnh `prepare.py`, kích hoạt môi trường Python và chạy trong thư mục Ndm.

```bash
python prepare.py
python verify_v2.py
python check.py
```

Tên `verify_v2.py` được giữ để tương thích. Lệnh này đọc phiên bản đang có trong `metrics.json`, kiểm tra cách chia dữ liệu, chạy lại mô hình đã lưu trên validation và test, rồi so sánh từng ảnh với `predictions.csv`. Không huấn luyện lại. Trên phần cứng khác, chênh lệch số học nhỏ có thể ảnh hưởng các ảnh có hai điểm gần bằng nhau.

## Tự tinh chỉnh lại

Sau khi chuẩn bị dữ liệu, chạy trong thư mục Ndm hoặc dùng [notebook Colab](FER2013.ipynb). Dùng thư mục kết quả mới để tránh ghi đè.

```bash
python get_baselines.py
python train_v3.py --out run3
python select_v3.py --out run3
python evaluate_v3.py --out run3 --dest results-v3
```

Lệnh đầu tải hai trọng số và dự đoán test v2 từ các commit cố định, sau đó kiểm tra SHA-256. Lệnh chọn mô hình chỉ đọc phần validation để xếp hạng. Nếu v2 vẫn đứng đầu, lệnh cuối dừng và giữ bản đã phát hành. Nếu có ứng viên mới, kết quả nằm trong `results-v3/`, tách biệt với các tệp của web. Khi triển khai, cần giữ cùng bộ trọng số, chỉ số, dự đoán và hai biểu đồ.

Các phiên huấn luyện có thể cho kết quả khác nhau. Môi trường đo dùng Linux, Python 3.12, TensorFlow CPU 2.22.1, Keras 3.16, OpenCV 4.12 và NumPy 2.3.5. Khi cài mới, requirements.txt giới hạn NumPy dưới 2.3 theo yêu cầu của OpenCV.

## Các phiên bản trước

[Hướng dẫn và kết quả v2](https://github.com/vuvandat109/Ndm/tree/6434ae6694f6eb89cf69071124eb94a2b67a38ad) · [Hướng dẫn bảo vệ v2](docs/Bao-ve-v2.md) · [Bản v1](https://github.com/vuvandat109/Ndm/tree/06072b522746f43d5b4b22f2a704ccbba623b169)

Báo cáo gốc và slide trong thư mục docs ghi lại thí nghiệm v1. Khi trích số liệu hiện tại, dùng báo cáo có hậu tố v3. Các chương trình train.py, evaluate.py và compare.py thuộc những lần chạy trước.

## Tham khảo

Nguyễn Thanh Tuấn, Deep Learning cơ bản, bản 2, chương 5–9. [Goodfellow et al.](https://arxiv.org/abs/1307.0414), [Barsoum et al.](https://arxiv.org/abs/1608.01041), [Pham et al.](https://arxiv.org/abs/2105.03588). Bộ dò [OpenCV Haar Cascade](https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml) lưu tại face.xml, giữ thông báo giấy phép ở đầu tệp và LICENSE-OpenCV.txt.
