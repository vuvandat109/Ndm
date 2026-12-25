# Nhận dạng biểu cảm khuôn mặt bằng CNN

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

## CNN v2 trên FER2013

Cả hai phiên bản dự đoán trên cùng 7.178 ảnh test đã cắt mặt. Đối chiếu từng đường dẫn và nhãn trong hai tệp dự đoán giúp xác định các lỗi đã sửa và lỗi mới. Đây là kết quả của bộ phân loại, chưa đo độ chính xác khi dùng camera thật.

| Phiên bản | Ảnh đúng | Accuracy | Macro F1 |
|---|---:|---:|---:|
| [v1 · EXP3](https://github.com/vuvandat109/Ndm/tree/06072b522746f43d5b4b22f2a704ccbba623b169) | 4.364 | 60,80% | 56,28% |
| **v2** | 4.734 | 65,95% | 62,22% |
| Chênh lệch | +370 | +5,15 điểm % | +5,94 điểm % |

Bản mới sửa được 826 dự đoán sai của bản cũ, đồng thời làm sai 456 ảnh trước đây đúng. Hai bản cùng sai 1.988 ảnh.

| Lớp | F1 cũ | F1 mới | Precision mới | Recall mới | Số ảnh |
|---|---:|---:|---:|---:|---:|
| angry | 53,04% | 58,85% | 58,73% | 58,98% | 958 |
| disgust | 41,12% | 50,00% | 67,69% | 39,64% | 111 |
| fear | 35,71% | 47,38% | 50,61% | 44,53% | 1024 |
| happy | 83,71% | 86,35% | 85,72% | 86,98% | 1774 |
| neutral | 57,89% | 62,92% | 57,76% | 69,10% | 1233 |
| sad | 49,48% | 53,23% | 55,48% | 51,16% | 1247 |
| surprise | 73,00% | 76,81% | 77,09% | 76,53% | 831 |

![Ma trận nhầm lẫn của CNN v2](cm.png)

### Kiến trúc và cách chọn mô hình

Ảnh xám 48 × 48 đi qua LayerNormalization theo từng ảnh. Mạng gồm 9 lớp tích chập trong 4 khối với 24, 48, 96 và 160 kênh. Lớp đầu dùng bộ lọc 5 × 5 bước 2. Các lớp còn lại dùng 3 × 3, theo sau mỗi phép tích chập là Batch Normalization và ReLU. Ba khối đầu dùng max pooling và Spatial Dropout. Global Average Pooling tạo vector 160 chiều trước Dropout 25% và Softmax 7 lớp. Tổng cộng 617.023 tham số.

Giai đoạn đầu huấn luyện 36 vòng bằng AdamW, batch 128, seed 42, tăng dần tốc độ học rồi giảm theo cosine. Trong quá trình huấn luyện, chỉ ảnh train được lật, xoay tối đa 12°, dịch tối đa 2,5 pixel, thay đổi tỷ lệ và che ngẫu nhiên vùng 8 × 8. Giai đoạn hai khởi tạo từ vòng có validation loss thấp nhất ở giai đoạn đầu. Mô hình học thêm 28 vòng với seed 109, AdamW mới, learning rate giảm từ 0,0008 xuống 0,00002, giới hạn xoay còn 9° và xác suất che giảm từ 25% xuống 15%. Các thay đổi được áp dụng cùng nhau nên không thể quy mức cải thiện cho riêng một kỹ thuật.

Mã đánh giá chọn giữa vòng có validation accuracy cao nhất và vòng có validation loss thấp nhất ở mỗi giai đoạn. Với từng vòng khác nhau, chương trình so sánh ảnh gốc, hai hướng và mười biến thể. Ưu tiên accuracy trên validation, sau đó Macro F1, cuối cùng là số lượt ít hơn. **Cấu hình được chọn là vòng 23 của giai đoạn tinh chỉnh, 10 lượt mỗi ảnh** (ảnh gốc và ảnh dịch một pixel theo bốn hướng, mỗi ảnh kèm bản lật ngang), đạt 64,94% trên 2.695 ảnh validation. Ứng dụng và chương trình đánh giá dùng chung inference.py. Chỉ cần tải best.keras kèm mã nguồn, không cần tải checkpoint trung gian.

![Đồ thị huấn luyện CNN v2](history.png)

[Chỉ số](metrics.json) · [Dự đoán từng ảnh](predictions.csv) · [Đối chiếu v1 và v2](v2/comparison.json) · [Giai đoạn đầu](v2/train.csv) · [Tinh chỉnh](fine/train.csv) · [Kiểm thử](test-log.txt)

### Dữ liệu và giới hạn

Từ [FER2013 của msambare](https://www.kaggle.com/datasets/msambare/fer2013), chương trình giữ nguyên test và loại 1.767 ảnh trùng pixel khỏi train trước khi chia. Có 24.247 ảnh train, 2.695 validation và 7.178 test. Không có ảnh trùng pixel giữa các tập. Tập test chứa 7.092 ma trận pixel khác nhau. Giữ nguyên 86 bản lặp giúp so sánh cùng điều kiện với v1. Kiểm tra này không loại trừ ảnh gần giống hoặc cùng danh tính. Tập test này đã được dùng để báo cáo v1. Cần dữ liệu độc lập để xác nhận khả năng tổng quát hóa trên thiết bị mới.

## Kiểm tra trọng số đã lưu mà không huấn luyện lại

Nếu chỉ muốn xem kết quả có sẵn, mở **Kết quả test** trên web. Để tự kiểm tra bằng dữ liệu, dùng bản tải mới của kho, cài thư viện và đặt tệp `fer2013.zip` từ Kaggle cạnh `prepare.py`. Chạy trong thư mục Ndm với môi trường Python đã kích hoạt.

```bash
python prepare.py
python verify_v2.py
```

Nếu đã có `data.npz` và `split.csv` từ bước chuẩn bị, chỉ chạy lệnh thứ hai. Chương trình kiểm tra cách chia dữ liệu, sau đó chạy `best.keras` với cấu hình đã chọn trong `metrics.json`. Kết quả dự kiến là **1.750/2.695** ảnh validation và **4.734/7.178** ảnh test đúng. Chương trình đối chiếu cả ma trận nhầm lẫn, nhãn dự đoán và điểm của bảy lớp trên từng ảnh test với `predictions.csv`.

Lệnh kiểm tra không cập nhật trọng số hay chọn lại cấu hình. Nếu có sai khác, hãy kiểm tra phiên bản dữ liệu, mã nguồn và thư viện trước khi so sánh. Sai số số học nhỏ giữa CPU và GPU có thể làm thay đổi dự đoán khi hai lớp có điểm rất gần nhau.

## Tái lập kết quả

Dùng bản sao mới để không ghi đè sản phẩm đã huấn luyện. Đặt fer2013.zip cạnh prepare.py hoặc để mã tự tải. Sau khi cài thư viện và kích hoạt môi trường ảo, chạy lần lượt

```bash
python prepare.py
python audit_split.py
python train_v2.py --epochs 36
python train_v2.py --epochs 28 --seed 109 --fine-tune v2/loss.keras --out fine
python evaluate_v2.py --fine fine
python check.py
```

[Notebook Colab](FER2013.ipynb) cung cấp cùng quy trình. Để chỉ chọn trên validation, dùng `python evaluate_v2.py --fine fine --validation-only`. Để tính lại bảng so sánh, lưu [dự đoán v1](https://raw.githubusercontent.com/vuvandat109/Ndm/06072b522746f43d5b4b22f2a704ccbba623b169/predictions.csv) thành predictions-v1.csv rồi chạy `python compare.py predictions-v1.csv`. Kết quả có thể thay đổi theo thiết bị và phiên bản thư viện. Không trộn tệp best.keras và metrics.json giữa hai lần chạy.

Môi trường thực nghiệm dùng Python 3.12, TensorFlow CPU 2.22.1, Keras 3.16 và OpenCV 4.12 trên Linux. Phiên chạy có sẵn NumPy 2.3.5, requirements.txt giới hạn dưới 2.3 theo phụ thuộc OpenCV. Windows và webcam vật lý cần kiểm thử riêng.

## Tài liệu

[Hướng dẫn bảo vệ v2](docs/Bao-ve-v2.md). Báo cáo Word, PDF, slide và kịch bản ban đầu trong docs ghi lại kết quả **v1**. Các tệp train.py, evaluate.py và exp*.csv thuộc v1. Dùng các lệnh v2 ở trên khi huấn luyện mới.

## Tham khảo

Nguyễn Thanh Tuấn, Deep Learning cơ bản, bản 2, chương 5–9. [Goodfellow et al.](https://arxiv.org/abs/1307.0414), [Barsoum et al.](https://arxiv.org/abs/1608.01041), [Pham et al.](https://arxiv.org/abs/2105.03588). Bộ dò [OpenCV Haar Cascade](https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml) lưu tại face.xml, giữ thông báo giấy phép ở đầu tệp và LICENSE-OpenCV.txt.
