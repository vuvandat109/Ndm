# Nhận dạng biểu cảm khuôn mặt bằng CNN

**CNN v4 dự đoán đúng 5.113/7.178 ảnh test FER2013 (71,23%), đạt mục tiêu 70%.** So với v3, số ảnh đúng tăng 348, tương ứng +4,85 điểm phần trăm. Macro F1 đạt 68,72%.

[Báo cáo PDF](docs/Ket-qua-FER2013-v4.pdf) · [Báo cáo Word](docs/Ket-qua-FER2013-v4.docx) · [Chỉ số](metrics.json) · [Dự đoán từng ảnh](predictions.csv) · [So sánh với v3](v4/comparison.json) · [Thử nghiệm trên validation](v4/selection.json) · [Kiểm thử ứng dụng](test-log.txt)

| Bản | Đúng / 7.178 | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| [v1](https://github.com/vuvandat109/Ndm/tree/06072b522746f43d5b4b22f2a704ccbba623b169) | 4.364 | 60,80% | 56,28% |
| [v2](https://github.com/vuvandat109/Ndm/tree/6434ae6694f6eb89cf69071124eb94a2b67a38ad) | 4.734 | 65,95% | 62,22% |
| [v3](https://github.com/vuvandat109/Ndm/tree/43457e05c3d0e601c0d2d5276856b9864d2208c9) | 4.765 | 66,38% | 62,81% |
| **v4** | **5.113** | **71,23%** | **68,72%** |

V4 sửa được 641 lỗi của v3, đồng thời đoán sai 293 ảnh mà v3 từng đoán đúng. Hai phiên bản cùng đúng 4.472 ảnh và cùng sai 1.772 ảnh.

Đây là kết quả của **tổ hợp CNN có dùng trọng số học trước bên ngoài FER2013**. Các phiên bản cũ chỉ dùng dữ liệu của dự án. Độ chính xác trên ảnh cắt sẵn trong tập test chưa phản ánh độ chính xác khi dùng webcam.

## Chạy trên Windows

Cài Python 3.12 x64 có Python Launcher. Chọn Code → Download ZIP, giải nén rồi nhấp đúp **start.bat**. Lần đầu cần kết nối mạng để cài thư viện và tải hai mô hình ONNX (khoảng 24 MB). Ứng dụng kiểm tra SHA-256 trước khi sử dụng. Sau khi máy chủ khởi động, mở http://127.0.0.1:8000 nếu trình duyệt chưa tự mở. Dừng bằng Ctrl+C.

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
* Với webcam, khung xuất hiện ngay sau bước dò mặt. Trình duyệt lấy khung hình mới nhất khoảng mỗi 80 ms nếu máy xử lý kịp. Bộ dò dùng tăng tương phản cục bộ và một bộ dò dự phòng khi chưa thấy mặt, hiển thị tối đa 12 khuôn mặt. Độ trễ “Dò” chỉ tính thời gian xử lý ở máy chủ. FPS (AI) là tốc độ cập nhật điểm biểu cảm.
* Hai yêu cầu dò mặt và phân loại chạy độc lập. Chỉ khi mô hình rảnh, máy chủ mới trả kèm các ảnh xám 48 × 48 để trình duyệt gửi lại theo lô. Mô hình V4 và cách tính điểm giữ nguyên. Khung theo vị trí có thể đổi thứ tự khi hai mặt đi ngang nhau. Ánh sáng yếu, góc nghiêng hoặc khuôn mặt quá nhỏ vẫn có thể khiến bộ dò bỏ sót.
* Xem **Kết quả test** để đọc precision, recall, F1, ma trận nhầm lẫn và đường học. Điểm tổng hợp trên từng ảnh chưa được hiệu chuẩn. Không dùng nhãn để kết luận tâm lý con người.
* Chỉ dùng ảnh đã được đồng ý. Máy chủ mặc định lắng nghe trên máy cá nhân, không lưu ảnh bằng mã nhận dạng. Không đưa API này lên Internet khi chưa bổ sung xác thực và giới hạn tài nguyên.

## Kết quả theo lớp

| Lớp | Số ảnh | Precision | Recall | F1 v3 | F1 v4 | Δ F1 (điểm %) |
|---|---:|---:|---:|---:|---:|---:|
| angry | 958 | 63,78% | 64,51% | 59,82% | 64,14% | +4,32 |
| disgust | 111 | 75,00% | 56,76% | 52,33% | 64,62% | +12,29 |
| fear | 1.024 | 56,55% | 45,12% | 45,95% | 50,19% | +4,24 |
| happy | 1.774 | 89,22% | 90,02% | 86,77% | 89,62% | +2,85 |
| neutral | 1.233 | 66,99% | 72,75% | 63,44% | 69,75% | +6,31 |
| sad | 1.247 | 59,84% | 64,88% | 53,86% | 62,25% | +8,40 |
| surprise | 831 | 80,65% | 80,26% | 77,50% | 80,46% | +2,96 |

Precision và recall thuộc bản v4. Lớp có F1 thấp nhất là fear (50,19%). Lỗi thường gặp nhất là 237 ảnh fear bị dự đoán thành sad. Ma trận có nhãn thật theo hàng và nhãn dự đoán theo cột.

![Ma trận nhầm lẫn](cm.png)

## Cách dự đoán của v4

1. **Nhánh CNN của dự án** chiếm 35%. Nhánh này dùng toàn bộ đầu ra v3. Tệp `best.keras` giữ nguyên ba CNN của v3, mỗi CNN dùng 14 biến thể của ảnh. Mô hình phụ `v4/detail.keras` là ứng viên dùng khi so sánh trên validation, không tham gia dự đoán cuối cùng.
2. **Nhánh học chuyển giao** chiếm 65%, dùng ảnh gốc và ảnh lật ngang. MobileFaceNet và EfficientNet-B0 giữ nguyên trọng số. Với mỗi ảnh xám, chương trình tạo ba kênh, đổi kích thước về 112 × 112 và 224 × 224 rồi chuẩn hóa theo từng mạng. Hai véc-tơ đặc trưng 512 và 1.280 chiều được chuẩn hóa L2 riêng. Ghép thêm 18 đầu ra thô chia cho 40 để thu được 1.810 đầu vào cho bộ phân loại 7 lớp. Các tệp được chọn gồm `mlp42.npz`, `mlp2026.npz`.
3. **Kết hợp** bằng trung bình có trọng số của log xác suất rồi chuẩn hóa bằng Softmax. Chọn nhãn có điểm cao nhất. Ứng dụng và mã đánh giá dùng chung [fusion.py](fusion.py).

### Huấn luyện và chọn mô hình

Chỉ dùng train để học bộ phân loại. Thử hồi quy logistic với C bằng 0,2, 1 và 8. Huấn luyện thêm hai mạng có một tầng ẩn ReLU 128 nút và đường nối trực tiếp tới đầu ra, dùng AdamW trong 20 vòng, seed 42 và 2026. Giữ vòng có log loss validation thấp nhất, tương ứng vòng 20 cho seed 42 và vòng 15 cho seed 2026. Một phép thử logistic chạm giới hạn 250 lần lặp. Cấu hình cuối chỉ dùng hai mạng ReLU cho phần phân loại của nhánh chuyển giao. Đồ thị bên dưới mô tả một lần huấn luyện bộ phân loại, còn điểm tổng hợp lấy từ cấu hình đã chọn.

![Bộ phân loại thử nghiệm](history.png)

[Nhật ký seed 42](v4/train42.csv) · [Nhật ký seed 2026](v4/train2026.csv) · [CNN 10 lớp](v4/detail.csv)

So sánh 160 cấu hình kết hợp trên 2.695 ảnh validation. Chỉ xét cấu hình có nhiều ảnh đúng hơn v3 và Macro F1 ít nhất bằng v3. Trong nhóm cách điểm cao nhất tối đa 3 ảnh, chọn log loss thấp nhất. Cấu hình được chọn đúng 1.936/2.695 ảnh (71,84%) so với 1.775 ảnh của v3. Chương trình đánh giá trên test sau khi chốt cấu hình. Để tránh chạy lại nhánh v3, chương trình dùng các xác suất đã lưu của v3 sau khi đối chiếu mã SHA-256, tên ảnh và thứ tự nhãn.

### Dữ liệu và giới hạn

Từ [FER2013 của msambare](https://www.kaggle.com/datasets/msambare/fer2013), chương trình giữ nguyên test và loại 1.767 ảnh trùng pixel khỏi train trước khi chia. Có 24.247 ảnh train, 2.695 validation và 7.178 test. Không có ảnh trùng pixel giữa các tập. Tập test chứa 7.092 ma trận pixel khác nhau. Giữ nguyên 86 bản lặp giúp so sánh cùng điều kiện với v1. Kiểm tra này không loại trừ ảnh gần giống hoặc cùng danh tính. Tập test này đã được dùng để báo cáo các phiên bản trước. Cần dữ liệu độc lập để xác nhận khả năng tổng quát hóa trên thiết bị mới.


Không có dữ liệu gốc của giai đoạn tiền huấn luyện bên ngoài để đối chiếu từng ảnh với FER2013. Kiểm tra trùng lặp ở trên chỉ áp dụng cho ba tập của dự án.

### Nguồn trọng số

Tải từ [HSE-asavchenko/face-emotion-recognition](https://github.com/HSE-asavchenko/face-emotion-recognition/tree/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/onnx) qua [get_encoders.py](get_encoders.py). Hai tệp `mbf_va_mtl.onnx` và `enet_b0_8_best_afew.onnx` được lưu cục bộ. Xem [HSEmotion](https://github.com/av-savchenko/hsemotion-onnx) và điều khoản của tác giả trước khi sử dụng lại. Ảnh của người dùng được xử lý trên máy cá nhân.

## Kiểm tra kết quả và huấn luyện lại
 
Để kiểm tra nhanh, chạy `python verify_results.py`. Lệnh dùng thư viện chuẩn Python để tính lại accuracy và Macro F1 từ từng dòng CSV, kiểm tra nhãn và đối chiếu ma trận nhầm lẫn. Lệnh này không tải dữ liệu và không chạy lại mô hình.

Trên Python 3.12, cài thư viện từ `requirements.txt` rồi đặt `fer2013.zip` cạnh `prepare.py`. Có thể dùng [notebook Colab](FER2013.ipynb).

```bash
python get_encoders.py
python prepare.py
python verify_v2.py
python check.py
```

Tên `verify_v2.py` được giữ để tương thích. Lệnh chạy lại tất cả các nhánh trên validation và test, đối chiếu dự đoán từng ảnh với tệp CSV. Khác biệt nhỏ do phần cứng có thể ảnh hưởng ảnh có hai điểm sát nhau.

Để học lại phần phân loại với các CNN cố định, dùng các thư mục kết quả mới.

```bash
python train_v4.py --out run4
python get_baselines.py --v3
python evaluate_v4.py --out run4 --dest results-v4
```

Lệnh cuối dùng lại dự đoán của nhánh v3 từ commit cố định sau khi kiểm tra SHA-256, thứ tự ảnh và nhãn. Các nhánh mới chạy trên cả 7.178 ảnh test. Kết quả mới nằm trong `results-v4/`, các tệp phân loại trong `run4/`. Không ghi đè phiên bản đang chạy. Muốn huấn luyện riêng CNN phụ, chạy `python train_detail.py` rồi dùng `detail-run/detail.keras` trong thư mục cache mới với tùy chọn `--cache detail-run`.

## Phiên bản trước

[Toàn bộ mã và hướng dẫn v3](https://github.com/vuvandat109/Ndm/tree/43457e05c3d0e601c0d2d5276856b9864d2208c9) · [Báo cáo v3](docs/Ket-qua-FER2013-v3.pdf) · [Hướng dẫn bảo vệ v2](docs/Bao-ve-v2.md)

Báo cáo và slide cũ ghi lại các lần huấn luyện trước. Số liệu v4 nằm trong bảng trên và các tệp kết quả ở đầu trang.

## Tham khảo

Nguyễn Thanh Tuấn, Deep Learning cơ bản, bản 2, chương 5–9. [Goodfellow et al.](https://arxiv.org/abs/1307.0414), [Barsoum et al.](https://arxiv.org/abs/1608.01041), [Pham et al.](https://arxiv.org/abs/2105.03588). Bộ dò [OpenCV Haar Cascade](https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml) lưu tại face.xml, giữ thông báo giấy phép ở đầu tệp và LICENSE-OpenCV.txt.
