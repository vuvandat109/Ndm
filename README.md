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

## Kết quả thực nghiệm

| Cấu hình | Validation gốc | Validation có lật ngang |
|---|---:|---:|
| EXP1 · CNN ba lớp tích chập | 52,73% | 53,62% |
| EXP2 · CNN bốn lớp, tăng cường dữ liệu | 58,96% | 59,85% |
| EXP3 · Tinh chỉnh EXP2, trọng số lớp | 59,78% | 59,96% |

Chọn EXP3 vòng 4, lấy trung bình điểm ảnh gốc và ảnh lật. Test gồm 7.178 ảnh đã cắt mặt, dự đoán đúng 4.364 ảnh, **accuracy 60,80%**, **macro F1 56,28%**. Mục tiêu 65% chưa đạt. Lớp Happy đạt F1 83,71%, Fear 35,71%. Có 258 ảnh Fear bị dự đoán thành Sad. Các số này không đo chất lượng phát hiện mặt trên webcam.

![Ma trận nhầm lẫn](cm.png)

[Đọc báo cáo](docs/Bao-cao-CNN-FER2013.pdf) · [Bản Word](docs/Bao-cao-CNN-FER2013.docx) · [Số liệu](metrics.json) · [Nhật ký kiểm thử](test-log.txt)

## Huấn luyện lại

Dùng một bản sao mới vì lệnh huấn luyện và đánh giá sẽ ghi lại các tệp kết quả. Tải [FER2013 của msambare](https://www.kaggle.com/datasets/msambare/fer2013) dưới dạng ZIP có train và test. Đặt tên fer2013.zip cạnh prepare.py hoặc để chương trình tự tải qua API công khai. Dùng Python của môi trường ảo.

```bash
python prepare.py
python train.py 1 12
python train.py 2 25
python train.py 3 8
python evaluate.py
python check.py
```

Có thể mở [notebook](FER2013.ipynb) trên Colab. Kết quả có thể dao động theo GPU và phiên bản thư viện.

| Tệp | Chức năng |
|---|---|
| prepare.py, stats.json | Băm pixel, bỏ 1.767 bản trùng khỏi train, phân tầng seed 42. Còn 24.247 train, 2.695 validation. Giữ nguyên test |
| split.csv, excluded.txt | Đường dẫn ảnh cho từng tập và danh sách loại. Không chứa ảnh |
| train.py, exp1.csv … exp3.csv | Adam, batch 128, lưu vòng có accuracy validation cao nhất. Chỉ số epoch trong CSV bắt đầu ở 0 |
| evaluate.py | Chọn cấu hình trên validation, đánh giá test, tạo biểu đồ, metrics.json và best.keras |
| predictions.csv | Tên tệp, nhãn gốc, dự đoán và bảy điểm theo thứ tự angry, disgust, fear, happy, neutral, sad, surprise |
| app.py, index.html | FastAPI và giao diện trình duyệt. POST /predict nhận tệp file, thêm ?cropped=true nếu đã cắt mặt |
| check.py | 13 kiểm tra chức năng cần data.npz từ prepare.py. Không đánh giá toàn bộ bộ dò mặt |

Thử nghiệm gốc dùng Python 3.12, TensorFlow CPU 2.22.1, Keras 3.16, OpenCV 4.12 trên Linux. requirements.txt giới hạn NumPy dưới 2.3 theo phụ thuộc OpenCV. Phiên chạy gốc dùng NumPy 2.3.5 có sẵn. Windows và webcam vật lý cần kiểm thử riêng.

## Tham khảo

Nguyễn Thanh Tuấn, Deep Learning cơ bản, bản 2, chương 5–9. [Goodfellow et al.](https://arxiv.org/abs/1307.0414), [Barsoum et al.](https://arxiv.org/abs/1608.01041), [Pham et al.](https://arxiv.org/abs/2105.03588). Bộ dò [OpenCV Haar Cascade](https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml) lưu tại face.xml, giữ thông báo giấy phép ở đầu tệp và LICENSE-OpenCV.txt.

[Slide thuyết trình](docs/Slide-FER2013.pdf) · [Kịch bản demo và câu hỏi phản biện](docs/Bao-ve.md)
