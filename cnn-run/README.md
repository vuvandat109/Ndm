# Thử nghiệm tinh chỉnh CNN trên FER2013

Giữ nguyên V4 trên main. Ứng viên tăng 2 ảnh đúng trên validation nhưng giảm 2 ảnh đúng trên test.

| Tập | CNN gốc | CNN mới | V4 gốc | V4 với CNN mới |
|---|---:|---:|---:|---:|
| Validation (2.695) | 1.775 | 1.778 | 1.936 | 1.938 |
| Test (7.178) | 4.765 | 4.759 | 5.113 | 5.111 |

Chỉ huấn luyện Conv2D cuối và Dense của cnn_val bằng AdamW trên ảnh train và ảnh lật ngang. Giữ nguyên BatchNorm, hai CNN còn lại, TTA, các bộ mã hóa, MLP và tỷ lệ 35/65. Sau khi thử 135 cấu hình trên validation, chọn epoch 1, nội suy 25% cập nhật và nhân trọng số cùng bias Dense với 1,15. Không điều chỉnh theo tần suất lớp ở cấu hình này. Xem selection.json.

Khi chấm test, tính lại đầu ra cnn_val trên 14 biến thể của từng ảnh. Dùng dự đoán V3 đã kiểm tra SHA-256 để thay phần đóng góp của cnn_val. Với phép kết hợp log, nhân điểm V4 cũ với (CNN mới / CNN cũ) mũ 0,35 theo từng lớp rồi chuẩn hóa tổng về 1. Đối chiếu trực tiếp 18 ảnh cách nhau 400 dòng với toàn bộ mô hình, sai số tuyệt đối lớn nhất dưới 0,0000001. V4 sửa 10 lỗi và phát sinh 12 lỗi. Macro F1 giảm từ 68,72% xuống 68,68%.

## Chạy từ thư mục gốc sau khi cài requirements.txt

```bash
python prepare.py
python get_encoders.py
python evaluate_cnn.py cnn-run
```

Lệnh cuối nạp ba mảng trọng số thay đổi từ weights.npz và chạy lại toàn bộ mô hình trên test. Kết quả ghi trong cnn-run. Để tự huấn luyện và chấm một lần mới, chạy hai lệnh sau. Chỉ chạy lệnh thứ hai nếu có candidate.keras. Kết quả có thể khác nhẹ theo phần cứng.

```bash
python tune_cnn.py --out cnn-new
python evaluate_cnn.py cnn-new
```
