# Gợi ý bảo vệ đồ án

## Kịch bản demo trong 2 phút

1. Mở trang Kết quả test, nêu số đúng 4.364 trên 7.178 ảnh. Chỉ ra hàng Fear và cột Sad trong ma trận.
2. Chuyển về Nhận dạng, chọn một ảnh có sự đồng ý. Nếu ảnh đã cắt sát khuôn mặt, chọn ô tương ứng. Nêu tên nhãn đứng đầu và so sánh với nhãn thứ hai.
3. Bật webcam khi đã được người tham gia đồng ý. Thử quay nghiêng hoặc thay đổi ánh sáng. Kiểm tra thông báo khi không thấy mặt, sau đó tắt camera.
4. Kết thúc bằng hạn chế của bộ dò chính diện và hướng kiểm tra dữ liệu bổ sung.

## Câu hỏi phản biện

**Tại sao lại lấy validation từ train khi đã có test?**

Validation dùng để chọn vòng học và cách suy diễn. Nếu dùng test để lựa chọn, kết quả báo cáo cuối có thể lạc quan. Sau khi loại bản trùng ở train, chương trình dành 2.695 ảnh làm validation.

**Điểm 90% cạnh một khuôn mặt có phải accuracy không?**

Đó là điểm Softmax của nhãn được chọn, lấy trung bình trên hai hướng ảnh ở cấu hình cuối. Accuracy cần nhãn thật để đếm số dự đoán đúng trên cả tập.

**Tại sao tăng số lớp nhưng tham số giảm?**

EXP1 làm phẳng 6 × 6 × 64 = 2.304 giá trị. EXP2 giảm đầu vào lớp Dense còn 3 × 3 × 96 = 864. Số trọng số tiết kiệm ở Dense lớn hơn phần thêm của lớp tích chập.

**Tại sao dùng Macro F1?**

Mỗi lớp đóng góp 1/7 vào kết quả này. Ví dụ, Disgust chỉ có 111 ảnh test, nên dự đoán sai nhiều ảnh Disgust ít tác động tới accuracy chung.

**EXP3 tốt hơn EXP2 nhiều không?**

Khi cùng dùng ảnh lật, validation accuracy tăng từ 59,85% lên 59,96%, tương ứng 3 ảnh. Macro F1 tăng từ 49,26% lên 53,89%. Chưa thể kết luận cải thiện ổn định nếu chưa lặp nhiều seed.

**Mô hình đã đạt mục tiêu 65% chưa?**

Chưa. Kết quả còn thiếu 4,20 điểm phần trăm. Nên thử tích chập bước 1 ở lớp đầu để giữ chi tiết, thêm Batch Normalization và so sánh từng thay đổi trên cùng tập validation trước khi đánh giá độc lập.

**Hệ thống có đọc được cảm xúc thật không?**

Hệ thống ước lượng nhãn biểu cảm trên một ảnh theo dữ liệu FER2013. Ảnh thiếu ngữ cảnh và nhãn có thể gây tranh luận. Không dùng kết quả để đánh giá người học, người lao động hoặc suy đoán sức khỏe.
