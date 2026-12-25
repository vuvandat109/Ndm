# Giải thích kết quả CNN v2

**Điểm nào thay đổi so với bản trước?**

Bản cũ dùng 4 lớp tích chập và Flatten. Bản mới học qua 9 lớp tích chập, chuẩn hóa theo ảnh và theo batch, rồi lấy trung bình từng kênh đặc trưng. Số tham số tăng từ 190.311 lên 617.023. Đánh đổi là nhiều phép tính hơn, đặc biệt khi dùng nhiều góc nhìn cho mỗi dự đoán.

**Đo hiệu quả cải tiến như thế nào?**

Trên cùng 7.178 ảnh, số ảnh đúng tăng từ 4.364 lên 4.734. Accuracy đạt 65,95%, thay đổi +5,15 điểm phần trăm. Macro F1 đạt 62,22%, thay đổi +5,94 điểm phần trăm. Macro F1 cân bằng vai trò của bảy lớp, kể cả Disgust chỉ có 111 ảnh test.

**Tại sao chọn cấu hình này?**

Vòng 23 của giai đoạn tinh chỉnh với 10 lượt suy diễn cho mỗi ảnh đạt 64,94% validation accuracy. Chương trình chốt cấu hình trước khi đo test. Trung bình các điểm Softmax trên ảnh gốc và ảnh dịch một pixel theo bốn hướng, mỗi ảnh kèm bản lật ngang cho ra điểm cuối. Điểm này chưa được hiệu chuẩn thành xác suất đúng.

**Sai ở đâu?**

F1 cao nhất thuộc về happy (86,35%), thấp nhất là fear (47,38%). Cặp nhầm lớn nhất là sad thành neutral với 252 ảnh. Đây là kết quả thống kê. Muốn giải thích nguyên nhân cần xem lại các ảnh, nhãn và điều kiện chụp.

**Demo trên máy cá nhân**

Mở Kết quả test và đối chiếu với metrics.json. Thử một ảnh đã cắt mặt với tùy chọn tương ứng, rồi thử ảnh thông thường để quan sát bước phát hiện. Thử camera thật khi người tham gia đồng ý. Nếu không phát hiện mặt, phân biệt lỗi định vị của Haar Cascade với lỗi phân loại của CNN.
