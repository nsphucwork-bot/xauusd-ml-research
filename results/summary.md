# Tóm tắt thí nghiệm (tự sinh)

- Số cấu hình ứng viên được xét: **14** (khung thời gian x chân trời x mô hình)
- Cấu hình chọn trên validation: **LightGBM, M5, chân trời 12 nến**, ngưỡng 0.45, bộ lọc biến động 0.0
- Thống kê t trên validation: 1.44
- Tập test: **26 lệnh**; lãi/lệnh trước chi phí 0.515 (KTC 95%: -0.758 đến 1.804) USD/oz
- Lãi/lệnh sau chi phí (động, trung bình 0.29): 0.227 (KTC 95%: -1.045 đến 1.516)
- Chi phí hòa vốn: 0.515 USD/oz
- Kiểm định hoán vị (hướng giá): p = 0.2048; sau hiệu chỉnh Bonferroni x14: p = 1.0000
- Walk-forward: 1/5 cửa sổ có lãi sau chi phí; tổng -132.61 USD/oz
- AUC nhận ra nến đi ngang (biến động): 0.605 (KTC 0.587 đến 0.624)
- AUC đoán hướng giá: 0.482 (KTC 0.447 đến 0.514)
- So với bảng tra biến động theo giờ (test): logloss 1.0779 so với 1.0819; AUC biến động 0.605 so với 0.593; AUC hướng 0.482 so với 0.499
- Độ nhạy theo số lệnh tối thiểu (chọn trên validation): >= 20 lệnh: LightGBM M5/12 (test 26 lệnh, lãi/lệnh sau chi phí 0.23); >= 50 lệnh: LightGBM M5/24 (test 118 lệnh, lãi/lệnh sau chi phí -1.00); >= 100 lệnh: LightGBM M5/24 (test 118 lệnh, lãi/lệnh sau chi phí -1.00)

## Kết luận
**Không có bằng chứng thống kê về lợi thế sau chi phí** (khoảng tin cậy chứa 0 hoặc p sau hiệu chỉnh không đạt 0.05). Đây là kết luận hợp lệ cho bài toán này.

Giới hạn: block-bootstrap không bắt được khác biệt xu hướng giữa giai đoạn train và test nên vẫn có thể lạc quan; một mã (XAUUSD), một broker, một giai đoạn; Bonferroni khá thận trọng vì các ứng viên tương quan với nhau.