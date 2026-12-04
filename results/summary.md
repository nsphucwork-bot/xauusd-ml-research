# Tóm tắt thí nghiệm (tự sinh)

- Số cấu hình ứng viên được xét: **14** (khung thời gian x chân trời x mô hình)
- Cấu hình chọn trên validation: **LightGBM, M15, chân trời 12 nến**, ngưỡng 0.45, bộ lọc biến động 0.0
- Thống kê t trên validation: 0.45
- Tập test: **9 lệnh**; lãi/lệnh trước chi phí -0.345 (KTC 95%: -5.467 đến 4.778) USD/oz
- Lãi/lệnh sau chi phí (động, trung bình 0.30): -0.642 (KTC 95%: -5.759 đến 4.477)
- Chi phí hòa vốn: -0.345 USD/oz
- Kiểm định hoán vị (hướng giá): p = 0.4895; sau hiệu chỉnh Bonferroni x14: p = 1.0000
- Walk-forward: 2/5 cửa sổ có lãi sau chi phí; tổng 29.83 USD/oz
- AUC nhận ra nến đi ngang (biến động): 0.630 (KTC 0.597 đến 0.662)
- AUC đoán hướng giá: 0.480 (KTC 0.431 đến 0.539)
- So với bảng tra biến động theo giờ (test): logloss 1.0757 so với 1.0796; AUC biến động 0.630 so với 0.623; AUC hướng 0.480 so với 0.478
- Độ nhạy theo số lệnh tối thiểu (chọn trên validation): >= 20 lệnh: LightGBM M15/12 (test 9 lệnh, lãi/lệnh sau chi phí -0.64); >= 50 lệnh: LogReg H1/24 (test 107 lệnh, lãi/lệnh sau chi phí 1.62); >= 100 lệnh: LightGBM M5/24 (test 128 lệnh, lãi/lệnh sau chi phí -1.02)

## Kết luận
**Không có bằng chứng thống kê về lợi thế sau chi phí** (khoảng tin cậy chứa 0 hoặc p sau hiệu chỉnh không đạt 0.05). Đây là kết luận hợp lệ cho bài toán này.

Giới hạn: block-bootstrap không bắt được khác biệt xu hướng giữa giai đoạn train và test nên vẫn có thể lạc quan; một mã (XAUUSD), một broker, một giai đoạn; Bonferroni khá thận trọng vì các ứng viên tương quan với nhau.