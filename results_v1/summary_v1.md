# Tóm tắt thí nghiệm (tự sinh)

- Số cấu hình ứng viên được xét: **11** (khung thời gian x chân trời x mô hình)
- Cấu hình chọn trên validation: **LightGBM, H1, chân trời 12 nến**, ngưỡng 0.4, bộ lọc biến động 0.0
- Thống kê t trên validation: 1.90
- Tập test: **43 lệnh**; lãi/lệnh trước chi phí -0.918 (KTC 95%: -5.017 đến 3.173) USD/oz
- Lãi/lệnh sau chi phí (0.30): -1.218 (KTC 95%: -5.317 đến 2.873)
- Chi phí hòa vốn: -0.918 USD/oz
- Kiểm định hoán vị (hướng giá): p = 0.5994; sau hiệu chỉnh Bonferroni x11: p = 1.0000
- Walk-forward: 0/5 cửa sổ có lãi sau chi phí; tổng -202.21 USD/oz
- AUC nhận ra nến đi ngang (biến động): 0.506 (KTC 0.461 đến 0.555)
- AUC đoán hướng giá: 0.519 (KTC 0.466 đến 0.570)

## Kết luận
**Không có bằng chứng thống kê về lợi thế sau chi phí** (khoảng tin cậy chứa 0 hoặc p sau hiệu chỉnh không đạt 0.05). Đây là kết luận hợp lệ cho bài toán này.

Giới hạn: bootstrap coi các lệnh độc lập; chi phí là giả định cố định; một mã (XAUUSD), một broker, một giai đoạn; Bonferroni khá thận trọng vì các ứng viên tương quan với nhau.