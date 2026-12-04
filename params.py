"""Tham số Ngày 2: làm sạch, tạo nhãn, chia dữ liệu."""
SERVER_UTC_OFFSET_HOURS = 0   # Giờ server MT5 lệch UTC bao nhiêu giờ. Kiểm tra: python clean.py --check-offset
HORIZON_BARS = 12             # Nhìn trước 12 nến M5 = 1 giờ
ATR_K = 1.0                   # Ngưỡng nhãn = ATR_K * ATR (chỉnh sau khi xem phân bố nhãn)
TRAIN_FRAC = 0.70             # 70% đầu theo thời gian để train
VAL_FRAC = 0.15               # 15% tiếp theo để validation, phần còn lại là test

# ---- Ngày 3: backtest ----
SPREAD_PRICE = 0.25          # Chi phí spread mỗi lệnh (USD/oz). Thay bằng spread thực: spread(points) * point
SLIPPAGE_PRICE = 0.05        # Trượt giá giả định mỗi lệnh (USD/oz)
SL_ATR = 1.0                 # Cắt lỗ = SL_ATR * ATR
TP_ATR = 1.0                 # Chốt lời = TP_ATR * ATR
THR_GRID = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]   # Các ngưỡng xác suất thử trên tập validation
MIN_TRADES_FOR_THR = 30      # Ngưỡng phải cho ít nhất ngần này lệnh trên validation

# ---- Ngày 4: chạy live ----
LIVE_BARS = 1500             # Số nến tải mỗi lần tính feature (>= 1000)
LIVE_POLL_SEC = 1.0          # Chu kỳ kiểm tra nến mới (giây)
MARKET_STALE_SEC = 300       # Tick cũ hơn ngần này giây thì coi như thị trường đóng cửa

# ---- Ngày 5: đặt lệnh demo + quản lý rủi ro ----
MAGIC = 20261202             # Số nhận diện lệnh của bot (để không đụng lệnh bạn đặt tay)
TRADE_VOLUME = None          # None = dùng volume_min của symbol (khuyến nghị). Hoặc ghi số, ví dụ 0.01
DEVIATION_POINTS = 30        # Trượt giá tối đa cho phép khi khớp lệnh (points)
MAX_OPEN_POSITIONS = 1       # Số lệnh mở tối đa cùng lúc
MAX_TRADES_PER_DAY = 10      # Số lệnh vào tối đa mỗi ngày
MAX_DAILY_LOSS_USD = 10.0    # Lỗ tối đa mỗi ngày (USD, tính cả lệnh đang mở). Chạm mức này là ngừng vào lệnh
MAX_SPREAD_PRICE = 0.60      # Bỏ qua tín hiệu nếu spread hiện tại (USD/oz) lớn hơn mức này
BLACKOUT_UTC = [("21:55", "23:05")]   # Khung giờ UTC KHÔNG vào lệnh mới (rollover, spread giãn)
NO_NEW_FRIDAY_AFTER_UTC = "20:00"     # Thứ Sáu sau giờ UTC này không vào lệnh mới
NEWS_BLACKOUTS = []          # Tin lớn, tự điền theo giờ UTC, ví dụ: [("2026-12-10 13:25", "2026-12-10 14:00")]
CLOSE_ON_EXIT = True         # Đóng lệnh của bot khi thoát (Ctrl+C hoặc kill switch)
KILL_FILE = "STOP.txt"       # Tạo file này trong thư mục dự án để dừng khẩn cấp

# ---- v2: sửa luật khoảng trống và chi phí động ----
GAP_MIN_HOURS = 3.0          # Chỉ coi là "khoảng trống" khi nghỉ >= ngần này giờ (cuối tuần, lễ). Nghỉ bảo trì 1 giờ/ngày được đi qua
POINT = 0.001                # Kích thước 1 point của symbol (xem connector.py: XAUUSDm có point=0.001)
SPREAD_FLOOR_POINTS = 0      # Sàn spread (points) khi tính chi phí động. Đặt > 0 nếu dữ liệu có nến spread = 0 do thiếu số liệu

# ---- v2: chống gửi trùng lệnh khi bật lại bot ----
MAX_ENTRY_DELAY_SEC = 120    # Chỉ vào lệnh nếu tín hiệu còn "tươi": tối đa ngần này giây sau khi nến đóng (bật lại bot giữa nến thì bỏ qua)

# ---- reproducibility ----
SEEDS = {"model": 42, "perm": 7, "trade_boot": 1, "auc_boot": 5,
         "ensemble": list(range(20))}   # LightGBM results are the average over these seeds
