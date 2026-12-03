"""Cấu hình chung. Sửa SYMBOL cho đúng tên broker của bạn (XAUUSD, XAUUSDm, GOLD...)."""
from pathlib import Path

SYMBOL = "XAUUSDm"
TIMEFRAME = "M5"          # M1, M5, M15, M30, H1, H4, D1
N_BARS = 100_000          # số nến muốn tải (broker có thể giới hạn)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

# Để None nếu MT5 terminal đã đăng nhập sẵn tài khoản demo (khuyến nghị)
MT5_LOGIN = None
MT5_PASSWORD = None
MT5_SERVER = None
