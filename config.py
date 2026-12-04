"""Paths, symbol and timeframe. Set SYMBOL to your broker's name for gold (XAUUSD, XAUUSDm, GOLD, ...)."""
from pathlib import Path

SYMBOL = "XAUUSDm"
TIMEFRAME = "M5"          # M1, M5, M15, M30, H1, H4, D1
N_BARS = 100_000          # bars to download (the broker may cap this)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

# keep None if the MT5 terminal is already logged in to a demo account; never commit credentials
MT5_LOGIN = None
MT5_PASSWORD = None
MT5_SERVER = None
