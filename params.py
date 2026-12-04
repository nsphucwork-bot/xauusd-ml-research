"""Data, backtest, live and reproducibility parameters."""
SERVER_UTC_OFFSET_HOURS = 0   # MT5 server time minus UTC; check with: python clean.py --check-offset
HORIZON_BARS = 12             # bars ahead (12 x M5 = 1 hour)
ATR_K = 1.0                   # label threshold = ATR_K x ATR
TRAIN_FRAC = 0.70             # chronological split; the remainder after train and validation is test
VAL_FRAC = 0.15

# backtest
SPREAD_PRICE = 0.25           # fixed spread in USD/oz, used only by train.py
SLIPPAGE_ROUND_TRIP = 0.05    # USD/oz, charged once per completed trade
SLIPPAGE_SENSITIVITY = 0.10   # alternative slippage reported next to the main result
SL_ATR = 1.0                  # stop distance = SL_ATR x ATR
TP_ATR = 1.0                  # target distance = TP_ATR x ATR
THR_GRID = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]   # probability thresholds tried on validation
MIN_TRADES_FOR_THR = 30       # minimum validation trades in train.py
GAP_MIN_HOURS = 3.0           # only breaks this long count as gaps; the daily maintenance break is crossed
POINT = 0.001                 # price units per point (XAUUSDm)
SPREAD_FLOOR_POINTS = 0       # raise if the data has zero-spread bars

# live
LIVE_BARS = 1500              # bars loaded per feature update (>= 1000)
LIVE_POLL_SEC = 1.0
MARKET_STALE_SEC = 300        # an older tick means the market is closed

# demo orders and risk limits
MAGIC = 20261202              # identifies the bot's orders
TRADE_VOLUME = None           # None = symbol volume_min
DEVIATION_POINTS = 30         # maximum accepted slippage on fill, in points
MAX_OPEN_POSITIONS = 1
MAX_TRADES_PER_DAY = 10
MAX_DAILY_LOSS_USD = 10.0     # includes open positions
MAX_SPREAD_PRICE = 0.60       # skip signals while the spread (USD/oz) is wider
BLACKOUT_UTC = [("21:55", "23:05")]   # no new entries around rollover
NO_NEW_FRIDAY_AFTER_UTC = "20:00"
NEWS_BLACKOUTS = []           # UTC windows, e.g. [("2026-12-10 13:25", "2026-12-10 14:00")]
CLOSE_ON_EXIT = True          # close bot positions on exit
KILL_FILE = "STOP.txt"        # creating this file stops the bot
MAX_ENTRY_DELAY_SEC = 120     # ignore signals older than this after the bar close (restart guard)
# reproducibility
SEEDS = {"model": 42, "perm": 7, "trade_boot": 1, "auc_boot": 5,
         "ensemble": list(range(20))}   # LightGBM results are the average over these seeds
