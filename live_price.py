"""In giá live và phát hiện nến vừa đóng. Dừng bằng Ctrl+C."""
import time
import MetaTrader5 as mt5
import config
import connector
from data import TF_MAP


def main() -> None:
    connector.connect()
    info = connector.ensure_symbol(config.SYMBOL)
    tf = TF_MAP[config.TIMEFRAME]
    last_closed_time = None
    last_quote = None
    print(f"Đang theo dõi {config.SYMBOL} {config.TIMEFRAME}. Ctrl+C để dừng.")
    try:
        while True:
            tick = mt5.symbol_info_tick(config.SYMBOL)
            if tick is None:
                print("Không có tick, thử kết nối lại...")
                mt5.shutdown(); time.sleep(2); connector.connect()
                continue

            quote = (tick.bid, tick.ask)
            if quote != last_quote:
                spread_pts = round((tick.ask - tick.bid) / info.point)
                print(f"\r{time.strftime('%H:%M:%S')} bid={tick.bid:.{info.digits}f} "
                      f"ask={tick.ask:.{info.digits}f} spread={spread_pts}pts   ", end="")
                last_quote = quote

            # rates[0] = nến vừa đóng, rates[1] = nến đang hình thành
            rates = mt5.copy_rates_from_pos(config.SYMBOL, tf, 0, 2)
            if rates is not None and len(rates) == 2:
                closed = rates[0]
                if last_closed_time is None:
                    last_closed_time = closed["time"]
                elif closed["time"] != last_closed_time:
                    last_closed_time = closed["time"]
                    t = time.strftime("%Y-%m-%d %H:%M", time.gmtime(closed["time"]))
                    print(f"\n[NẾN ĐÓNG {t}] O={closed['open']} H={closed['high']} "
                          f"L={closed['low']} C={closed['close']} vol={closed['tick_volume']}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nĐã dừng.")
    finally:
        connector.shutdown()


if __name__ == "__main__":
    main()
