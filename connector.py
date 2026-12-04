"""MT5 connection and symbol checks."""
import MetaTrader5 as mt5
import config


def connect() -> None:
    """Initialise the MT5 terminal, logging in if credentials are configured."""
    if config.MT5_LOGIN:
        ok = mt5.initialize(login=config.MT5_LOGIN,
                            password=config.MT5_PASSWORD,
                            server=config.MT5_SERVER)
    else:
        ok = mt5.initialize()
    if not ok:
        raise RuntimeError(f"MT5 connection failed: {mt5.last_error()}")


def ensure_symbol(symbol: str):
    """Return symbol info, enabling the symbol in Market Watch."""
    info = mt5.symbol_info(symbol)
    if info is None:
        similar = [s.name for s in (mt5.symbols_get("*XAU*") or [])]
        raise RuntimeError(
            f"Symbol '{symbol}' not found. Available gold symbols: {similar}")
    if not info.visible and not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Could not enable {symbol} in Market Watch")
    return mt5.symbol_info(symbol)


def print_info(symbol: str) -> None:
    """Print account and symbol details."""
    acc = mt5.account_info()
    term = mt5.terminal_info()
    info = ensure_symbol(symbol)
    print("=== ACCOUNT ===")
    print(f"Login: {acc.login} | Server: {acc.server} | Balance: {acc.balance} {acc.currency}")
    print(f"Mode: {'DEMO' if acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO else 'NOT DEMO!'}")
    print(f"Algo trading allowed: {term.trade_allowed}")
    print("=== SYMBOL ===")
    print(f"{info.name} | digits={info.digits} | point={info.point} | spread={info.spread} points")
    print(f"volume_min={info.volume_min} | volume_step={info.volume_step} | volume_max={info.volume_max}")
    print(f"contract_size={info.trade_contract_size} | stops_level={info.trade_stops_level}")


def shutdown() -> None:
    mt5.shutdown()


if __name__ == "__main__":
    connect()
    try:
        print_info(config.SYMBOL)
    finally:
        shutdown()
