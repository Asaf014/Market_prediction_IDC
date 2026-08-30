"""Fetch daily OHLCV (10y) for every ticker in stock_universe.csv -> data/raw/daily/"""
import time
from pathlib import Path
import pandas as pd
import yfinance as yf

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DAILY_DIR = RAW_DIR / "daily"
DAILY_DIR.mkdir(parents=True, exist_ok=True)

def load_universe():
    path = RAW_DIR / "stock_universe.csv"
    if not path.exists():
        raise FileNotFoundError("Run fetch_stock_universe.py first.")
    return pd.read_csv(path)["yf_ticker"].tolist()

def fetch_daily(ticker: str, years: int = 10):
    df = yf.download(ticker, period=f"{years}y", interval="1d", progress=False, auto_adjust=True)
    if not df.empty:
        df.to_csv(DAILY_DIR / f"{ticker.replace('.', '_')}.csv")
    return len(df)

def main(sleep_sec: float = 0.5):
    tickers = load_universe()
    print(f"Fetching daily data for {len(tickers)} stocks...")
    for i, t in enumerate(tickers, 1):
        try:
            n = fetch_daily(t)
            print(f"[{i}/{len(tickers)}] {t}: {n} rows")
        except Exception as e:
            print(f"[{i}/{len(tickers)}] {t}: FAILED ({e})")
        time.sleep(sleep_sec)

if __name__ == "__main__":
    main()
