"""Fetch the Nifty 200 constituent list -> data/raw/stock_universe.csv"""
import pandas as pd
import requests
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

NIFTY_200_URL = "https://archives.nseindia.com/content/indices/ind_nifty200list.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

FALLBACK_NIFTY50 = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC",
    "SBIN", "BHARTIARTL", "KOTAKBANK", "LT", "AXISBANK", "BAJFINANCE",
    "ASIANPAINT", "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "WIPRO", "NESTLEIND",
]

def fetch_nifty200():
    try:
        resp = requests.get(NIFTY_200_URL, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        with open(RAW_DIR / "nifty200_raw.csv", "wb") as f:
            f.write(resp.content)
        df = pd.read_csv(RAW_DIR / "nifty200_raw.csv")
        symbols = df["Symbol"].dropna().unique().tolist()
        print(f"Fetched {len(symbols)} symbols from NSE.")
        return symbols
    except Exception as e:
        print(f"NSE fetch failed ({e}); using fallback Nifty50 list.")
        return FALLBACK_NIFTY50

def main():
    symbols = fetch_nifty200()
    tickers = [f"{s}.NS" for s in symbols]
    out = pd.DataFrame({"symbol": symbols, "yf_ticker": tickers})
    out_path = RAW_DIR / "stock_universe.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} tickers to {out_path}")

if __name__ == "__main__":
    main()
