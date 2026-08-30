"""Fetch daily (10y) data for global indices, currencies, commodities -> data/raw/macro/"""
from pathlib import Path
import yfinance as yf

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "macro"
RAW_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = {
    # Indices
    "nifty50": "^NSEI", "nifty_bank": "^NSEBANK",
    "sp500": "^GSPC", "nasdaq": "^IXIC", "dow_jones": "^DJI",
    "ftse100": "^FTSE", "dax": "^GDAXI", "nikkei225": "^N225",
    "hangseng": "^HSI", "shanghai": "000001.SS",
    # Currencies
    "usdinr": "USDINR=X", "eurinr": "EURINR=X", "gbpinr": "GBPINR=X", "jpyinr": "JPYINR=X",
    "dxy": "DX-Y.NYB", "eurusd": "EURUSD=X", "gbpusd": "GBPUSD=X",
    "usdjpy": "USDJPY=X", "usdcny": "USDCNY=X",
    # Commodities
    "gold": "GC=F", "silver": "SI=F", "crude_wti": "CL=F", "brent_crude": "BZ=F",
    "natural_gas": "NG=F", "copper": "HG=F", "aluminum": "ALI=F",
    "wheat": "ZW=F", "cotton": "CT=F", "soybean_oil": "ZL=F",
    # Risk gauges
    "india_vix": "^INDIAVIX", "us_vix": "^VIX", "us_10y_yield": "^TNX",
    # Crypto (risk appetite proxy)
    "btc_usd": "BTC-USD", "eth_usd": "ETH-USD",
}

def main(years: int = 10):
    print(f"Fetching {len(TICKERS)} macro series...")
    for name, ticker in TICKERS.items():
        try:
            df = yf.download(ticker, period=f"{years}y", interval="1d", progress=False, auto_adjust=True)
            if not df.empty:
                df.to_csv(RAW_DIR / f"{name}.csv")
                print(f"{name} ({ticker}): {len(df)} rows")
            else:
                print(f"{name} ({ticker}): no data returned")
        except Exception as e:
            print(f"{name} ({ticker}): FAILED ({e})")

if __name__ == "__main__":
    main()
