"""
Fetch sector, industry, market cap, and beta for every stock via yfinance's
.info -> data/raw/metadata/stock_metadata_yfinance.csv

Fully automated. Market cap TIER is computed by ranking within our own
universe (top third = Large, next third = Mid, rest = Small) as a free
proxy for SEBI's official classification, since SEBI's real list is only
published as a PDF (that would need manual parsing).
"""
from pathlib import Path
import pandas as pd
import yfinance as yf
import time

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
META_DIR = RAW_DIR / "metadata"
META_DIR.mkdir(parents=True, exist_ok=True)

def load_universe():
    path = RAW_DIR / "stock_universe.csv"
    return pd.read_csv(path)["yf_ticker"].tolist()

def fetch_info(ticker):
    t = yf.Ticker(ticker)
    info = t.info
    return {
        "yf_ticker": ticker,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "market_cap": info.get("marketCap"),
        "beta": info.get("beta"),
        "currency": info.get("currency"),
        "exchange": info.get("exchange"),
        "full_time_employees": info.get("fullTimeEmployees"),
        "dividend_yield": info.get("dividendYield"),
        "trailing_pe": info.get("trailingPE"),
        "profit_margins": info.get("profitMargins"),
        "debt_to_equity": info.get("debtToEquity"),
    }

def assign_market_cap_tier(rank, n_total):
    """Rank-based tercile split -- adapts to however many stocks we actually have,
    instead of hardcoded SEBI-style cutoffs (100/250) that assume a 500+ universe."""
    if rank <= n_total / 3:
        return "Large Cap"
    elif rank <= 2 * n_total / 3:
        return "Mid Cap"
    else:
        return "Small Cap"

def main():
    tickers = load_universe()
    rows = []
    for i, t in enumerate(tickers, 1):
        try:
            rows.append(fetch_info(t))
            print(f"[{i}/{len(tickers)}] {t}: ok")
        except Exception as e:
            print(f"[{i}/{len(tickers)}] {t}: FAILED ({e})")
            rows.append({"yf_ticker": t})
        time.sleep(0.3)

    df = pd.DataFrame(rows)

    # Rows with missing market_cap (failed fetches) get pushed to the bottom
    # rather than breaking the ranking
    df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce")
    df = df.sort_values("market_cap", ascending=False, na_position="last").reset_index(drop=True)
    df["market_cap_rank"] = df.index + 1

    n_total = df["market_cap"].notna().sum()  # only rank among stocks with real data
    df["market_cap_tier"] = df["market_cap_rank"].apply(
        lambda r: assign_market_cap_tier(r, n_total) if r <= n_total else "Unknown"
    )

    out_path = META_DIR / "stock_metadata_yfinance.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df["market_cap_tier"].value_counts())

if __name__ == "__main__":
    main()
