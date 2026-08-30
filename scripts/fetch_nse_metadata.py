"""
Fetch NSE equity master (listing date, ISIN, face value) and index
constituent lists (Nifty50, NiftyNext50, NiftyBank, sector indices)
-> data/raw/metadata/

Fully automated CSV downloads. NSE occasionally changes these URLs --
if a fetch fails, check https://www.nseindia.com/all-reports for the
current link and update the dict below.
"""
from pathlib import Path
import pandas as pd
import requests
import time

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
META_DIR = RAW_DIR / "metadata"
META_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

EQUITY_MASTER_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"

INDEX_URLS = {
    "nifty50": "https://archives.nseindia.com/content/indices/ind_nifty50list.csv",
    "nifty_next50": "https://archives.nseindia.com/content/indices/ind_niftynext50list.csv",
    "nifty_bank": "https://archives.nseindia.com/content/indices/ind_niftybanklist.csv",
    "nifty_it": "https://archives.nseindia.com/content/indices/ind_niftyitlist.csv",
    "nifty_auto": "https://archives.nseindia.com/content/indices/ind_niftyautolist.csv",
    "nifty_pharma": "https://archives.nseindia.com/content/indices/ind_niftypharmalist.csv",
    "nifty_fmcg": "https://archives.nseindia.com/content/indices/ind_niftyfmcglist.csv",
    "nifty_metal": "https://archives.nseindia.com/content/indices/ind_niftymetallist.csv",
    "nifty_energy": "https://archives.nseindia.com/content/indices/ind_niftyenergylist.csv",
    "nifty_realty": "https://archives.nseindia.com/content/indices/ind_niftyrealtylist.csv",
}

def get_session():
    s = requests.Session()
    s.get("https://www.nseindia.com", headers=HEADERS, timeout=10)
    return s

def fetch_equity_master(session):
    resp = session.get(EQUITY_MASTER_URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    path = META_DIR / "equity_master.csv"
    with open(path, "wb") as f:
        f.write(resp.content)
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    print(f"Equity master: {len(df)} rows saved to {path}")
    return df

def fetch_index_membership(session):
    membership = {}
    for name, url in INDEX_URLS.items():
        try:
            resp = session.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            path = META_DIR / f"index_{name}.csv"
            with open(path, "wb") as f:
                f.write(resp.content)
            df = pd.read_csv(path)
            symbols = df["Symbol"].dropna().unique().tolist()
            membership[name] = symbols
            print(f"{name}: {len(symbols)} symbols")
        except Exception as e:
            print(f"{name}: FAILED ({e})")
            membership[name] = []
        time.sleep(1)
    return membership

def build_membership_flags(equity_df, membership):
    df = equity_df[["SYMBOL"]].copy() if "SYMBOL" in equity_df.columns else pd.DataFrame()
    for name, symbols in membership.items():
        df[f"is_{name}"] = df["SYMBOL"].isin(symbols) if not df.empty else None
    return df

def main():
    session = get_session()
    equity_df = fetch_equity_master(session)
    membership = fetch_index_membership(session)
    flags_df = build_membership_flags(equity_df, membership)
    out_path = META_DIR / "index_membership_flags.csv"
    flags_df.to_csv(out_path, index=False)
    print(f"Saved index membership flags to {out_path}")

if __name__ == "__main__":
    main()
