"""
Fetch NSE daily bhavcopy (has delivery % and turnover) -> data/raw/nse_bhavcopy/

NOTE: NSE requires session cookies (a plain request often gets blocked).
This script warms up a session by visiting the homepage first, then hits
the bhavcopy endpoint. NSE's URL format has changed several times over the
years, so if this breaks, check https://www.nseindia.com/all-reports for
the current bhavcopy download link format.
"""
from pathlib import Path
from datetime import datetime, timedelta
import requests
import time

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "nse_bhavcopy"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

def get_session():
    s = requests.Session()
    s.get("https://www.nseindia.com", headers=HEADERS, timeout=10)  # sets cookies
    return s

def fetch_bhavcopy_for_date(session, date):
    date_str = date.strftime("%d%m%Y")
    url = f"https://archives.nseindia.com/products/content/sec_bhavdata_full_{date_str}.csv"
    try:
        resp = session.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 200 and len(resp.content) > 100:
            out_path = RAW_DIR / f"bhavcopy_{date_str}.csv"
            with open(out_path, "wb") as f:
                f.write(resp.content)
            return True
    except Exception as e:
        print(f"{date_str}: error ({e})")
    return False

def main(days_back: int = 30):
    session = get_session()
    date = datetime.today()
    fetched = 0
    for _ in range(days_back):
        if date.weekday() < 5:  # skip weekends
            if fetch_bhavcopy_for_date(session, date):
                fetched += 1
                print(f"{date.date()}: saved")
            else:
                print(f"{date.date()}: no data (holiday or fetch issue)")
            time.sleep(1)
        date -= timedelta(days=1)
    print(f"Done. Fetched {fetched} bhavcopy files.")

if __name__ == "__main__":
    main(days_back=30)  # increase gradually once you confirm this works
