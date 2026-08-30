"""
Fetch NSE surveillance/smart-money data -> data/raw/surveillance/
- F&O ban list (daily CSV, direct download)
- Bulk deals, block deals, short-selling data (via NSE.bulkdeals(), which
  covers all three report types in one method, using a date-range query)

ASM list intentionally excluded: no stable public endpoint exists for it
(confirmed via the actively-maintained NseIndiaApi library, which has no
ASM method either).
"""
from pathlib import Path
from datetime import date, datetime, timedelta
import requests
import pandas as pd
from nse import NSE

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "surveillance"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
FO_BAN_URL = "https://nsearchives.nseindia.com/content/fo/fo_secban.csv"


def fetch_fo_ban():
    try:
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=HEADERS, timeout=10)
        resp = session.get(FO_BAN_URL, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        path = RAW_DIR / f"fo_ban_list_{date.today()}.csv"
        with open(path, "wb") as f:
            f.write(resp.content)
        print(f"F&O ban list: saved to {path}")
    except Exception as e:
        print(f"F&O ban list: FAILED ({e})")


def fetch_smart_money_deals(days_back: int = 365):
    """days_back capped near 365 -- NSE's API rejects ranges over 1 year."""
    todate = datetime.today()
    fromdate = todate - timedelta(days=days_back - 5)  # small buffer under the 1yr cap

    try:
        nse = NSE(download_folder=str(RAW_DIR))

        for report_type in ["bulk_deals", "block_deals", "short_selling"]:
            try:
                data = nse.bulkdeals(option_type=report_type, fromdate=fromdate, todate=todate)
                df = pd.DataFrame(data)
                out_path = RAW_DIR / f"{report_type}_{date.today()}.csv"
                df.to_csv(out_path, index=False)
                print(f"{report_type}: {len(df)} rows saved to {out_path}")
            except Exception as e:
                print(f"{report_type}: FAILED ({e})")

        nse.exit()
    except Exception as e:
        print(f"NSE session setup failed: {e}")


def main():
    fetch_fo_ban()
    fetch_smart_money_deals(days_back=365)
    print("Note: run this periodically (Task Scheduler) to keep the deal history current.")


if __name__ == "__main__":
    main()
