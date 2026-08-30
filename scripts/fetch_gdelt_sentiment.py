"""
Fetch news sentiment from GDELT's free GKG Doc API -> data/raw/sentiment/
Fixed version: longer timeout, retry logic, simpler query (GDELT times out
on complex quoted multi-term queries more often than simple ones).
"""
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
import time

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "sentiment"
RAW_DIR.mkdir(parents=True, exist_ok=True)

GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

def get_session():
    s = requests.Session()
    retries = Retry(total=4, backoff_factor=2, status_forcelist=[500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retries))
    return s

def fetch_gdelt(session, query, start_date, end_date, max_records=100):
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "startdatetime": start_date,
        "enddatetime": end_date,
        "maxrecords": max_records,
        "sourcelang": "eng",
    }
    resp = session.get(GDELT_DOC_API, params=params, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.json().get("articles", [])

def main(companies, start_date, end_date):
    session = get_session()
    all_rows = []
    for company in companies:
        query = f"{company} stock India"  # simpler, unquoted query = fewer timeouts
        try:
            articles = fetch_gdelt(session, query, start_date, end_date)
            for a in articles:
                all_rows.append({
                    "company": company,
                    "title": a.get("title"),
                    "seendate": a.get("seendate"),
                    "source": a.get("domain"),
                    "tone": a.get("tone"),
                })
            print(f"{company}: {len(articles)} articles")
        except requests.exceptions.Timeout:
            print(f"{company}: TIMEOUT even after retries -- skipping, try again later")
        except Exception as e:
            print(f"{company}: FAILED ({e})")
        time.sleep(2)  # GDELT is stricter on rate than most free APIs

    df = pd.DataFrame(all_rows)
    out_path = RAW_DIR / "gdelt_sentiment.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")

if __name__ == "__main__":
    sample_companies = ["Reliance Industries", "TCS", "HDFC Bank", "Infosys", "ICICI Bank"]
    main(sample_companies, start_date="20200101000000", end_date="20241231000000")
