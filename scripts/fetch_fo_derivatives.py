"""
Fetch NSE F&O bhavcopy (Udiff format) -> data/raw/fo_derivatives/
Compute daily Nifty derivatives summary (futures premium, OI change, PCR,
max pain) -> data/raw/fo_derivatives/derived/

Scoped to Nifty index futures + options, near-month expiry only, per the
plan discussed -- not the full F&O universe (~180 stocks), to keep this
manageable.
"""
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from nse import NSE

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
FO_DIR = RAW_DIR / "fo_derivatives"
DERIVED_DIR = FO_DIR / "derived"
FO_DIR.mkdir(parents=True, exist_ok=True)
DERIVED_DIR.mkdir(parents=True, exist_ok=True)

MACRO_DIR = RAW_DIR / "macro"


def load_nifty_spot():
    path = MACRO_DIR / "nifty50.csv"
    df = pd.read_csv(path)
    date_col = df.columns[0]
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    close_col = "Close" if "Close" in df.columns else "close"
    df = df[["date", close_col]].rename(columns={close_col: "nifty_spot"})
    return df.set_index("date")["nifty_spot"]


def compute_daily_summary(fno_df, spot_series, trade_date):
    fno_df.columns = [c.strip().upper() for c in fno_df.columns]

    symbol_col = next((c for c in fno_df.columns if "SYMBOL" in c), None)
    instrument_col = next((c for c in fno_df.columns if "INSTRUMENT" in c), None)
    option_type_col = next((c for c in fno_df.columns if "OPTION" in c and "TYP" in c), None)
    expiry_col = next((c for c in fno_df.columns if "EXPIRY" in c), None)
    close_col = next((c for c in fno_df.columns if c == "CLOSE" or "CLOSE_PR" in c), None)
    oi_col = next((c for c in fno_df.columns if c == "OPEN_INT" or "OI" == c), None)
    chg_oi_col = next((c for c in fno_df.columns if "CHG_IN_OI" in c), None)
    strike_col = next((c for c in fno_df.columns if "STRIKE" in c), None)

    if not symbol_col:
        print(f"{trade_date.date()}: could not find SYMBOL column, columns are {fno_df.columns.tolist()}")
        return None

    nifty = fno_df[fno_df[symbol_col].str.strip().str.upper() == "NIFTY"].copy()
    if nifty.empty:
        print(f"{trade_date.date()}: no NIFTY rows found")
        return None

    if expiry_col:
        nifty[expiry_col] = pd.to_datetime(nifty[expiry_col], errors="coerce")
        near_expiry = nifty[expiry_col].min()
        nifty = nifty[nifty[expiry_col] == near_expiry]
    else:
        near_expiry = None

    summary = {"date": trade_date, "near_expiry": near_expiry}

    if instrument_col and close_col:
        futs = nifty[nifty[instrument_col].str.contains("FUT", na=False)]
        if not futs.empty:
            fut_close = futs[close_col].iloc[0]
            summary["nifty_futures_close"] = fut_close
            spot = spot_series.get(trade_date, np.nan)
            summary["nifty_spot_close"] = spot
            if pd.notna(spot) and spot != 0:
                summary["futures_premium_pct"] = (fut_close - spot) / spot * 100
            if oi_col:
                summary["futures_oi"] = futs[oi_col].iloc[0]
            if chg_oi_col:
                summary["futures_oi_change"] = futs[chg_oi_col].iloc[0]

    if instrument_col and option_type_col and oi_col:
        opts = nifty[nifty[instrument_col].str.contains("OPT", na=False)]
        ce_oi = opts[opts[option_type_col].str.upper() == "CE"][oi_col].sum()
        pe_oi = opts[opts[option_type_col].str.upper() == "PE"][oi_col].sum()
        summary["total_ce_oi"] = ce_oi
        summary["total_pe_oi"] = pe_oi
        summary["pcr"] = (pe_oi / ce_oi) if ce_oi else np.nan

        if strike_col and not opts.empty:
            strikes = opts[strike_col].unique()
            pain = {}
            for s in strikes:
                ce_loss = ((s - opts[opts[option_type_col].str.upper() == "CE"][strike_col]).clip(lower=0)
                           * opts[opts[option_type_col].str.upper() == "CE"][oi_col]).sum()
                pe_loss = ((opts[opts[option_type_col].str.upper() == "PE"][strike_col] - s).clip(lower=0)
                           * opts[opts[option_type_col].str.upper() == "PE"][oi_col]).sum()
                pain[s] = ce_loss + pe_loss
            if pain:
                summary["max_pain_strike"] = min(pain, key=pain.get)

    return summary


def main(days_back: int = 30):
    spot_series = load_nifty_spot()
    nse = NSE(download_folder=str(FO_DIR))

    records = []
    date = datetime.today()
    fetched = 0

    for _ in range(days_back):
        if date.weekday() < 5:
            try:
                filepath = nse.fnoBhavcopy(date=date)
                fno_df = pd.read_csv(filepath)
                summary = compute_daily_summary(fno_df, spot_series, pd.Timestamp(date.date()))
                if summary:
                    records.append(summary)
                    fetched += 1
                    print(f"{date.date()}: parsed OK")
            except Exception as e:
                print(f"{date.date()}: FAILED or no data ({e})")
        date -= timedelta(days=1)

    nse.exit()

    if records:
        summary_df = pd.DataFrame(records).sort_values("date")
        out_path = DERIVED_DIR / "nifty_derivatives_summary.csv"
        summary_df.to_csv(out_path, index=False)
        print(f"\nSaved {len(summary_df)} days of derived summary to {out_path}")
    else:
        print("No records parsed -- check column names against the printed warnings above")

    print(f"Done. Fetched {fetched} days.")


if __name__ == "__main__":
    main(days_back=30)
