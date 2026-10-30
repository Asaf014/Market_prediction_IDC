"""
Helpers shared by the three regression notebooks.

Keep this file in the same folder as the notebooks (notebook/) so that
`from regression_utils import ...` works. Nothing in here uses absolute paths.

Contents
    load_parquet_checked  - read a parquet file, fail loudly on a Git-LFS pointer
    add_targets           - 5-day forward return, market return and excess return
    build_features        - technical / market features from OHLCV (+ Nifty, VIX, F&O)
    FeaturePrep           - drop weak columns, winsorise, impute (fitted on train only)
    regression_report     - R2 / MAE / RMSE / directional accuracy / rank correlation
    daily_rank_ic         - cross-sectional rank correlation per date
    autocorr, vif_table   - small numpy replacements for statsmodels helpers
    latest_predictions    - score the most recent row of every stock with a saved bundle
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HORIZON = 5  # trading days ahead that we try to predict


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_parquet_checked(path, **kwargs):
    """pd.read_parquet, but raise a readable error if the file is a Git-LFS pointer."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the notebook from the notebook/ folder "
                                f"so that the relative paths resolve.")
    with path.open("rb") as fh:
        magic = fh.read(4)
    if magic != b"PAR1":
        raise RuntimeError(f"{path} is not a real parquet file (probably a Git-LFS pointer). "
                           f"Run `git lfs pull` or rebuild it.")
    return pd.read_parquet(path, **kwargs)


# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------
def add_targets(df, horizon=HORIZON):
    """
    Adds three numeric targets (all measured from today's close, `horizon` days ahead):
        future_return_5d  - the stock's own return (created from close if missing)
        market_return_5d  - Nifty 50 return over the same window (falls back to the
                            cross-sectional mean if there is no nifty50 column)
        excess_return_5d  - stock minus market
    """
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    if "future_return_5d" not in df.columns:
        df["future_return_5d"] = df.groupby("symbol")["close"].shift(-horizon) / df["close"] - 1

    if "nifty50" in df.columns:
        nifty = df.drop_duplicates("date").set_index("date")["nifty50"].sort_index()
        df["market_return_5d"] = df["date"].map(nifty.shift(-horizon) / nifty - 1)
    else:
        df["market_return_5d"] = df.groupby("date")["future_return_5d"].transform("mean")

    df["excess_return_5d"] = df["future_return_5d"] - df["market_return_5d"]
    return df


# ----------------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------------
def _stock_features(g):
    """Features for one stock. Only uses information available on or before each date."""
    g = g.sort_values("date")
    c, o, h, l, v = g["close"], g["open"], g["high"], g["low"], g["volume"]
    prev_c = c.shift(1)
    r1 = c.pct_change()

    f = pd.DataFrame(index=g.index)
    f["ret_1d"] = r1
    for k in (5, 10, 21, 63):
        f[f"ret_{k}d"] = c.pct_change(k)
    f["mom_12_1"] = c.shift(21) / c.shift(252) - 1

    for k in (10, 20, 50, 200):
        f[f"close_vs_sma{k}"] = c / c.rolling(k).mean() - 1
    f["sma20_vs_sma50"] = c.rolling(20).mean() / c.rolling(50).mean() - 1

    # RSI (simple rolling-mean version)
    move = c.diff()
    gain = move.clip(lower=0).rolling(14).mean()
    loss = (-move.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    # MACD as a fraction of price so it is comparable across stocks
    macd = (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()) / c
    f["macd"] = macd
    f["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    true_range = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_pct"] = true_range.rolling(14).mean() / c

    vol10, vol30 = r1.rolling(10).std(), r1.rolling(30).std()
    f["vol_10d"], f["vol_30d"] = vol10, vol30
    f["vol_ratio_10_30"] = vol10 / vol30.replace(0, np.nan)

    f["volume_ratio_20"] = v / v.rolling(20).mean().replace(0, np.nan)
    f["log_dollar_vol_20"] = np.log1p((c * v).rolling(20).mean())

    f["range_pct"] = (h - l) / c
    f["gap_pct"] = o / prev_c - 1
    f["close_location"] = (c - l) / (h - l).replace(0, np.nan)
    f["dist_52w_high"] = c / c.rolling(252, min_periods=126).max() - 1
    f["dist_52w_low"] = c / c.rolling(252, min_periods=126).min() - 1
    band = 2 * c.rolling(20).std()
    f["bollinger_pos"] = (c - c.rolling(20).mean()) / band.replace(0, np.nan)
    return f


def build_features(df):
    """
    Returns (frame_with_features, feature_names).
    Only stationary ratios / returns are created - no raw price levels - and static
    snapshot columns (market-cap tier, P/E, beta ...) are deliberately ignored because
    they describe today's company, not the company as it was years ago.
    """
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    parts = [_stock_features(g) for _, g in df.groupby("symbol", sort=False)]
    feats = pd.concat(parts).reindex(df.index)
    out = pd.concat([df.drop(columns=[c for c in feats.columns if c in df.columns]), feats], axis=1)
    names = list(feats.columns)

    # market-wide features (same value for every stock on a date)
    if "nifty50" in out.columns:
        mk = out.drop_duplicates("date").set_index("date")["nifty50"].sort_index()
        mkt = pd.DataFrame({
            "mkt_ret_1d": mk.pct_change(),
            "mkt_ret_5d": mk.pct_change(5),
            "mkt_ret_21d": mk.pct_change(21),
            "mkt_vs_sma200": mk / mk.rolling(200).mean() - 1,
        })
        for col in mkt.columns:
            out[col] = out["date"].map(mkt[col])
        out["rel_mkt_5d"] = out["ret_5d"] - out["mkt_ret_5d"]
        out["rel_mkt_21d"] = out["ret_21d"] - out["mkt_ret_21d"]
        names += list(mkt.columns) + ["rel_mkt_5d", "rel_mkt_21d"]

    if "india_vix" in out.columns:
        vix = out.drop_duplicates("date").set_index("date")["india_vix"].sort_index()
        out["vix_change_5d"] = out["date"].map(vix.pct_change(5))
        names += ["india_vix", "vix_change_5d"]

    # derivatives summary (short history - the preprocessor will drop it if too sparse)
    for col in ("futures_premium_pct", "futures_oi_change", "pcr"):
        if col in out.columns:
            names.append(col)
    if {"max_pain_strike", "nifty50"} <= set(out.columns):
        out["max_pain_gap"] = out["max_pain_strike"] / out["nifty50"] - 1
        names.append("max_pain_gap")

    out["dow"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    names += ["dow", "month"]

    out[names] = out[names].replace([np.inf, -np.inf], np.nan)
    return out, names


# ----------------------------------------------------------------------------
# Preprocessing (fit on training rows only)
# ----------------------------------------------------------------------------
class FeaturePrep:
    """
    fit():  drops features that are too sparse, constant, or almost duplicates of an
            earlier feature (|corr| > max_corr); stores winsorising bounds and medians.
    transform(): winsorise -> median impute -> return a DataFrame in the kept order.
    """

    def __init__(self, max_missing=0.40, clip_q=(0.01, 0.99), max_corr=0.95):
        self.max_missing = max_missing
        self.clip_q = clip_q
        self.max_corr = max_corr

    def fit(self, frame, columns):
        X = frame[columns].replace([np.inf, -np.inf], np.nan)
        dropped, keep = [], []
        for c in columns:
            miss = X[c].isna().mean()
            if miss > self.max_missing:
                dropped.append((c, f"missing {miss:.0%}"))
            elif X[c].nunique(dropna=True) <= 1:
                dropped.append((c, "constant"))
            else:
                keep.append(c)

        self.lower_ = X[keep].quantile(self.clip_q[0])
        self.upper_ = X[keep].quantile(self.clip_q[1])
        clipped = X[keep].clip(self.lower_, self.upper_, axis=1)
        self.median_ = clipped.median()

        corr = clipped.fillna(self.median_).corr().abs()
        final = []
        for c in keep:
            twin = next((k for k in final if corr.loc[k, c] > self.max_corr), None)
            if twin is None:
                final.append(c)
            else:
                dropped.append((c, f"corr {corr.loc[twin, c]:.2f} with {twin}"))

        self.features_ = final
        self.dropped_ = dropped
        return self

    def transform(self, frame):
        X = frame[self.features_].replace([np.inf, -np.inf], np.nan)
        X = X.clip(self.lower_[self.features_], self.upper_[self.features_], axis=1)
        return X.fillna(self.median_[self.features_])

    def report(self):
        return pd.DataFrame(self.dropped_, columns=["feature", "reason"])


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def regression_report(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rank_corr = stats.spearmanr(y_pred, y_true)[0] if np.std(y_pred) > 0 else np.nan
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "directional_acc": float((np.sign(y_pred) == np.sign(y_true)).mean()),
        "rank_corr": float(rank_corr),
    }


def daily_rank_ic(frame, pred_col="pred", target_col="target", min_names=8):
    """Spearman correlation between prediction and outcome, computed date by date."""
    out = {}
    for d, g in frame.groupby("date"):
        if len(g) >= min_names and g[pred_col].nunique() > 1:
            out[d] = g[pred_col].corr(g[target_col], method="spearman")
    return pd.Series(out, dtype=float).dropna()


def autocorr(x, nlags=40):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    x = x - x.mean()
    denom = (x ** 2).sum()
    return np.array([(x[: len(x) - k] * x[k:]).sum() / denom for k in range(nlags + 1)])


def vif_table(X):
    """Variance inflation factors from the inverse correlation matrix."""
    X = X.loc[:, X.std() > 0]
    inv = np.linalg.pinv(np.corrcoef(X.values, rowvar=False))
    return pd.Series(np.diag(inv), index=X.columns).sort_values(ascending=False)


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
def latest_predictions(bundle, raw):
    """
    Predict the next-5-day return for the newest row of every stock in `raw`.
    `raw` must contain enough history (about a year) for the rolling features.
    """
    data, _ = build_features(raw)
    last = data.sort_values("date").groupby("symbol").tail(1)
    X = bundle["prep"].transform(last)
    out = last[["date", "symbol"]].copy()
    out["predicted_return"] = bundle["model"].predict(X)
    out["predicted_return_pct"] = out["predicted_return"] * 100
    out["rank"] = out["predicted_return"].rank(ascending=False).astype(int)
    return out.sort_values("rank").reset_index(drop=True)
