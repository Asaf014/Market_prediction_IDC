"""
Shared helpers for the training notebook and the later inference script.

Keeping these in one importable module means the exact same feature
engineering, preprocessing, calibration and signal logic is used at
training time and at inference time (no copy-paste drift).
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CLASS_ORDER = ["Sell", "Hold", "Buy"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASS_ORDER)}
SIGNAL_ORDER = ["Strong Sell", "Sell", "Hold", "Buy", "Strong Buy"]

MACRO_RET_COLS = [
    "nifty50", "nifty_bank", "sp500", "nasdaq", "dow_jones", "ftse100", "dax",
    "nikkei225", "hangseng", "shanghai", "usdinr", "dxy", "gold", "silver",
    "crude_wti", "brent_crude", "copper", "natural_gas", "india_vix", "us_vix",
    "us_10y_yield", "btc_usd",
]
LEVEL_COLS = ["india_vix", "us_vix", "us_10y_yield"]
DERIV_COLS = ["futures_premium_pct", "futures_oi_change", "pcr"]
FLAG_COLS = ["in_fo_ban", "has_bulk_deal", "has_block_deal", "has_short_selling"]
BOUNDED_COLS = [
    "rsi_14", "adx_14", "stoch_k", "stoch_d", "roc_10",
    "hist_vol_10d", "hist_vol_30d", "news_sentiment_score", "news_volume",
]
# Deliberately NOT used as features: raw price levels (non-stationary) and
# static metadata snapshots such as market_cap_tier, beta, trailing_pe,
# profit_margins (they reflect today's values broadcast over 10 years, which
# is a point-in-time leak).


def _has(df, *cols):
    return all(c in df.columns for c in cols)


def build_features(df):
    """Stationary, ratio-based features computed per symbol."""
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
    g = df.groupby("symbol", group_keys=False)

    for n in (1, 5, 10, 21, 63):
        df[f"ret_{n}d"] = g["close"].pct_change(n)

    for w in (20, 50, 200):
        col = f"sma_{w}"
        if col in df.columns:
            df[f"close_vs_sma{w}"] = df["close"] / df[col] - 1
    if _has(df, "sma_20", "sma_50"):
        df["sma20_vs_sma50"] = df["sma_20"] / df["sma_50"] - 1
    if _has(df, "ema_12", "ema_26"):
        df["ema12_vs_ema26"] = df["ema_12"] / df["ema_26"] - 1
    if _has(df, "bb_upper", "bb_lower", "bb_mid"):
        width = df["bb_upper"] - df["bb_lower"]
        df["bb_pos"] = (df["close"] - df["bb_lower"]) / width.replace(0, np.nan)
        df["bb_width"] = width / df["bb_mid"]
    if "atr_14" in df.columns:
        df["atr_pct"] = df["atr_14"] / df["close"]
    for c in ("macd", "macd_signal", "macd_hist"):
        if c in df.columns:
            df[f"{c}_pct"] = df[c] / df["close"]
    if _has(df, "hist_vol_10d", "hist_vol_30d"):
        df["vol_ratio_10_30"] = df["hist_vol_10d"] / df["hist_vol_30d"].replace(0, np.nan)

    if "volume" in df.columns:
        vol_mean = g["volume"].transform(lambda s: s.rolling(20).mean())
        df["vol_ratio_20"] = df["volume"] / vol_mean.replace(0, np.nan)
        df["log_dollar_volume"] = np.log1p(df["volume"].clip(lower=0) * df["close"])

    prev_close = g["close"].shift(1)
    df["gap_pct"] = df["open"] / prev_close - 1
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["range_pct"] = rng / df["close"]
    df["close_in_range"] = (df["close"] - df["low"]) / rng

    roll_max_63 = g["close"].transform(lambda s: s.rolling(63).max())
    roll_max_252 = g["close"].transform(lambda s: s.rolling(252, min_periods=126).max())
    roll_min_252 = g["close"].transform(lambda s: s.rolling(252, min_periods=126).min())
    df["drawdown_63d"] = df["close"] / roll_max_63 - 1
    df["dist_52w_high"] = df["close"] / roll_max_252 - 1
    df["dist_52w_low"] = df["close"] / roll_min_252 - 1

    for c in MACRO_RET_COLS:
        if c in df.columns:
            df[f"{c}_ret_1d"] = g[c].pct_change(1)
            df[f"{c}_ret_5d"] = g[c].pct_change(5)
    if _has(df, "ret_5d", "nifty50_ret_5d"):
        df["rel_nifty_5d"] = df["ret_5d"] - df["nifty50_ret_5d"]
    if _has(df, "ret_21d", "nifty50"):
        df["rel_nifty_21d"] = df["ret_21d"] - g["nifty50"].pct_change(21)

    for c in FLAG_COLS:
        if c in df.columns:
            df[c] = df[c].fillna(False).astype(int)

    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    if df["symbol"].nunique() > 20:
        by_date = df.groupby("date")
        df["ret_5d_xrank"] = by_date["ret_5d"].rank(pct=True)
        df["ret_21d_xrank"] = by_date["ret_21d"].rank(pct=True)
        if "hist_vol_30d" in df.columns:
            df["vol_xrank"] = by_date["hist_vol_30d"].rank(pct=True)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def candidate_feature_names(df):
    names = [
        "ret_1d", "ret_5d", "ret_10d", "ret_21d", "ret_63d",
        "close_vs_sma20", "close_vs_sma50", "close_vs_sma200",
        "sma20_vs_sma50", "ema12_vs_ema26", "bb_pos", "bb_width", "atr_pct",
        "macd_pct", "macd_signal_pct", "macd_hist_pct", "vol_ratio_10_30",
        "vol_ratio_20", "log_dollar_volume", "gap_pct", "range_pct",
        "close_in_range", "drawdown_63d", "dist_52w_high", "dist_52w_low",
        "rel_nifty_5d", "rel_nifty_21d", "ret_5d_xrank", "ret_21d_xrank",
        "vol_xrank", "dow", "month",
    ]
    names += BOUNDED_COLS + LEVEL_COLS + DERIV_COLS + FLAG_COLS
    names += [f"{c}_ret_{n}d" for c in MACRO_RET_COLS for n in (1, 5)]
    return [n for n in dict.fromkeys(names) if n in df.columns]


class Preprocessor:
    """Fit on TRAIN only: drops sparse/constant/collinear features, winsorizes, imputes."""

    def __init__(self, max_missing=0.40, clip_q=(0.01, 0.99), corr_thresh=0.95):
        self.max_missing = max_missing
        self.clip_q = clip_q
        self.corr_thresh = corr_thresh

    def _with_sector(self, df):
        if getattr(self, "sector_map", None) and "sector" in df.columns:
            df = df.copy()
            df["sector_code"] = df["sector"].map(self.sector_map).fillna(-1)
        return df

    def fit(self, df, features):
        self.drop_log = []
        self.sector_map = None
        if "sector" in df.columns and df["sector"].nunique() > 1:
            sectors = sorted(df["sector"].dropna().unique())
            self.sector_map = {s: i for i, s in enumerate(sectors)}
            features = list(features) + ["sector_code"]
        df = self._with_sector(df)

        X = df[list(features)].replace([np.inf, -np.inf], np.nan)

        miss = X.isna().mean()
        for c in miss[miss > self.max_missing].index:
            self.drop_log.append((c, f"missing {miss[c] * 100:.0f}% > {self.max_missing * 100:.0f}%"))
        keep = [c for c in X.columns if miss[c] <= self.max_missing]
        X = X[keep]

        const = [c for c in keep if X[c].nunique(dropna=True) <= 1]
        for c in const:
            self.drop_log.append((c, "constant"))
        keep = [c for c in keep if c not in const]
        X = X[keep]

        self.clip_cols = [c for c in keep if X[c].nunique() > 10]
        self.lower = X[self.clip_cols].quantile(self.clip_q[0])
        self.upper = X[self.clip_cols].quantile(self.clip_q[1])
        Xc = X.copy()
        Xc[self.clip_cols] = Xc[self.clip_cols].clip(lower=self.lower, upper=self.upper, axis=1)
        self.medians = Xc.median()

        corr = Xc.fillna(self.medians).corr().abs()
        tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        corr_drop = []
        for c in tri.columns:
            partners = tri.index[tri[c] > self.corr_thresh].tolist()
            if partners:
                corr_drop.append(c)
                self.drop_log.append((c, f"corr > {self.corr_thresh} with {partners[0]}"))
        self.features_ = [c for c in keep if c not in corr_drop]
        self.lower = self.lower.reindex([c for c in self.clip_cols if c in self.features_])
        self.upper = self.upper.reindex(self.lower.index)
        self.clip_cols = list(self.lower.index)
        self.medians = self.medians[self.features_]
        return self

    def transform(self, df):
        df = self._with_sector(df)
        X = df.reindex(columns=self.features_).replace([np.inf, -np.inf], np.nan)
        if self.clip_cols:
            X[self.clip_cols] = X[self.clip_cols].clip(lower=self.lower, upper=self.upper, axis=1)
        return X.fillna(self.medians)

    def report(self):
        return pd.DataFrame(self.drop_log, columns=["feature", "reason"])


class ProbCalibrator:
    """One-vs-rest probability calibration (isotonic or sigmoid), then renormalise."""

    def __init__(self, method="isotonic"):
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, proba, y, n_classes=3):
        self.models_ = []
        for k in range(n_classes):
            yk = (np.asarray(y) == k).astype(int)
            if self.method == "isotonic":
                m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                m.fit(proba[:, k], yk)
            else:
                m = LogisticRegression(C=1e6, max_iter=1000)
                m.fit(self._logit(proba[:, k]), yk)
            self.models_.append(m)
        return self

    def transform(self, proba):
        cols = []
        for k, m in enumerate(self.models_):
            if self.method == "isotonic":
                cols.append(m.predict(proba[:, k]))
            else:
                cols.append(m.predict_proba(self._logit(proba[:, k]))[:, 1])
        out = np.clip(np.column_stack(cols), 1e-6, None)
        return out / out.sum(axis=1, keepdims=True)


def to_signal(proba, strong_t=0.60, dir_t=0.45):
    """proba columns are [Sell, Hold, Buy]. Hard-coded confidence rule -> 5 tiers."""
    p_sell, p_hold, p_buy = proba[:, 0], proba[:, 1], proba[:, 2]
    out = np.full(len(proba), "Hold", dtype=object)
    buy = (p_buy >= dir_t) & (p_buy > p_sell) & (p_buy > p_hold)
    sell = (p_sell >= dir_t) & (p_sell > p_buy) & (p_sell > p_hold)
    out[buy] = "Buy"
    out[sell] = "Sell"
    out[buy & (p_buy >= strong_t)] = "Strong Buy"
    out[sell & (p_sell >= strong_t)] = "Strong Sell"
    return out


def run_inference(bundle, raw_df, only_latest=True):
    """Load-bundle-and-predict entry point, reused by the later all-stocks inference script."""
    df = build_features(raw_df)
    if only_latest:
        df = df.sort_values("date").groupby("symbol").tail(1)
    X = bundle["preprocessor"].transform(df)
    p_raw = bundle["model"].predict_proba(X)
    p = bundle["calibrator"].transform(p_raw)
    out = pd.DataFrame({
        "symbol": df["symbol"].values,
        "date": df["date"].values,
        "close": df["close"].values,
        "p_sell": p[:, 0], "p_hold": p[:, 1], "p_buy": p[:, 2],
        "confidence": p.max(axis=1),
        "signal": to_signal(p, bundle["strong_t"], bundle["dir_t"]),
    })
    if bundle.get("regressor") is not None:
        out["expected_5d_return_pct"] = bundle["regressor"].predict(X) * 100
    if "sector" in df.columns:
        out["sector"] = df["sector"].values
    return out.sort_values("p_buy", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Part 3 additions (the original functions above are unchanged so older
# bundles keep working)
# ---------------------------------------------------------------------------
EXTRA_FEATURES = [
    "ret_126d", "ret_252d", "mom_12_1", "mom_6_1", "nifty_vs_sma200", "nifty_ret_21d",
    "breadth_sma50", "breadth_ret5", "ret_126d_xrank", "mom_12_1_xrank",
    "ret_5d_vs_sector", "ret_21d_vs_sector",
]


def build_features_v2(df):
    """build_features plus longer momentum, market-regime, breadth and sector-relative features."""
    df = build_features(df)
    g = df.groupby("symbol", group_keys=False)
    for n in (126, 252):
        df[f"ret_{n}d"] = g["close"].pct_change(n)
    df["mom_12_1"] = g["close"].shift(21) / g["close"].shift(252) - 1
    df["mom_6_1"] = g["close"].shift(21) / g["close"].shift(126) - 1

    if "nifty50" in df.columns:
        nb = df.drop_duplicates("date").sort_values("date").set_index("date")["nifty50"]
        sma200 = nb.rolling(200, min_periods=100).mean()
        df["nifty_vs_sma200"] = df["date"].map(nb / sma200 - 1)
        df["mkt_up"] = (df["nifty_vs_sma200"] > 0).astype(int)
        df["nifty_ret_21d"] = df["date"].map(nb.pct_change(21))

    if df["symbol"].nunique() > 20:
        if "close_vs_sma50" in df.columns:
            df["_pos50"] = (df["close_vs_sma50"] > 0).astype(float)
            df["breadth_sma50"] = df.groupby("date")["_pos50"].transform("mean")
            df = df.drop(columns="_pos50")
        df["_pos5"] = (df["ret_5d"] > 0).astype(float)
        df["breadth_ret5"] = df.groupby("date")["_pos5"].transform("mean")
        df = df.drop(columns="_pos5")
        by_date = df.groupby("date")
        df["ret_126d_xrank"] = by_date["ret_126d"].rank(pct=True)
        df["mom_12_1_xrank"] = by_date["mom_12_1"].rank(pct=True)
        if "sector" in df.columns and df["sector"].nunique() > 1:
            df["ret_5d_vs_sector"] = df["ret_5d"] - df.groupby(["date", "sector"])["ret_5d"].transform("mean")
            df["ret_21d_vs_sector"] = df["ret_21d"] - df.groupby(["date", "sector"])["ret_21d"].transform("mean")
    return df.replace([np.inf, -np.inf], np.nan)


def candidate_feature_names_v2(df):
    base = candidate_feature_names(df)
    return base + [c for c in EXTRA_FEATURES if c in df.columns and c not in base]


def add_relative_label(df, h=5, z_t=0.5, floor=0.005):
    """Buy/Hold/Sell label on the return in EXCESS of Nifty, scaled by each stock's own volatility.

    Buy  : excess return > z_t * (daily vol * sqrt(h))  and  > floor
    Sell : excess return < -z_t * (daily vol * sqrt(h)) and  < -floor
    """
    df = df.copy()
    nb = df.drop_duplicates("date").sort_values("date").set_index("date")["nifty50"]
    df["nifty_fwd_ret"] = df["date"].map(nb.shift(-h) / nb - 1)
    df["excess_ret"] = df["future_return_5d"] - df["nifty_fwd_ret"]
    vol_col = "hist_vol_30d" if "hist_vol_30d" in df.columns else "atr_pct"
    sigma = df[vol_col].clip(lower=0.004)
    df["z_excess"] = df["excess_ret"] / (sigma * np.sqrt(h))
    lab = np.where((df["z_excess"] > z_t) & (df["excess_ret"] > floor), "Buy",
                   np.where((df["z_excess"] < -z_t) & (df["excess_ret"] < -floor), "Sell", "Hold"))
    lab = pd.Series(lab, index=df.index, dtype=object)
    lab[df["z_excess"].isna()] = np.nan
    df["label_rel"] = lab
    df["y_rel"] = df["label_rel"].map(CLASS_TO_INT)
    return df


def decide(proba, cutoff=0.0):
    """Buy/Hold/Sell with an abstain rule: a Buy or Sell call below `cutoff` confidence becomes Hold."""
    pred = proba.argmax(axis=1)
    conf_raw = proba.max(axis=1)
    final = pred.copy()
    abstain = (pred != 1) & (conf_raw < cutoff)
    final[abstain] = 1
    conf_final = proba[np.arange(len(proba)), final]
    return final, conf_final, conf_raw, abstain


def predict_bundle_proba(bundle, X):
    parts = [m.predict_proba(X) * w for m, w in zip(bundle["models"], bundle["weights"])]
    raw = np.sum(parts, axis=0) / float(sum(bundle["weights"]))
    return raw, bundle["calibrator"].transform(raw)


def run_inference_v3(bundle, raw_df, only_latest=True):
    """Part-3 bundle inference: blend -> calibrate -> Buy/Hold/Sell + confidence."""
    df = build_features_v2(raw_df)
    if only_latest:
        df = df.sort_values("date").groupby("symbol").tail(1)
    X = bundle["preprocessor"].transform(df)
    raw, p = predict_bundle_proba(bundle, X)
    final, conf_final, conf_raw, abstain = decide(p, bundle["cutoff"])
    out = pd.DataFrame({
        "symbol": df["symbol"].values, "date": df["date"].values, "close": df["close"].values,
        "p_sell": p[:, 0], "p_hold": p[:, 1], "p_buy": p[:, 2],
        "signal": np.array(CLASS_ORDER, dtype=object)[final],
        "confidence": conf_final, "top_class_confidence": conf_raw, "abstained": abstain,
        "net_score": p[:, 2] - p[:, 0],
    })
    for c in ("sector", "log_dollar_volume"):
        if c in df.columns:
            out[c] = df[c].values
    return out.sort_values("net_score", ascending=False).reset_index(drop=True)
