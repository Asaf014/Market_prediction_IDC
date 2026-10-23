"""
Long-only strategy functions.

Every strategy has the same contract:
    fn(g, params) -> pd.Series of target weights indexed by symbol
where `g` is the cross-section of ELIGIBLE (liquid enough) stocks on one rebalance date,
indexed by symbol, using only information available at that date's close.
The backtest engine handles caps, costs, next-day-open execution and cash.
Weights may sum to less than 1 (the rest stays in cash).
"""
import numpy as np
import pandas as pd

EMPTY = pd.Series(dtype=float)


def _eq(index):
    return pd.Series(1.0 / len(index), index=index) if len(index) else EMPTY


def equal_weight_universe(g, p):
    return _eq(g.index)


def model_topn(g, p):
    c = g.dropna(subset=["p_buy"])
    c = c[c["p_buy"] >= p.get("min_p", 0.0)]
    return _eq(c.nlargest(p.get("n", 10), "p_buy").index)


def model_threshold(g, p):
    c = g.dropna(subset=["p_buy", "conf_raw"])
    c = c[(c["pred_raw"] == 2) & (c["conf_raw"] >= p["cut"])]
    return _eq(c.nlargest(p.get("n_max", 25), "p_buy").index)


def model_decision(g, p):
    c = g.dropna(subset=["p_buy", "pred"])
    c = c[c["pred"] == 2]
    return _eq(c.nlargest(p.get("n_max", 25), "p_buy").index)


def model_conf_weighted(g, p):
    c = g.dropna(subset=["p_buy", "conf_raw"])
    c = c[(c["pred_raw"] == 2) & (c["conf_raw"] >= p["cut"])]
    if c.empty:
        return EMPTY
    edge = (c["p_buy"] - 1.0 / 3).clip(lower=1e-6)
    edge = edge.nlargest(p.get("n_max", 25))
    return edge / edge.sum()


def model_inv_vol(g, p):
    c = g.dropna(subset=["p_buy", "conf_raw", "hist_vol_30d"])
    c = c[(c["pred_raw"] == 2) & (c["conf_raw"] >= p["cut"])]
    c = c.loc[c.nlargest(p.get("n_max", 25), "p_buy").index]
    if c.empty:
        return EMPTY
    w = 1.0 / c["hist_vol_30d"].clip(lower=0.004)
    return w / w.sum()


def model_market_filter(g, p):
    if "mkt_up" not in g.columns or g["mkt_up"].isna().all() or g["mkt_up"].iloc[0] != 1:
        return EMPTY
    return model_topn(g, p)


def momentum_12_1(g, p):
    c = g.dropna(subset=["mom_12_1"])
    return _eq(c.nlargest(p.get("n", 20), "mom_12_1").index)


def breakout_52w(g, p):
    c = g.dropna(subset=["dist_52w_high", "vol_ratio_20"])
    c = c[(c["dist_52w_high"] >= -0.03) & (c["vol_ratio_20"] >= p.get("vr", 1.0))]
    return _eq(c.nlargest(p.get("n", 20), "dist_52w_high").index)


def trend_sma200(g, p):
    c = g.dropna(subset=["close_vs_sma200", "sma20_vs_sma50"])
    c = c[(c["close_vs_sma200"] > 0) & (c["sma20_vs_sma50"] > 0)]
    return _eq(c.nlargest(p.get("n", 30), "close_vs_sma200").index)


def rsi_reversion(g, p):
    c = g.dropna(subset=["rsi_14", "close_vs_sma200"])
    c = c[(c["rsi_14"] < p.get("rsi", 30)) & (c["close_vs_sma200"] > 0)]
    return _eq(c.nsmallest(p.get("n", 20), "rsi_14").index)


def low_vol(g, p):
    c = g.dropna(subset=["hist_vol_30d"])
    return _eq(c.nsmallest(p.get("n", 20), "hist_vol_30d").index)


def default_strategies():
    """The full grid that gets ranked on the validation window."""
    S = []

    def add(name, fn, params, family, exit_rule=None):
        S.append(dict(name=name, fn=fn, params=params, family=family, exit_rule=exit_rule))

    add("Equal-weight universe", equal_weight_universe, {}, "benchmark")
    for n in (5, 10, 20):
        add(f"Model top-{n} by P(Buy)", model_topn, {"n": n}, "model")
    for c in (0.40, 0.45, 0.50, 0.55):
        add(f"Model P(Buy)>={c:.2f}", model_threshold, {"cut": c, "n_max": 25}, "model")
    add("Model abstain-rule Buy", model_decision, {"n_max": 25}, "model")
    add("Model confidence-weighted", model_conf_weighted, {"cut": 0.40, "n_max": 25}, "model")
    add("Model inverse-vol", model_inv_vol, {"cut": 0.40, "n_max": 25}, "model")
    add("Model top-10 + market filter", model_market_filter, {"n": 10}, "model")
    add("Model top-10 + 1.5 sigma stop", model_topn, {"n": 10}, "model", {"stop_k": 1.5})
    add("Model top-10 + stop + target", model_topn, {"n": 10}, "model", {"stop_k": 1.5, "target_k": 2.0})
    add("Momentum 12-1 top-20", momentum_12_1, {"n": 20}, "classic")
    add("52-week breakout", breakout_52w, {"n": 20}, "classic")
    add("Trend (price>SMA200, SMA20>SMA50)", trend_sma200, {"n": 30}, "classic")
    add("RSI<30 reversion in uptrend", rsi_reversion, {"n": 20, "rsi": 30}, "classic")
    add("Low volatility top-20", low_vol, {"n": 20}, "classic")
    return S
