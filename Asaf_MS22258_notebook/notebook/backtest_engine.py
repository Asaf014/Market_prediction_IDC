"""
Backtest engine.

Realism choices (all deliberate):
  * Signal uses data up to the close of day t; the trade is made at the OPEN of day t+1
    and exited at the open of day t+1+H (H = holding period, 5 trading days).
  * Costs are charged on turnover (half the round-trip cost per unit traded).
  * Liquidity filter: the bottom `min_liq_pctl` of stocks by 20-day median traded value are
    not eligible, and any single position is capped at `max_weight`.
  * The rebalance grid has H possible phases. Each phase is a separate "sleeve" of
    non-overlapping holding periods and the reported result averages the sleeves,
    so a result cannot depend on which weekday the grid happened to start on.
  * Optional volatility-scaled stop / target using the path of daily lows/highs
    (stop assumed to fill first when both are touched, i.e. conservative).
"""
import numpy as np
import pandas as pd
from scipy import stats

PPY_DEFAULT = 252 / 5


def period_net(W, R, rtc):
    """W, R: (periods x symbols). Returns gross, cost, net, turnover per period."""
    R = np.nan_to_num(R)
    gross = (W * R).sum(1)
    turnover = np.empty(len(W))
    turnover[0] = W[0].sum()
    if len(W) > 1:
        drift = W[:-1] * (1 + R[:-1]) / (1 + gross[:-1])[:, None]
        turnover[1:] = np.abs(W[1:] - drift).sum(1)
    cost = turnover * rtc / 2.0
    return gross, cost, gross - cost, turnover


def recompute_net(res, rtc):
    """Combined per-period net return for a different cost assumption (no strategy rerun needed)."""
    nets = [period_net(W, R, rtc)[2] for W, R in zip(res["W_list"], res["R_list"])]
    return np.mean(nets, axis=0)


def perf_metrics(y, ppy=PPY_DEFAULT, bench=None):
    keys = ["total_return", "cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar",
            "hit_rate", "n_periods", "skew", "kurt"]
    out = {k: np.nan for k in keys}
    y = np.asarray(y, dtype=float)
    mask = ~np.isnan(y)
    b = None
    if bench is not None:
        b = np.asarray(bench, dtype=float)
        mask &= ~np.isnan(b)
        b = b[mask]
    y = y[mask]
    n = len(y)
    out["n_periods"] = n
    if n < 5:
        return out
    nav = np.cumprod(1 + y)
    sd = y.std(ddof=1)
    out["total_return"] = nav[-1] - 1
    out["cagr"] = nav[-1] ** (ppy / n) - 1 if nav[-1] > 0 else -1.0
    out["ann_vol"] = sd * np.sqrt(ppy)
    out["sharpe"] = y.mean() / sd * np.sqrt(ppy) if sd > 0 else np.nan
    dsd = np.sqrt((np.minimum(y, 0) ** 2).mean())
    out["sortino"] = y.mean() / dsd * np.sqrt(ppy) if dsd > 0 else np.nan
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    out["max_drawdown"] = (nav / peak - 1).min()
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else np.nan
    out["hit_rate"] = (y > 0).mean()
    out["skew"] = stats.skew(y)
    out["kurt"] = stats.kurtosis(y, fisher=False)
    if b is not None:
        var_b = b.var(ddof=1)
        ex = y - b
        nb = np.cumprod(1 + b)
        out["excess_total"] = nav[-1] / nb[-1] - 1
        sd_ex = ex.std(ddof=1)
        out["info_ratio"] = ex.mean() / sd_ex * np.sqrt(ppy) if sd_ex > 0 else np.nan
        out["tracking_error"] = sd_ex * np.sqrt(ppy)
        if var_b > 0:
            lr = stats.linregress(b, y)
            out["beta"] = lr.slope
            out["alpha_ann"] = lr.intercept * ppy
            out["alpha_t"] = lr.intercept / lr.intercept_stderr if lr.intercept_stderr > 0 else np.nan
    return out


def deflated_sharpe(sr_obs, sr_trials, n_obs, skew, kurt):
    """Deflated Sharpe ratio (Bailey & Lopez de Prado). All Sharpes are per-period (not annualised).
    Returns (probability the true Sharpe is > 0 after adjusting for how many strategies were tried, SR0)."""
    sr_trials = np.asarray(sr_trials, dtype=float)
    sr_trials = sr_trials[~np.isnan(sr_trials)]
    n_trials = max(len(sr_trials), 2)
    var_sr = np.var(sr_trials, ddof=1) if len(sr_trials) > 1 else 0.0
    emc = 0.5772156649
    sr0 = np.sqrt(var_sr) * ((1 - emc) * stats.norm.ppf(1 - 1.0 / n_trials)
                             + emc * stats.norm.ppf(1 - 1.0 / (n_trials * np.e)))
    denom = np.sqrt(max(1 - skew * sr_obs + (kurt - 1) / 4.0 * sr_obs ** 2, 1e-9))
    z = (sr_obs - sr0) * np.sqrt(max(n_obs - 1, 1)) / denom
    return float(stats.norm.cdf(z)), float(sr0)


class Backtester:
    def __init__(self, panel, H=5, round_trip_cost=0.004, max_weight=0.20, min_liq_pctl=0.2):
        self.H, self.rtc, self.max_w, self.min_liq = H, round_trip_cost, max_weight, min_liq_pctl
        p = panel.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
        g = p.groupby("symbol")
        p["entry_open"] = g["open"].shift(-1)
        p["exit_open"] = g["open"].shift(-(H + 1))
        p["exec_ret"] = p["exit_open"] / p["entry_open"] - 1
        p["_fwd_low"] = g["low"].transform(lambda s: s[::-1].rolling(H, min_periods=H).min()[::-1].shift(-1))
        p["_fwd_high"] = g["high"].transform(lambda s: s[::-1].rolling(H, min_periods=H).max()[::-1].shift(-1))
        p["fwd_low_ratio"] = p["_fwd_low"] / p["entry_open"] - 1
        p["fwd_high_ratio"] = p["_fwd_high"] / p["entry_open"] - 1
        p["dv"] = p["close"] * p["volume"]
        p["dv20"] = p.groupby("symbol")["dv"].transform(lambda s: s.rolling(20, min_periods=5).median())
        if p["symbol"].nunique() >= 20 and min_liq_pctl > 0:
            p["liq_rank"] = p.groupby("date")["dv20"].rank(pct=True)
            p["eligible"] = (p["liq_rank"] >= min_liq_pctl).fillna(False)
        else:
            p["eligible"] = True
        p["eligible"] = p["eligible"].astype(bool)
        self.p = p.drop(columns=["_fwd_low", "_fwd_high", "dv"])
        nb = self.p.drop_duplicates("date").set_index("date")["nifty50"].sort_index() \
            if "nifty50" in self.p.columns else None
        self.nifty_exec = (nb.shift(-(H + 1)) / nb.shift(-1) - 1) if nb is not None else None
        self.symbols = sorted(self.p["symbol"].unique())
        self.sym_pos = pd.Index(self.symbols)
        self.rules = {}
        self._cov = self.p.groupby("date")["exec_ret"].apply(lambda s: s.notna().mean()).to_dict()
        self._build_groups()

    def _build_groups(self):
        self.by_date = {d: sub.set_index("symbol") for d, sub in self.p.groupby("date")}

    def rule_key(self, rule):
        if not rule:
            return "exec_ret"
        key = f"eff_s{rule.get('stop_k')}_t{rule.get('target_k')}"
        if key not in self.p.columns:
            sig = self.p["hist_vol_30d"].clip(lower=0.004) * np.sqrt(self.H)
            r = self.p["exec_ret"].copy()
            breached = pd.Series(False, index=self.p.index)
            if rule.get("stop_k"):
                stop = rule["stop_k"] * sig
                breached = self.p["fwd_low_ratio"] <= -stop
                r = r.where(~breached, -stop)
            if rule.get("target_k"):
                tgt = rule["target_k"] * sig
                hit = (self.p["fwd_high_ratio"] >= tgt) & ~breached
                r = r.where(~hit, tgt)
            self.p[key] = r
            self._build_groups()
        return key

    def _clean(self, w):
        if w is None or len(w) == 0:
            return pd.Series(dtype=float)
        w = w[w.notna() & (w > 0)]
        if w.empty:
            return w
        w = w.clip(upper=self.max_w)
        if w.sum() > 1:
            w = w / w.sum()
        return w

    def run(self, strat, start, end):
        H = self.H
        key = self.rule_key(strat.get("exit_rule"))
        dates = sorted(d for d in self.by_date if start <= d <= end and self._cov.get(d, 0) > 0.5)
        if len(dates) < H * 4:
            return None
        S = len(self.symbols)
        W_list, R_list, E_list, rd_list = [], [], [], []
        for o in range(H):
            rd = dates[o::H]
            K = len(rd)
            W = np.zeros((K, S)); R = np.zeros((K, S)); E = np.zeros((K, S), dtype=bool)
            for k, d in enumerate(rd):
                g = self.by_date[d]
                idx = self.sym_pos.get_indexer(g.index)
                R[k, idx] = g[key].values
                E[k, idx] = g["eligible"].values
                elig = g[g["eligible"]]
                if len(elig):
                    w = self._clean(strat["fn"](elig, strat["params"]))
                    if len(w):
                        W[k, self.sym_pos.get_indexer(w.index)] = w.values
            W_list.append(W); R_list.append(R); E_list.append(E); rd_list.append(rd)
        Kmin = min(len(r) for r in rd_list)
        W_list = [W[:Kmin] for W in W_list]
        R_list = [R[:Kmin] for R in R_list]
        E_list = [E[:Kmin] for E in E_list]
        outs = [period_net(W, R, self.rtc) for W, R in zip(W_list, R_list)]
        net_by_offset = np.array([o[2] for o in outs])
        nifty = None
        if self.nifty_exec is not None:
            nifty = np.mean([self.nifty_exec.reindex(rd[:Kmin]).values for rd in rd_list], axis=0)
        return dict(
            name=strat["name"], family=strat.get("family"), dates=pd.DatetimeIndex(rd_list[0][:Kmin]),
            gross=np.mean([o[0] for o in outs], axis=0), cost=np.mean([o[1] for o in outs], axis=0),
            net=net_by_offset.mean(0), turnover=np.mean([o[3] for o in outs], axis=0),
            n_pos=np.mean([(W > 0).sum(1) for W in W_list], axis=0),
            exposure=np.mean([W.sum(1) for W in W_list], axis=0),
            net_by_offset=net_by_offset, nifty=nifty,
            W_list=W_list, R_list=R_list, E_list=E_list, symbols=self.symbols,
        )
