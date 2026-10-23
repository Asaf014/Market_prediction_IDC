"""
Monte Carlo toolkit. Two different questions, two different families of methods:

 1. "Is it better than luck?"            -> shuffle nulls (shuffle_null, ic_null)
 2. "What range of outcomes to expect?"   -> informed resampling that keeps the structure of the data:
      * stationary block bootstrap        (keeps streaks / volatility clustering)
      * i.i.d. date bootstrap             (block length 1, the naive comparison)
      * regime simulation                 (Markov chain over market regimes, empirical returns inside each)
      * filtered historical simulation    (EWMA volatility clustering + fat-tailed standardised residuals)
      * skill-uncertainty paths           (the true edge itself is drawn from its estimation error)
      * stress tests                      (cost multipliers, beta-implied market shocks, worst historical periods)

None of these can create information the data does not contain. Run them on OUT-OF-SAMPLE returns only.
"""
import numpy as np
import pandas as pd
from backtest_engine import period_net, recompute_net


def _nav_stats(paths):
    nav = np.cumprod(1 + paths, axis=1)
    start = np.ones((paths.shape[0], 1))
    peak = np.maximum.accumulate(np.concatenate([start, nav], axis=1), axis=1)[:, 1:]
    return nav, nav[:, -1] - 1, (nav / peak - 1).min(axis=1)


def summarize(paths, bench_paths=None, name=""):
    nav, final, mdd = _nav_stats(paths)
    q05 = np.percentile(final, 5)
    out = dict(name=name, nav=nav, pct=np.percentile(nav, [5, 25, 50, 75, 95], axis=0), final=final, mdd=mdd,
               p_loss=float((final < 0).mean()), median_final=float(np.median(final)), p05_final=float(q05),
               es5=float(final[final <= q05].mean()), median_mdd=float(np.median(mdd)),
               p_dd20=float((mdd < -0.20).mean()))
    if bench_paths is not None:
        _, bf, _ = _nav_stats(bench_paths)
        out["p_beat_bench"] = float((final > bf).mean())
        out["bench_final"] = bf
    return out


def bootstrap_indices(T, n_sims, n, L, rng):
    """Stationary block bootstrap indices (Politis-Romano). L = mean block length; L=1 is the i.i.d. bootstrap."""
    idx = np.empty((n_sims, n), dtype=int)
    idx[:, 0] = rng.integers(T, size=n_sims)
    new = rng.random((n_sims, n)) < (1.0 / max(L, 1))
    starts = rng.integers(T, size=(n_sims, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def block_bootstrap(y, bench, n_sims, n, L, rng):
    idx = bootstrap_indices(len(y), n_sims, n, L, rng)
    return y[idx], (bench[idx] if bench is not None else None)


def regime_simulation(y, regimes, n_sims, n, rng, n_states=3):
    regimes = np.asarray(regimes, dtype=int)
    P = np.full((n_states, n_states), 1e-3)
    for a, b in zip(regimes[:-1], regimes[1:]):
        P[a, b] += 1
    P = P / P.sum(1, keepdims=True)
    pools = [y[regimes == s] if (regimes == s).sum() >= 3 else y for s in range(n_states)]
    cum = P.cumsum(1)
    states = np.empty((n_sims, n), dtype=int)
    states[:, 0] = regimes[-1]
    for t in range(1, n):
        u = rng.random(n_sims)
        states[:, t] = np.minimum((u[:, None] > cum[states[:, t - 1]]).sum(1), n_states - 1)
    paths = np.empty((n_sims, n))
    for s in range(n_states):
        m = states == s
        paths[m] = rng.choice(pools[s], size=int(m.sum()))
    return paths, P, pools


def fhs_paths(y, n_sims, n, rng, lam=0.94):
    """Filtered historical simulation: EWMA volatility + bootstrapped standardised residuals."""
    y = np.asarray(y, dtype=float)
    mu = y.mean()
    e = y - mu
    s2 = np.empty(len(y))
    s2[0] = max(e.var(), 1e-10)
    for t in range(1, len(y)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * e[t - 1] ** 2
    z = e / np.sqrt(np.maximum(s2, 1e-12))
    z = z[np.isfinite(z)]
    sig2 = np.full(n_sims, lam * s2[-1] + (1 - lam) * e[-1] ** 2)
    paths = np.empty((n_sims, n))
    for t in range(n):
        et = np.sqrt(sig2) * rng.choice(z, size=n_sims)
        paths[:, t] = mu + et
        sig2 = lam * sig2 + (1 - lam) * et ** 2
    return paths


def skill_uncertainty_paths(y, n_sims, n, L, rng):
    """Each path first draws a 'true' mean return from the estimation error of the sample mean."""
    T = len(y)
    mu = y.mean()
    se = y.std(ddof=1) / np.sqrt(T)
    mu_draw = rng.normal(mu, se, size=n_sims)
    idx = bootstrap_indices(T, n_sims, n, L, rng)
    return (y - mu)[idx] + mu_draw[:, None], mu_draw


def edge_curve(y, multipliers, n_sims, n, L, rng):
    """P(profit over the horizon) if the true edge were only a fraction of what was measured."""
    mu = y.mean()
    idx = bootstrap_indices(len(y), n_sims, n, L, rng)
    resid = (y - mu)[idx]
    rows = []
    for m in multipliers:
        _, final, mdd = _nav_stats(resid + m * mu)
        rows.append(dict(edge_multiplier=m, p_profit=float((final > 0).mean()),
                         median_final=float(np.median(final)), median_mdd=float(np.median(mdd))))
    return pd.DataFrame(rows)


def shuffle_null(res, rtc, n_sims, rng, ppy):
    """Keep each date's weight profile (how many names, how concentrated) but assign the weights to
    RANDOM eligible stocks. Costs are charged the same way. Gives the distribution of what 'no skill' earns."""
    obs = recompute_net(res, rtc)
    obs_final = float(np.prod(1 + obs) - 1)
    obs_sharpe = float(obs.mean() / obs.std(ddof=1) * np.sqrt(ppy)) if obs.std(ddof=1) > 0 else np.nan
    prepared = []
    for W, R, E in zip(res["W_list"], res["R_list"], res["E_list"]):
        prepared.append((-np.sort(-W, axis=1), R, E))
    finals = np.empty(n_sims)
    sharpes = np.empty(n_sims)
    for i in range(n_sims):
        nets = []
        for ws, R, E in prepared:
            keys = rng.random(ws.shape)
            keys[~E] = np.inf
            ranks = keys.argsort(1).argsort(1)
            Wn = np.take_along_axis(ws, ranks, axis=1)
            nets.append(period_net(Wn, R, rtc)[2])
        y = np.mean(nets, axis=0)
        finals[i] = np.prod(1 + y) - 1
        sd = y.std(ddof=1)
        sharpes[i] = y.mean() / sd * np.sqrt(ppy) if sd > 0 else np.nan
    return dict(obs_final=obs_final, obs_sharpe=obs_sharpe, null_final=finals, null_sharpe=sharpes,
                p_final=float((finals >= obs_final).mean()), p_sharpe=float(np.nanmean(sharpes >= obs_sharpe)))


def ic_null(score, ret, n_sims, rng, min_valid=8):
    """score, ret: DataFrames (date x symbol). Shuffle scores across stocks within each date."""
    valid = (score.notna() & ret.notna())
    keep = valid.sum(1) >= min_valid
    S = score[keep].rank(axis=1).to_numpy(dtype=float)
    Rr = ret[keep].rank(axis=1).to_numpy(dtype=float)
    V = valid[keep].to_numpy()
    order = np.argsort(~V, axis=1, kind="stable")
    nvalid = V.sum(1)

    def center(M):
        M = np.where(V, M, np.nan)
        M = M - np.nanmean(M, axis=1, keepdims=True)
        return np.nan_to_num(M)

    S, Rr = center(S), center(Rr)
    S_sorted = np.take_along_axis(S, order, axis=1)
    R_sorted = np.take_along_axis(Rr, order, axis=1)
    denom = np.sqrt((S_sorted ** 2).sum(1) * (R_sorted ** 2).sum(1))
    denom[denom == 0] = np.nan
    obs_series = (S_sorted * R_sorted).sum(1) / denom
    obs = float(np.nanmean(obs_series))
    cols = np.arange(S.shape[1])[None, :]
    nulls = np.empty(n_sims)
    for i in range(n_sims):
        keys = rng.random(S.shape)
        keys[cols >= nvalid[:, None]] = np.inf
        perm = keys.argsort(1)
        Sp = np.take_along_axis(S_sorted, perm, axis=1)
        nulls[i] = np.nanmean((Sp * R_sorted).sum(1) / denom)
    return dict(obs=obs, nulls=nulls, p=float((nulls >= obs).mean()), obs_series=pd.Series(obs_series, index=score[keep].index))


def stress_table(res, bench_y, rtc, ppy, cost_mults=(0, 0.5, 1, 2, 3), shocks=(-0.10, -0.20)):
    rows = []
    for m in cost_mults:
        y = recompute_net(res, rtc * m)
        sd = y.std(ddof=1)
        rows.append(dict(scenario=f"costs x{m:g}", total_return_pct=(np.prod(1 + y) - 1) * 100,
                         sharpe=y.mean() / sd * np.sqrt(ppy) if sd > 0 else np.nan))
    y = recompute_net(res, rtc)
    b = np.asarray(bench_y, dtype=float)
    ok = ~np.isnan(b) & ~np.isnan(y)
    beta = np.cov(y[ok], b[ok])[0, 1] / b[ok].var(ddof=1) if ok.sum() > 5 and b[ok].var(ddof=1) > 0 else np.nan
    for sh in shocks:
        rows.append(dict(scenario=f"one-period market shock {sh:.0%} (beta {beta:.2f})", total_return_pct=beta * sh * 100,
                         sharpe=np.nan))
    worst = np.argsort(np.where(ok, b, np.inf))[:5]
    rows.append(dict(scenario="avg of 5 worst benchmark periods (actual)", total_return_pct=float(np.mean(y[worst]) * 100),
                     sharpe=np.nan))
    rows.append(dict(scenario="benchmark in those same periods", total_return_pct=float(np.mean(b[worst]) * 100), sharpe=np.nan))
    return pd.DataFrame(rows)
