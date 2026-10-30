# Scorecard

- Holdout R2 vs mean forecast -0.0001; directional accuracy 50.1%
- Holdout mean daily IC -0.0029 (t = -0.27, 51% of days positive); shuffle-test p = 0.142
- top 10 on the holdout: return 42.1%, Sharpe 0.60, max drawdown -42.5% vs equal-weight 48.2%
- Random-pick test: p(random >= tree portfolio) = 0.218 (3 portfolio sizes tried)
- Block bootstrap, one year: P(loss) 0.37, P(beats equal-weight) 0.35

**Verdict:** No statistically reliable edge: the results cannot be told apart from luck on these tests. That is a legitimate finding; the next levers are better features and more history.
