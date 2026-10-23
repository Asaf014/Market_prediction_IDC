# Final pipeline scorecard

- Holdout macro F1 0.221 (random baseline 0.333, majority 0.214, relative momentum 0.323)
- Holdout ROC-AUC (one-vs-rest) 0.572; mean daily IC 0.0365 (t = 3.36, 63% of days positive)
- IC shuffle-test p-value over validation + holdout: 0.000
- Headline strategy 'Model top-10 + market filter' on the holdout: return 9.7%, Sharpe 0.42, max drawdown -12.0%, vs equal-weight 45.4%
- Random-pick null: p(random >= observed) = 0.000; deflated Sharpe on validation = 0.74; validation-vs-holdout rank correlation nan
- Monte Carlo (block bootstrap, 1 year): P(loss) 0.35, P(beat equal-weight) 0.17; P(true edge <= 0) 0.24

**Verdict:** No statistically reliable edge: the signal is not clearly distinguishable from luck on these tests. That is a legitimate, documented result; the next levers are label design, features, and accumulating the fresh/forward holdout.

Outputs: `c:\Users\asafa\Desktop\IDC\Asaf_MS22258_notebook\data\model\final_pipeline`
