# Baseline Pipeline — Results & Team Discussion Notes

## What this run was
A deliberately minimal linear-vs-nonlinear baseline (Linear/Logistic Regression vs.
Random Forest) on 14 hand-picked features, trained on a strict date-based split
(train: Nov 2016–Dec 2023, test: Jan 2024–Aug 2026), to check whether the current
data pipeline carries any usable signal before investing further engineering effort.

**Verdict: not yet — but for identifiable, fixable reasons, not a dead end.**

## Results summary

| Metric | Linear | Random Forest |
|---|---|---|
| Test RMSE | 0.0509 | 0.0469 |
| Test MAE | 0.0394 | 0.0355 |
| Test R² | **-0.306** | **-0.110** |
| Train R² | 0.007 | 0.129 |
| Test Accuracy | 51.9% | 51.9% |
| Precision | 0.519 | 0.519 |
| Recall | 0.991 | 1.000 |
| F1 | 0.682 | 0.684 |
| ROC-AUC | **0.483** | **0.508** |

Naive baselines (for comparison):
- Always predict "Up": 51.9% accuracy
- Predict same direction as yesterday: 79.1% accuracy *(see caveat below — not a real benchmark)*

## Key findings

**1. Both regression models score negative R² out-of-sample.**
A negative R² means the model is worse than just predicting the average
`future_return_5d` for every single row. This is the single most important number
in this report — it tells us the 14-feature baseline set does not currently explain
5-day-ahead returns better than a constant guess.

**2. Both classifiers collapsed to predicting "Up" almost every time.**
Recall near 1.0 with precision matching the base up-rate (~52%) and ROC-AUC near
0.50 means neither model learned to separate up-days from down-days — it's
exploiting the class balance, not finding signal.

**3. The 79% "predict same as yesterday" result is a target-construction artifact, not a real benchmark.**
`future_return_5d` is a rolling 5-day window recomputed every day, so consecutive
days' windows overlap on 4 of 5 days by construction. That overlap alone makes
"yesterday's label ≈ today's label" mechanically likely, independent of whether
markets are actually predictable. **Do not use this as a bar to beat** — it needs
a redesigned naive baseline (e.g. non-overlapping windows, or compare against
`future_return_1d` instead) before it means anything.

**4. Severe multicollinearity in the feature set.**
`sma_20` (VIF ≈ 12,014) and `sma_50` (VIF ≈ 11,857) are almost perfectly
collinear — using both together destabilizes the linear model's coefficients,
so the coefficient table from this run should not be over-interpreted until
this is fixed.

**5. Model agreement is misleadingly high (99.2%) — for the wrong reason.**
Linear and RF agree on 99.2% of predictions, but only because both defaulted to
predicting "Up" almost everywhere. This is not evidence of robustness.

## Root-cause read: is this the model, the features, or the target?

Following the four-question fault-analysis structure:

1. **Target definition** — likely a real contributor. 5-day-ahead direction with a
   0%-threshold split may simply be too noisy at daily granularity; worth testing
   a magnitude threshold (e.g. only count moves >1%) and a longer horizon (20-day).
2. **Missing features** — very likely a major contributor. This baseline deliberately
   excluded sentiment, surveillance (F&O ban / bulk deals), and most macro lags —
   exactly the features expected to add signal beyond generic technical indicators.
3. **Linearity** — inconclusive from this run, since RF (also shallow, `max_depth=6`)
   didn't do meaningfully better either. Can't yet credit "nonlinearity" as the fix
   until multicollinearity is resolved and a stronger nonlinear model (XGBoost, deeper
   trees) is tried.
4. **Segment-specific failure** — not yet checked; the sector/market-cap breakdown
   cells depend on `sector` / `market_cap_tier` existing in the merged panel with
   those exact column names — confirm this ran and review `accuracy_by_sector.csv`
   / `accuracy_by_market_cap.csv` before ruling this out.

## Recommended next steps for the team

**Immediate (cheap, do before adding any new data):**
- Drop `sma_50` (keep `sma_20`) to fix the multicollinearity, rerun, and see if
  the linear coefficients become sane and interpretable.
- Redefine the naive "predict same as yesterday" baseline using non-overlapping
  windows, so it's an honest comparison point.
- Review `outputs/baseline_pipeline/postraining/comparison/accuracy_by_sector.csv`
  and `accuracy_by_market_cap.csv` — check whether failure is uniform or
  concentrated in specific segments.

**Next iteration (bring back excluded data):**
- Add sentiment (`news_sentiment_score`), surveillance flags (`in_fo_ban`,
  `has_bulk_deal`), and a couple more macro lags back into the feature set —
  these were deliberately excluded from this minimal baseline and are the
  most likely source of real incremental signal.
- Try a 1-day-ahead target alongside 5-day and 20-day, to see which horizon the
  current features actually carry information about.
- Try a magnitude-thresholded direction label instead of a strict >0 split.

**Model-side (after the above):**
- Move to XGBoost/LightGBM with proper depth and regularization tuning
  (this baseline's RF was deliberately shallow/simple — not a fair test of
  "can nonlinear models do better" yet).
- Re-run VIF and the full pre-training diagnostic suite after any feature
  set change — this notebook is designed to be rerun, not a one-off.

## Folder structure produced by this run

```
outputs/baseline_pipeline/
├── pretraining/       # missing data, target distribution, naive baselines,
│                         train/test shift check, correlation, VIF
├── postraining/
│   ├── linear_model/       # metrics.json, coefficients, residuals, confusion matrix, ROC
│   ├── nonlinear_model/    # metrics.json, feature importance, residuals, confusion matrix, ROC
│   └── comparison/         # metrics table, importance comparison, sector/cap accuracy,
│                              disagreement analysis, equity curve vs Nifty
└── models/             # saved .pkl files for all 4 trained models + scaler
```

## How to rerun

```powershell
jupyter notebook notebooks\baseline_pipeline.ipynb
```

Rerun end-to-end any time the feature set, target definition, or split date changes —
every output file gets overwritten, so `outputs/baseline_pipeline/` always reflects
the most recent run. Consider copying this whole `outputs/baseline_pipeline/` folder
to a dated backup before major changes, so you can diff "before vs after" for the
team discussion rather than losing the comparison point.
