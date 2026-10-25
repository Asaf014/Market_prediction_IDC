# Indian Stock Prediction: Buy / Hold / Sell with Confidence

Predicts, for ~200 NSE stocks (Nifty 200), whether a stock will **beat or lag the Nifty over the next 5 trading days**, and outputs **Buy / Hold / Sell with a calibrated confidence**. Built with free data only (yfinance, NSE archives, GDELT).

## Result in one paragraph

The model has a **small but statistically detectable stock-ranking skill** (mean daily rank IC 0.037, t = 5.4, beats a shuffled-score null). It does **not** turn that into a reliable trading edge: the hard Buy/Sell labels fire on only ~3% of rows (97% Hold), holdout macro F1 is 0.221 (random 0.333), and the best validation-selected strategy returned 9.7% on the 2024+ holdout against 45.4% for simply holding the equal-weight universe. The scorecard verdict is therefore *"no statistically reliable edge"*. That is an honest, documented result, not a hidden failure.

| Check (holdout 2024+) | Value |
|---|---|
| Daily rank IC (P(Buy) − P(Sell) vs excess return) | 0.0365, t = 3.36, 63% of days positive |
| ROC-AUC, one-vs-rest | 0.572 |
| Macro F1 vs baselines | 0.221 vs random 0.333, majority 0.214, relative momentum 0.323 |
| Headline strategy (top-10 + market filter) | +9.7%, Sharpe 0.42, max drawdown −12% |
| Equal-weight universe | +45.4% |
| Monte Carlo, 1 year | P(loss) 0.35, P(beat equal-weight) 0.17 |

## How it works

1. **Data** (`01_data_creation.ipynb`): prices, indicators, macro, metadata and surveillance data merged into one stock-by-day panel (440,549 rows, 200 stocks).
2. **Label**: excess return over Nifty, divided by the stock's own `daily volatility × √5`. Buy if z > +0.5 and excess > 0.5%; Sell if z < −0.5 and excess < −0.5%; else Hold (≈ 27% / 47% / 26% Buy/Hold/Sell). This removes market direction and makes the threshold fair for calm and volatile stocks.
3. **Features**: 95 kept of 104 candidates (stationary ratios and returns; static snapshot fundamentals deliberately excluded to avoid look-ahead).
4. **Training** (`03_final_pipeline.ipynb`): XGBoost, LightGBM and Random Forest, walk-forward by year with a 7-day embargo; predictions are out-of-sample and blended. Tuning gave no CV gain (0.3791 vs 0.3792), so defaults were kept.
5. **Calibration and abstain rule**: probabilities are calibrated on earlier out-of-sample years; a Buy/Sell call below the confidence cutoff becomes Hold.
6. **Evaluation**: baselines, IC with shuffle test, quintile spreads, segment breakdowns, walk-forward stability.
7. **Strategies and Monte Carlo**: 18 long-only strategies, next-open execution, costs, liquidity limits, five phase-shifted sleeves, deflated Sharpe; selection on 2020–2023, one run on the holdout; shuffle null, block bootstrap, regime simulation, volatility-clustering simulation, skill-uncertainty and stress tests.
8. **Inference**: `final_bundle.pkl` + `run_inference_v3()` give latest signals for all stocks; a forward log (`data/forward_log/signals_log.csv`) records each day's calls for genuine live scoring.

## Honest findings and limitations

- **Why 97% Hold:** Hold is the largest class, so after calibration its probability almost always tops Buy/Sell. The signal lives in the *ranking* (P(Buy) − P(Sell)), not in the argmax label.
- **Statistical vs economic edge:** ranking skill is significant, but it did not beat buy-and-hold after costs in the holdout.
- **Survivorship bias:** the universe is today's Nifty 200, which flatters every backtest; compare against the equal-weight universe, not against zero.
- **Holdout reuse:** 2024+ was looked at in earlier single-stock experiments. The genuinely fresh test is the forward log.
- **Data freshness:** latest signals are as of 2026-08-27. Re-run the fetch scripts, then section 10 of the notebook, to extend.

## Files

| File | Purpose |
|---|---|
| `notebook/01_data_creation.ipynb` | Build the labelled dataset |
| `notebook/02_training_eda_pipeline.ipynb` | Single-stock (Reliance) baseline and diagnostics |
| `notebook/03_final_pipeline.ipynb` | Full pipeline: training, evaluation, strategies, Monte Carlo, interactive charts |
| `feature_utils.py` | Features, relative label, preprocessing, calibration, inference |
| `strategies.py`, `backtest_engine.py`, `monte_carlo.py` | Strategy library, backtester, simulations |
| `data/model/final_pipeline/` | All outputs: charts, CSVs, `interactive/*.html`, `final_bundle.pkl`, `SCORECARD.md` |

## Run it

```powershell
pip install -r requirements.txt   # plus: plotly lightgbm
cd Asaf_MS22258_notebook\notebook
jupyter notebook 03_final_pipeline.ipynb   # set FAST_MODE = True first for a quick check
```

## Next steps

Improve features (delivery %, earnings calendar, longer derivatives history), try a cross-sectional ranking objective instead of 3-class labels, set confidence cutoffs from quantiles, and let the forward log accumulate for a clean out-of-sample verdict.

*Educational project. Not financial advice.*
