# Indian Stock Market Prediction — Project README

## 1. Objectives

**Primary objective:** build a multi-asset prediction pipeline for Nifty 100/200
stocks that combines technical indicators, sentiment, macro/global market data,
and India-specific surveillance signals to output a directional buy/hold/sell
indicator with an estimated future price-change magnitude.

**Secondary objectives (what makes this an "advanced" project, not a template):**
- Demonstrate a full escalation of modeling sophistication: classical linear
  models → gradient-boosted trees → deep learning (LSTM/Transformer) → optionally
  graph-based and reinforcement-learning models.
- Build an honest, reproducible pipeline with explicit pre/post-training analysis
  at every stage, so every modeling decision is backed by evidence, not assumption.
- Ship a working local website that serves live-style predictions and
  periodically retrains itself on new data — a genuine end-to-end ML system,
  not just a notebook.
- Use 100% free data sources, given project constraints (no trading account
  API access, no paid data vendor).

**Explicitly out of scope (and why):**
- 1-second tick data / all ~2000 NSE stocks — no free source exists at this
  granularity/breadth; scoped down to Nifty 100/200 at daily (+ short-window
  1-min) resolution instead.
- Live brokerage execution — this is a prediction/signal system, not a trading
  bot; no order placement.

## 2. Problems identified so far (baseline run findings)

The baseline pipeline (`notebooks/baseline_pipeline.ipynb`) was built specifically
to surface these problems early, before investing in the advanced pipeline.
Results are in `outputs/baseline_pipeline/README.md`; summarized here:

| # | Problem | Evidence | Severity |
|---|---|---|---|
| 1 | Negative test R² on both linear and RF regression | Linear R² = -0.31, RF R² = -0.11 | High — current features don't beat a constant-mean guess |
| 2 | Classifiers collapsed to predicting "Up" almost always | Recall ≈1.0, ROC-AUC ≈0.48-0.51 | High — no real directional signal learned |
| 3 | Severe multicollinearity among technical indicators | VIF: sma_20 ≈ 12,014, sma_50 ≈ 11,857 | High — invalidates linear coefficient interpretation |
| 4 | Naive "predict same as yesterday" baseline (79% acc.) is a target-construction artifact | Overlapping 5-day rolling windows on consecutive days | Medium — misleading if used as a benchmark |
| 5 | Baseline deliberately excluded sentiment, surveillance, most macro lags | By design, to isolate whether generic technical indicators alone carry signal | Medium — expected, not a bug |
| 6 | Market cap tier computed once, using current data, broadcast across 10 years of history | Documented in preprocessing notebook, section 9 | Medium — point-in-time leakage risk for that one column |
| 7 | Sentiment and surveillance data have short/thin history (limited by free-tier API windows and how long fetch scripts have been running) | NewsAPI 30-day cap; surveillance depends on days the fetch scripts have run | Medium — improves automatically over time if scripts run on schedule |
| 8 | NSE endpoints for surveillance data (ASM, bhavcopy variants) are undocumented and unstable | fetch_surveillance_data.py required rework mid-project | Low — workaround in place (F&O ban + bulk/block/short deals via `nse` package) |

## 3. Fixes — mapped to each problem

| # | Fix | Where it happens |
|---|---|---|
| 1, 2 | Add back sentiment, surveillance flags, and additional macro lags/derived features; test 1-day and 20-day horizons alongside 5-day; try a magnitude-thresholded direction label instead of strict >0 | Feature engineering step, before next model run |
| 3 | Drop `sma_50` (keep `sma_20`), or replace raw SMAs with ratio features (`close/sma_20 - 1`) which are far less collinear by construction | Preprocessing / feature engineering |
| 4 | Redefine naive baseline using non-overlapping target windows, or compare against `future_return_1d` for the "yesterday" comparison | Pretraining diagnostics cell |
| 5 | Deliberate baseline scope — resolved by design once advanced pipeline includes full feature set | Advanced pipeline feature set |
| 6 | Document as known limitation (already done); optionally recompute market cap tier per historical date if shares-outstanding history is sourced later | Preprocessing notebook, explicitly flagged |
| 7 | Keep fetch scripts running on a schedule (Task Scheduler) so surveillance/sentiment history accumulates day over day — the pipeline is designed to build its own training history over time | Ongoing, via scheduled scripts |
| 8 | Already mitigated: F&O ban list works directly; bulk/block/short deals via the `nse` package's documented `bulkdeals()` method | `scripts/fetch_surveillance_data.py` |

## 4. Model plan

Escalating in complexity, each stage justified by what the previous stage's
diagnostics show — not added just because "more advanced is better":

| Stage | Models | Purpose |
|---|---|---|
| 0 — Baseline (done) | Linear/Logistic Regression, Random Forest | Sanity-check that features carry any signal at all; establish honest naive baselines |
| 1 — Classical ML | XGBoost / LightGBM, tuned with Optuna | Test whether gradient-boosted trees capture nonlinear/interaction effects the baseline missed |
| 2 — Deep learning (sequence models) | LSTM / GRU with attention | Model temporal dependencies directly, using a proper (stock, time, feature) sequence input rather than a flattened row-per-day table |
| 3 — Deep learning (transformer-based) | Temporal Fusion Transformer or PatchTST | State-of-the-art multi-horizon forecasting; separates static, known-future, and observed time-varying inputs (sector/macro/technical) natively |
| 4 — Optional advanced tier | Graph Neural Network (stocks as nodes, sector/correlation as edges); Reinforcement Learning agent (DQN/PPO) for direct buy/hold/sell policy | Cross-sectional / relational modeling and direct policy learning, if time permits after stages 0-3 are solid |
| Supporting techniques throughout | GARCH (volatility forecasting feature), HMM (market regime detection feature), SHAP (explainability on top of XGBoost), MC Dropout / deep ensembles (prediction uncertainty) | Layered in wherever they strengthen a given stage, not as separate standalone stages |

Each stage gets the same pre/post-training diagnostic treatment as the baseline
(metrics, residuals, feature importance, segment-level accuracy, equity curve)
so results are always comparable stage-to-stage, in matching output folders
(`outputs/<stage_name>/`, mirroring `outputs/baseline_pipeline/`'s structure).

## 5. Pipeline architecture (end to end)

```
                    ┌─────────────────────────┐
                    │   DATA COLLECTION       │
                    │  (scripts/, scheduled)  │
                    │  stocks, macro, metadata,│
                    │  surveillance, sentiment │
                    └───────────┬─────────────┘
                                ▼
                    ┌─────────────────────────┐
                    │   PREPROCESSING          │
                    │ (01_preprocessing.ipynb) │
                    │ clean → calendar-align → │
                    │ merge → point-in-time    │
                    │ checks → target creation │
                    └───────────┬─────────────┘
                                ▼
                  data/processed/master_dataset.parquet
                                │
              ┌─────────────────┼─────────────────┐
              ▼                 ▼                 ▼
     ┌─────────────────┐ ┌──────────────┐ ┌──────────────────┐
     │ EDA / PCA / LDA  │ │  BASELINE    │ │  TENSOR BUILDER    │
     │  (insight,       │ │  PIPELINE    │ │ (stock, time,       │
     │  feature review) │ │ (done)       │ │  feature) — for     │
     └─────────────────┘ └──────┬───────┘ │  deep learning input │
                                 ▼          └──────────┬──────────┘
                       ┌──────────────────┐            ▼
                       │  ADVANCED MODELS  │◄───────────┘
                       │ XGBoost → LSTM/   │
                       │ Transformer → GNN/│
                       │ RL (as scoped)    │
                       └────────┬─────────┘
                                ▼
                    ┌─────────────────────────┐
                    │  MODEL REGISTRY          │
                    │  outputs/<stage>/models/ │
                    │  (versioned .pkl / .pt)  │
                    └───────────┬─────────────┘
                                ▼
                    ┌─────────────────────────┐
                    │  FASTAPI INFERENCE       │
                    │  BACKEND (localhost)     │
                    │  serves latest model,    │
                    │  live-style predictions  │
                    └───────────┬─────────────┘
                                ▼
                    ┌─────────────────────────┐
                    │  FRONTEND DASHBOARD      │
                    │  live predictions +      │
                    │  buy/hold/sell indicator │
                    └─────────────────────────┘
                                ▲
                    ┌───────────┴─────────────┐
                    │  SCHEDULED RETRAIN JOB   │
                    │  (APScheduler / cron)    │
                    │  re-runs data collection │
                    │  → preprocessing →       │
                    │  retrain → hot-swap model│
                    └─────────────────────────┘
```

**Key design principle carried through every stage:** date-based train/test
splits only (never random shuffle), explicit point-in-time correctness checks,
and every model stage produces the same diagnostic artifact set so stages are
directly comparable — this is what turns "we tried a fancier model" into
"here's the evidence for why the fancier model was needed."

## 6. Current repo structure

```
IDC/
├── README.md                          <- this file
├── requirements.txt
├── data/
│   ├── raw/            (stocks, macro, metadata, surveillance, sentiment)
│   ├── interim/
│   └── processed/       master_dataset.parquet
├── scripts/              all data collection + notebook-builder scripts
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   └── baseline_pipeline.ipynb
├── outputs/
│   └── baseline_pipeline/
│       ├── pretraining/
│       ├── postraining/{linear_model, nonlinear_model, comparison}
│       ├── models/
│       └── README.md
├── src/
│   ├── data_collection/
│   ├── preprocessing/
│   ├── features/
│   ├── models/          (next: xgboost, deep learning stages go here)
│   └── backend/          (next: FastAPI inference + retrain scheduler)
└── models_saved/
```

## 7. Immediate next steps (in order)

1. Apply the cheap fixes from Section 3, row 1-3 (drop `sma_50`, redefine naive
   baseline, add ratio-based indicator features) and rerun `baseline_pipeline.ipynb`.
2. Expand the feature set to include sentiment and surveillance columns, rerun,
   and compare against the current baseline using the same metrics/plots —
   first real evidence of whether these categories add value.
3. Build `outputs/xgboost_pipeline/` following the same pre/post structure,
   with Optuna hyperparameter tuning.
4. Build the tensor-conversion step (stock, time, feature) needed for the
   LSTM/Transformer stage.
5. Scaffold the FastAPI backend + scheduled retrain job once a model stage is
   good enough to be worth serving.