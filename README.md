# Project 3: Gold price prediction from news headlines

Predict gold futures (GC:CMX) price moves using features extracted from gold news headlines, recommend a trading
strategy, and test its profitability after trading fees.

## Team workflow (relay)

| Stage | Owner | Notebook / output |
|---|---|---|
| 1. Data foundation: clean prices and headlines, price features, target, train/test split | Person 1 | `person1_data_foundation.ipynb` |
| 2. News features: sentiment polarity and subjectivity, backward/forward-looking classifier | Person 2 | `person2_news_features.py` |
| 3. Model: train, evaluate against baselines | Person 3 | `person3_model.ipynb` |
| 4. Trading strategy and backtest net of fees | Person 4 | `person4_backtest.py` |

## Repo layout

```
data/       raw input files (gold prices, news headlines)
outputs/    hand-off files produced by each stage
*.ipynb     one notebook per stage
```

## Stage 1 outputs (`outputs/`)

| File | Contents |
|---|---|
| `model_base.csv` | One row per trading day: price features, targets (1/5/10-day future return and up/down), `split` (train / embargo / test) |
| `headlines_clean.csv` | Cleaned headlines with `date`, `trading_date` (first trading day on or after the headline), `is_weekend` |
| `prices_clean.csv` | Full daily OHLC price history |

Key decisions (all configurable in the first code cell of the notebook): primary target is the 5-trading-day future
return; train through 2016-12-31, test from 2017-01-01, with a 10-day embargo at the boundary.

## Stage 3 outputs (`outputs/`)

| File | Contents |
|---|---|
| `predictions.csv` | Hand-off to Person 4: one row per test day with `prob_up`, `pred_direction` (+1/-1), walk-forward versions, `pred_ret_5d`, and realised `fwd_ret_5d`/`fwd_ret_1d` for backtesting |
| `model_test_metrics.csv`, `model_cv_results.csv`, `model_walkforward_metrics.csv`, `model_auc_ci.csv`, `model_regression_metrics.csv` | Metric tables (test period only, plus train CV) |
| `feature_importance.csv` | Permutation importance of the primary model on test |
| `single_feature_signals.csv` | Each feature as a stand-alone long/short rule: direction + threshold fixed on train, test IC and hit rate |
| `model_horizon_cv.csv` | Train-CV comparison of 1 / 5 / 10-day horizons |

Headline result: no model beats the "always up" baseline on the 2017-2019 test period (test ROC AUC 0.47-0.52, all
95% intervals include 0.5). The best single news signal is contrarian backward-looking
polarity (test IC +0.10, not significant). `predictions.csv` includes that rule and the raw news features. Stage 3 needs `outputs/features_full.csv`, produced by `python person2_news_features.py score`
then `merge`. It also needs scikit-learn.

## Running

Open the notebook from the repo root and run all cells (Python 3 with pandas, numpy, matplotlib).
Run the backtest with `python person4_backtest.py` (Python standard library only).

## Stage 4 backtest

The backtest reads Person 3's `outputs/predictions.csv` and uses only rows from the held-out test
period. Each five-day signal is opened at that day's close and held for five sessions, so overlapping
five-day forecasts are not counted as independent bets. Daily P&L uses the handoff's realised
`fwd_ret_1d`; the five-day returns are not summed. Results compare the primary and walk-forward
classifier, a confidence-filtered walk-forward strategy, the train-fixed best-news-feature rule,
the regression direction, a 50-day trend baseline, and buy-and-hold.

The default transaction fee is 5 basis points per side (`--fee-bps`), applied to position turnover,
including entry and final liquidation. It is an explicit assumption, not a broker quote. The script
writes `outputs/backtest_daily.csv`, `outputs/backtest_summary.csv`, and
`outputs/backtest_fee_sensitivity.csv` (0/5/10/20 basis points per side); `--threshold` (default
0.55) controls the confidence-filtered strategy.

On the current 2017-2019 test period, the train-fixed best-news rule returns 13.80% net at 5 bps per
side versus 13.42% for buy-and-hold, but falls to 8.35% at 10 bps while buy-and-hold returns 13.31%.
The classifier's test AUCs are near chance and its confidence interval includes 0.5. This small,
cost-sensitive news-rule advantage is not robust evidence of an edge; buy-and-hold is the prudent
recommendation unless the signal is validated on a new holdout period.

## Data

- Gold prices: daily GC:CMX history (2011-08 to 2021-08).
- News: gold headlines dataset by Sinha and Khandait (2000 to 2019-02).
