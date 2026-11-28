# Project 3: Gold price prediction from news headlines

Predict gold futures (GC:CMX) price moves using features extracted from gold news headlines, recommend a trading
strategy, and test its profitability after trading fees.

## Team workflow (relay)

| Stage | Owner | Notebook / output |
|---|---|---|
| 1. Data foundation: clean prices and headlines, price features, target, train/test split | Person 1 | `person1_data_foundation.ipynb` |
| 2. News features: sentiment polarity and subjectivity, backward/forward-looking classifier | Person 2 | _to be added_ |
| 3. Model: train, evaluate against baselines | Person 3 | _to be added_ |
| 4. Trading strategy and backtest net of fees | Person 4 | _to be added_ |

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

## Running

Open the notebook from the repo root and run all cells (Python 3 with pandas, numpy, matplotlib).

## Data

- Gold prices: daily GC:CMX history (2011-08 to 2021-08).
- News: gold headlines dataset by Sinha and Khandait (2000 to 2019-02).
