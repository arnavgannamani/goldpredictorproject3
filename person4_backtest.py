"""Backtest Person 3's five-day gold signals against buy-and-hold."""

import argparse
import csv
import math
import statistics
from pathlib import Path

OUT = Path("outputs")
TRADING_DAYS_PER_YEAR = 252
TREND_WINDOW = 50
MODEL_HORIZON = 5
FEE_SENSITIVITY_BPS = (0, 5, 10, 20)
PREDICTION_COLUMNS = (
    "prob_up",
    "pred_direction",
    "prob_up_walkforward",
    "pred_direction_walkforward",
    "pred_ret_5d",
    "signal_best_news_feature",
    "fwd_ret_1d",
)


def read_prices(path):
    prices = []
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            try:
                prices.append((row["date"], float(row["close"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid price row in {path}: {row}") from exc

    if not prices:
        raise ValueError(f"No prices found in {path}")
    if len({date for date, _ in prices}) != len(prices):
        raise ValueError(f"Duplicate dates found in {path}")
    if prices != sorted(prices):
        raise ValueError(f"Prices in {path} must be in ascending date order")
    if any(not math.isfinite(close) or close <= 0 for _, close in prices):
        raise ValueError(f"Prices in {path} must be finite and positive")
    return prices


def read_test_dates(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    dates = [row["date"] for row in rows if row["split"] == "test"]
    if not dates:
        raise ValueError(f"No test rows found in {path}")
    if len(set(dates)) != len(dates):
        raise ValueError(f"Duplicate dates found in test rows in {path}")
    if dates != sorted(dates):
        raise ValueError(f"Test dates in {path} must be in ascending order")
    return dates


def read_predictions(path, test_dates):
    predictions = {}
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        missing_columns = set(("date", *PREDICTION_COLUMNS)) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing_columns))}"
            )
        for row in reader:
            date = row["date"]
            if not date:
                raise ValueError(f"Prediction row in {path} is missing a date")
            if date in predictions:
                raise ValueError(f"Duplicate prediction date: {date}")
            try:
                prediction = {name: float(row[name]) for name in PREDICTION_COLUMNS}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid prediction values for {date}") from exc
            if not all(math.isfinite(value) for value in prediction.values()):
                raise ValueError(f"Non-finite prediction value for {date}")
            for name in ("prob_up", "prob_up_walkforward"):
                if not 0 <= prediction[name] <= 1:
                    raise ValueError(f"{name} must be between 0 and 1 for {date}")
            for name in (
                "pred_direction",
                "pred_direction_walkforward",
                "signal_best_news_feature",
            ):
                if prediction[name] not in (-1, 1):
                    raise ValueError(f"{name} must be -1 or 1 for {date}")
            predictions[date] = prediction

    missing = set(test_dates) - predictions.keys()
    extra = predictions.keys() - set(test_dates)
    if missing or extra:
        raise ValueError(
            "Predictions must cover exactly the test dates "
            f"(missing={len(missing)}, extra={len(extra)})"
        )
    return [predictions[date] for date in test_dates]


def nonoverlapping_positions(signals):
    """Use one five-day signal at a time; each signal is held for up to five sessions."""
    positions = []
    for start in range(0, len(signals), MODEL_HORIZON):
        signal = signals[start]
        if signal not in (-1, 0, 1):
            raise ValueError(f"Invalid trading position: {signal}")
        position = int(signal)
        positions.extend([position] * min(MODEL_HORIZON, len(signals) - start))
    return positions


def backtest(name, positions, daily_rows, fee_rate):
    if len(positions) != len(daily_rows):
        raise ValueError(f"{name}: signal count does not match daily return count")

    daily = []
    equity = 1.0
    peak = equity
    max_drawdown = 0.0
    previous_position = 0
    net_returns = []
    total_turnover = 0

    for index, (date, next_date, market_return) in enumerate(daily_rows):
        position = positions[index]
        if position not in (-1, 0, 1):
            raise ValueError(f"Invalid trading position on {date}: {position}")
        turnover = abs(position - previous_position)
        if index == len(daily_rows) - 1:
            turnover += abs(position)
        fee = fee_rate * turnover
        gross_return = position * market_return
        net_return = gross_return - fee
        equity *= 1 + net_return
        if equity <= 0:
            raise ValueError(f"{name}: portfolio equity became non-positive on {date}")
        peak = max(peak, equity)
        max_drawdown = min(max_drawdown, equity / peak - 1)

        daily.append({
            "strategy": name,
            "date": date,
            "next_date": next_date,
            "position": position,
            "market_return": market_return,
            "gross_return": gross_return,
            "turnover": turnover,
            "fee": fee,
            "net_return": net_return,
            "equity": equity,
        })
        net_returns.append(net_return)
        total_turnover += turnover
        previous_position = position

    daily_std = statistics.stdev(net_returns) if len(net_returns) > 1 else 0.0
    summary = {
        "strategy": name,
        "start_date": daily_rows[0][0],
        "end_date": daily_rows[-1][1],
        "trading_days": len(daily_rows),
        "fee_bps_per_side": fee_rate * 10_000,
        "total_return": equity - 1,
        "cagr": equity ** (TRADING_DAYS_PER_YEAR / len(daily_rows)) - 1,
        "annualized_volatility": daily_std * math.sqrt(TRADING_DAYS_PER_YEAR),
        "sharpe": (
            statistics.mean(net_returns) / daily_std * math.sqrt(TRADING_DAYS_PER_YEAR)
            if daily_std else 0.0
        ),
        "max_drawdown": max_drawdown,
        "turnover_units": total_turnover,
    }
    return daily, summary


def run(prices_path, model_base_path, predictions_path, fee_bps, threshold=0.55):
    if not math.isfinite(fee_bps) or fee_bps < 0:
        raise ValueError("fee_bps must be non-negative")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    prices = read_prices(prices_path)
    test_dates = read_test_dates(model_base_path)
    predictions = read_predictions(predictions_path, test_dates)
    price_index = {date: index for index, (date, _) in enumerate(prices)}
    daily_rows = []
    trend_positions = []
    closes = [close for _, close in prices]

    for date, prediction in zip(test_dates, predictions):
        index = price_index.get(date)
        if index is None or index + 1 >= len(prices):
            raise ValueError(f"Missing next-session price for test date {date}")
        next_date, next_close = prices[index + 1]
        close = prices[index][1]
        market_return = math.expm1(prediction["fwd_ret_1d"])
        observed_return = next_close / close - 1
        if not math.isclose(market_return, observed_return, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"fwd_ret_1d does not match close-to-close prices on {date}")
        daily_rows.append((date, next_date, market_return))

        if index + 1 < TREND_WINDOW:
            raise ValueError(f"Not enough price history to calculate SMA on {date}")
        sma = sum(closes[index - TREND_WINDOW + 1:index + 1]) / TREND_WINDOW
        trend_positions.append(int(close > sma))

    strategies = [
        (
            "primary_model_long_short",
            nonoverlapping_positions([row["pred_direction"] for row in predictions]),
        ),
        (
            "walkforward_model_long_short",
            nonoverlapping_positions([
                row["pred_direction_walkforward"] for row in predictions
            ]),
        ),
        (
            "walkforward_model_long_cash",
            nonoverlapping_positions([
                int(row["prob_up_walkforward"] >= threshold) for row in predictions
            ]),
        ),
        (
            "best_news_rule_long_short",
            nonoverlapping_positions([
                row["signal_best_news_feature"] for row in predictions
            ]),
        ),
        (
            "regression_direction_long_short",
            nonoverlapping_positions([
                1 if row["pred_ret_5d"] > 0 else -1
                for row in predictions
            ]),
        ),
        ("50_day_trend", trend_positions),
        ("buy_and_hold", [1] * len(test_dates)),
    ]

    daily_rows_out = []
    summaries = []
    fee_rate = fee_bps / 10_000
    for name, positions in strategies:
        daily, summary = backtest(name, positions, daily_rows, fee_rate)
        daily_rows_out.extend(daily)
        summaries.append(summary)

    sensitivity_summaries = []
    for sensitivity_fee in sorted(set((*FEE_SENSITIVITY_BPS, fee_bps))):
        if sensitivity_fee == fee_bps:
            sensitivity_summaries.extend(summaries)
            continue
        sensitivity_rate = sensitivity_fee / 10_000
        for name, positions in strategies:
            _, summary = backtest(name, positions, daily_rows, sensitivity_rate)
            sensitivity_summaries.append(summary)

    OUT.mkdir(exist_ok=True)
    with (OUT / "backtest_daily.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=daily_rows_out[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(daily_rows_out)
    with (OUT / "backtest_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summaries[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    with (OUT / "backtest_fee_sensitivity.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=sensitivity_summaries[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sensitivity_summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=OUT / "prices_clean.csv")
    parser.add_argument("--model-base", type=Path, default=OUT / "model_base.csv")
    parser.add_argument("--predictions", type=Path, default=OUT / "predictions.csv")
    parser.add_argument(
        "--fee-bps",
        type=float,
        default=5.0,
        help="transaction fee per side in basis points (default: 5)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="minimum walk-forward probability to take a long position",
    )
    args = parser.parse_args()

    summaries = run(
        args.prices,
        args.model_base,
        args.predictions,
        args.fee_bps,
        args.threshold,
    )
    print(f"Backtest period: {summaries[0]['start_date']} to {summaries[0]['end_date']}")
    print(f"Fees: {args.fee_bps:g} bps per side")
    for row in summaries:
        print(
            f"{row['strategy']}: total return {row['total_return']:.2%}, "
            f"CAGR {row['cagr']:.2%}, Sharpe {row['sharpe']:.2f}, "
            f"max drawdown {row['max_drawdown']:.2%}, "
            f"turnover {row['turnover_units']}"
        )
    print("Wrote outputs/backtest_summary.csv and outputs/backtest_daily.csv")
    print("Wrote outputs/backtest_fee_sensitivity.csv")


if __name__ == "__main__":
    main()
