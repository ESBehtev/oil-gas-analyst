"""Offline Brent forecasts and expanding-window backtesting."""
import argparse
import csv
from datetime import date
import json
import math
from pathlib import Path
from statistics import mean, quantiles


DATASET = Path(__file__).resolve().parents[1] / "data/brent_monthly.csv"
SOURCE = "https://fred.stlouisfed.org/series/MCOILBRENTEU"
HORIZONS = 3
MIN_HISTORY = 60
HOLDOUT = 36


def shift_month(month, offset):
    year, index = divmod(month.year * 12 + month.month - 1 + offset, 12)
    return date(year, index + 1, 1)


def load_series(path):
    months, prices = [], []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            month = date.fromisoformat(row["observation_date"])
            price = float(row["MCOILBRENTEU"])
            if month.day != 1 or (months and month != shift_month(months[-1], 1)):
                raise ValueError(f"Месяцы должны идти подряд, без дубликатов: {month}.")
            if not math.isfinite(price) or price <= 0:
                raise ValueError(f"Некорректная месячная цена Brent: {month}.")
            months.append(month)
            prices.append(price)
    return months, prices


def naive(prices):
    return [prices[-1]] * HORIZONS


def holt(prices):
    level = prices[0]
    trend = prices[1] - prices[0]
    for price in prices[1:]:
        previous = level
        level = 0.3 * price + 0.7 * (level + trend)
        trend = 0.1 * (level - previous) + 0.9 * trend
    return [level + horizon * trend for horizon in range(1, HORIZONS + 1)]


def arima_110(prices):
    # ARIMA(1,1,0) without drift, fitted by least squares on monthly differences.
    differences = [current - previous for previous, current in zip(prices, prices[1:])]
    variance = sum(delta ** 2 for delta in differences[:-1])
    covariance = sum(a * b for a, b in zip(differences, differences[1:]))
    coefficient = max(-0.99, min(0.99, covariance / variance)) if variance else 0
    return [prices[-1] + differences[-1] * sum(coefficient ** step for step in range(1, horizon + 1))
            for horizon in range(1, HORIZONS + 1)]


METHODS = {"naive": naive, "holt": holt, "arima_110": arima_110}


def backtest(prices):
    split = len(prices) - HOLDOUT
    if split < MIN_HISTORY + HORIZONS + 20:
        raise ValueError("Недостаточно месячных наблюдений для калибровки и отложенной проверки.")

    metrics, intervals, calibration_mae = {}, {}, {}
    for name, predict in METHODS.items():
        calibration = [[] for _ in range(HORIZONS)]
        holdout = [[] for _ in range(HORIZONS)]
        for cutoff in range(MIN_HISTORY, len(prices) - HORIZONS + 1):
            # Skip mixed origins whose target months cross the calibration/holdout boundary.
            if cutoff < split < cutoff + HORIZONS:
                continue
            errors = calibration if cutoff < split else holdout
            for index, prediction in enumerate(predict(prices[:cutoff])):
                errors[index].append(prices[cutoff + index] - prediction)

        calibration_mae[name] = mean(abs(error) for horizon in calibration for error in horizon)
        bounds = [quantiles(errors, n=20, method="inclusive") for errors in calibration]
        intervals[name] = [(values[0], values[-1]) for values in bounds]
        metrics[name] = []
        for horizon, (errors, (low, high)) in enumerate(zip(holdout, intervals[name]), 1):
            metrics[name].append({
                "horizon_months": horizon,
                "origins": len(errors),
                "mae": round(mean(map(abs, errors)), 2),
                "coverage_90": round(mean(low <= error <= high for error in errors), 3),
                "interval_width": round(high - low, 2),
            })

    selected = min(METHODS, key=calibration_mae.__getitem__)
    return selected, intervals[selected], metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--as-of", type=date.fromisoformat, help="Последний доступный месяц, YYYY-MM-01.")
    args = parser.parse_args()
    try:
        months, prices = load_series(args.dataset)
        if args.as_of:
            if args.as_of not in months:
                raise ValueError("Месяц среза отсутствует в CSV.")
            count = months.index(args.as_of) + 1
            months, prices = months[:count], prices[:count]
        selected, bounds, metrics = backtest(prices)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    points = []
    for horizon, (prediction, (low, high)) in enumerate(zip(METHODS[selected](prices), bounds), 1):
        points.append({"month": shift_month(months[-1], horizon).isoformat(),
                       "value": round(prediction, 2), "lower_90": round(prediction + low, 2),
                       "upper_90": round(prediction + high, 2)})
    print(json.dumps({
        "benchmark": "Brent spot",
        "unit": "USD/bbl",
        "source": SOURCE,
        "history_start": months[0].isoformat(),
        "as_of_month": months[-1].isoformat(),
        "holdout_start": months[-HOLDOUT].isoformat(),
        "method": selected,
        "interval": "90% по эмпирическим квантилям ошибок калибровки",
        "forecast": points,
        "backtest": metrics,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
