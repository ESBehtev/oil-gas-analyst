"""Offline Brent forecasts and expanding-window backtesting."""
import argparse
from .settings import remaining
import csv
import io
from datetime import date
import json
import math
from pathlib import Path
from statistics import mean, quantiles
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile


DATASET = Path(__file__).resolve().parents[1] / "data/brent_monthly.csv"
RUNTIME_DATASET = DATASET.parent / "index/steo/brent_monthly_live.csv"
SOURCE = "https://fred.stlouisfed.org/series/MCOILBRENTEU"
HORIZONS = 3
MIN_HISTORY = 60
HOLDOUT = 36
VOLATILITY_WINDOWS = (6, 9, 12, 18, 24)
INTERVAL_WARMUP = 60
INTERVAL_DESCRIPTION = "90% по эмпирическим ошибкам с поправкой на недавнюю волатильность"
SUPPLY_SOURCE = "https://www.eia.gov/outlooks/steo/xls/STEO_m.xlsx"
ELASTICITY_SOURCE = "https://www.federalreserve.gov/econresdata/ifdp/2016/files/ifdp1173.pdf"


def current_world_crude_supply(month, *, opener=urlopen, today=None):
    """Use current EIA vintage only for a recent historical month, never a past backtest."""
    now = today or date.today()
    if month != shift_month(now.replace(day=1), -1):
        raise ValueError("Автоматическая база доступна только для предыдущего полного месяца; историческую базу укажите вручную.")
    with opener(SUPPLY_SOURCE, timeout=remaining(15)) as response:
        data = response.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Файл EIA превышает допустимый размер.")
    with ZipFile(io.BytesIO(data)) as book:
        strings = ["".join(item.itertext()) for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        sheets = ElementTree.fromstring(book.read("xl/workbook.xml"))
        relations = {r.get("Id"): r.get("Target") for r in ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        def sheet(name):
            node = next(s for s in sheets.findall(".//{*}sheet") if s.get("name") == name)
            target = relations[next(v for k, v in node.attrib.items() if k.endswith("}id"))]
            path = target.lstrip("/") if target.startswith("/") else "xl/" + target
            return {c.get("r"): strings[int(v.text)] if c.get("t") == "s" else v.text
                    for c in ElementTree.fromstring(book.read(path)).findall(".//{*}c")
                    if (v := c.find("{*}v")) is not None}
        dates = sheet("Dates")
        historical = dates["D7"]
        if month > date(int(historical[:4]), int(historical[4:]), 1):
            raise ValueError("EIA ещё не относит выбранный месяц к историческим данным добычи.")
        cells = sheet("3atab")
        rows = [key[1:] for key, value in cells.items() if key.startswith("A") and key[1:].isdigit() and value == "copr_world"]
        if len(rows) != 1:
            raise ValueError("В таблице EIA не найден единственный ряд мировой добычи сырой нефти.")
        year = None
        for column_index in range(1, 150):
            column, n = "", column_index
            while n:
                n, remainder = divmod(n - 1, 26)
                column = chr(65 + remainder) + column
            if cells.get(column + "3", "").isdigit():
                year = int(cells[column + "3"])
            if year == month.year and cells.get(column + "4") == month.strftime("%b"):
                value = float(cells[column + rows[0]])
                if math.isfinite(value) and value > 0:
                    return value
    raise ValueError("В таблице EIA нет корректной добычи за нужный месяц.")


def shift_month(month, offset):
    year, index = divmod(month.year * 12 + month.month - 1 + offset, 12)
    return date(year, index + 1, 1)


def active_dataset():
    return RUNTIME_DATASET if RUNTIME_DATASET.is_file() else DATASET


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


class StaleForecastData(ValueError):
    """The latest complete monthly observation is missing."""


def require_fresh_series(months, *, today=None):
    if not months:
        raise StaleForecastData("Месячный ряд Brent пуст.")
    current_month = (today or date.today()).replace(day=1)
    if shift_month(months[-1], 1) != current_month:
        raise StaleForecastData(
            f"Для актуального прогноза Brent нужен полный ряд по предыдущий месяц. "
            f"Последний месяц данных: {months[-1]:%Y-%m}. "
            f"Для исторического расчёта укажите дату среза, например {months[-1].isoformat()}."
        )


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


def volatility_scale(prices, cutoff, window):
    start = cutoff - window
    return max(1.0, mean(abs(prices[i] - prices[i - 1]) for i in range(start, cutoff)))


def interval_offsets(errors):
    bounds = quantiles(errors, n=20, method="inclusive")
    return bounds[0], bounds[-1]


def interval_score(error, low, high):
    return high - low + 20 * max(low - error, error - high, 0)


def choose_volatility_window(calibration, selected, scales):
    """Choose one window using only rolling validation within calibration."""
    if len(calibration[selected[0]][0]) <= INTERVAL_WARMUP:
        return 12
    scores = {}
    for window, scale in scales.items():
        horizon_scores = []
        for index, name in enumerate(selected):
            errors = calibration[name][index]
            normalized = [error / scale[cutoff] for cutoff, error in errors]
            validation = []
            for position in range(INTERVAL_WARMUP, len(errors)):
                cutoff, error = errors[position]
                # The last index target months have yet to be observed at this origin.
                low, high = interval_offsets(normalized[:position - index])
                validation.append(interval_score(error, low * scale[cutoff], high * scale[cutoff]))
            horizon_scores.append(mean(validation))
        scores[window] = horizon_scores

    baseline = scores[12]
    if not any(baseline):
        return 12
    return min(scores, key=lambda window: mean(
        score / reference for score, reference in zip(scores[window], baseline) if reference > 0
    ))


def backtest(prices, *, adaptive_intervals=True):
    split = len(prices) - HOLDOUT
    if split < MIN_HISTORY + HORIZONS + 20:
        raise ValueError("Недостаточно месячных наблюдений для калибровки и отложенной проверки.")

    calibration, holdout = {}, {}
    for name, predict in METHODS.items():
        calibration[name] = [[] for _ in range(HORIZONS)]
        holdout[name] = [[] for _ in range(HORIZONS)]
        for cutoff in range(MIN_HISTORY, len(prices) - HORIZONS + 1):
            # Skip mixed origins whose target months cross the calibration/holdout boundary.
            if cutoff < split < cutoff + HORIZONS:
                continue
            errors = calibration[name] if cutoff < split else holdout[name]
            for index, prediction in enumerate(predict(prices[:cutoff])):
                errors[index].append((cutoff, prices[cutoff + index] - prediction))

    calibration_mae = {
        name: [mean(abs(error) for _, error in errors) for errors in horizons]
        for name, horizons in calibration.items()
    }
    selected = [min(METHODS, key=lambda name: calibration_mae[name][index])
                for index in range(HORIZONS)]

    cutoffs = range(MIN_HISTORY, len(prices) + 1)
    if adaptive_intervals:
        scales = {window: {cutoff: volatility_scale(prices, cutoff, window) for cutoff in cutoffs}
                  for window in VOLATILITY_WINDOWS}
        window = choose_volatility_window(calibration, selected, scales)
        scale = scales[window]
    else:
        window = 0
        scale = dict.fromkeys(cutoffs, 1.0)

    metrics, intervals = {}, {}
    for name, horizons in calibration.items():
        metrics[name], intervals[name] = [], []
        for index, errors in enumerate(horizons):
            low, high = interval_offsets([error / scale[cutoff] for cutoff, error in errors])
            intervals[name].append((low * scale[len(prices)], high * scale[len(prices)]))
            observed = holdout[name][index]
            metrics[name].append({
                "horizon_months": index + 1,
                "origins": len(observed),
                "mae": round(mean(abs(error) for _, error in observed), 2),
                "coverage_90": round(mean(
                    low * scale[cutoff] <= error <= high * scale[cutoff] for cutoff, error in observed
                ), 3),
                "interval_width": round(mean((high - low) * scale[cutoff] for cutoff, _ in observed), 2),
                "interval_score_90": round(mean(
                    interval_score(error, low * scale[cutoff], high * scale[cutoff])
                    for cutoff, error in observed
                ), 2),
                "volatility_window_months": window,
            })

    return selected, [intervals[name][index] for index, name in enumerate(selected)], metrics


def selected_points(prices, methods, bounds):
    predictions = {name: METHODS[name](prices) for name in set(methods)}
    for index, (name, (low, high)) in enumerate(zip(methods, bounds, strict=True)):
        yield index + 1, name, predictions[name][index], low, high


def supply_scenario(points, reduction, baseline_supply, elasticity_low, elasticity_high):
    """Illustrative small-shock equilibrium, with user-supplied total elasticity."""
    values = (reduction, baseline_supply, elasticity_low, elasticity_high)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Параметры сценария должны быть конечными числами.")
    if not 0 < reduction < baseline_supply or reduction / baseline_supply > 0.1:
        raise ValueError("Сокращение должно быть положительным и не превышать 10% базовой добычи.")
    if not 0 < elasticity_low <= elasticity_high <= 2:
        raise ValueError("Укажите положительный диапазон суммарной эластичности не выше 2.")
    for point in points:
        if not isinstance(point, dict) or not isinstance(point.get("month"), str):
            raise ValueError("Укажите месяц для каждой точки базового прогноза.")
        value = point.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Базовая цена должна быть конечным положительным числом.")
    return [{"month": point["month"], "baseline": point["value"],
             "low": round(point["value"] * (1 + reduction / baseline_supply / elasticity_high), 2),
             "high": round(point["value"] * (1 + reduction / baseline_supply / elasticity_low), 2)}
            for point in points]



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=active_dataset())
    parser.add_argument("--as-of", type=date.fromisoformat, help="Последний доступный месяц, YYYY-MM-01.")
    args = parser.parse_args()
    try:
        months, prices = load_series(args.dataset)
        if args.as_of:
            if args.as_of not in months:
                raise ValueError("Месяц среза отсутствует в CSV.")
            count = months.index(args.as_of) + 1
            months, prices = months[:count], prices[:count]
        else:
            require_fresh_series(months)
        selected, bounds, metrics = backtest(prices)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    points = []
    for horizon, method, prediction, low, high in selected_points(prices, selected, bounds):
        points.append({"month": shift_month(months[-1], horizon).isoformat(),
                       "method": method, "value": round(prediction, 2), "lower_90": round(prediction + low, 2),
                       "upper_90": round(prediction + high, 2)})
    print(json.dumps({
        "benchmark": "Brent spot",
        "historical": args.as_of is not None,
        "unit": "USD/bbl",
        "source": SOURCE,
        "history_start": months[0].isoformat(),
        "as_of_month": months[-1].isoformat(),
        "holdout_start": months[-HOLDOUT].isoformat(),
        "method": selected[0] if len(set(selected)) == 1 else "by_horizon",
        "interval": INTERVAL_DESCRIPTION,
        "forecast": points,
        "backtest": metrics,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
