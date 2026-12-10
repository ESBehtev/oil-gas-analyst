"""Compare Brent signals on matched STEO vintages with walk-forward calibration."""
import argparse
from calendar import month_name
from collections import defaultdict
from datetime import date
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np
from pypdf import PdfReader

from analyst.forecast import shift_month
from scripts.evaluate_brent_opec import MAX_AGE_DAYS, MIN_TRAIN, report_dates
from scripts.evaluate_brent_steo import read_vintage

FEATURES = {
    "production": ("production",),
    "inventories": ("inventories",),
    "momentum": ("momentum",),
    "production_and_inventories": ("production", "inventories"),
}


def read_production(path):
    month = date.fromisoformat(path.stem + "-01")
    report = PdfReader(path)
    _, available = report_dates(report, month)
    for page_number, page in enumerate(report.pages, 1):
        content = page.extract_text()
        if not re.search(r"DoC crude oil production based on secondary sources, tb/d", content):
            continue
        match = re.search(r"^Total DoC +(\d[^\n]+)", content, re.MULTILINE)
        if not match:
            continue
        row = re.sub(r"(?<=\d),\s+(?=\d{3}\b)", ",", match[1]).split()
        if len(row) < 4 or not all(re.fullmatch(r"[+-]?[\d,]+", value) for value in row):
            raise ValueError("Unexpected Total DoC columns")
        previous, current, change = [int(value.replace(",", "")) for value in row[-3:]]
        if abs(current - previous - change) > 1:
            raise ValueError("Published change disagrees with last two months")
        return {"issue": month.isoformat(), "usable_after": available.isoformat(),
                "production": change / 1000,
                "source": f"https://www.opec.org/assets/assetdb/momr-{month_name[month.month].lower()}-{month.year}.pdf#page={page_number}"}
    raise ValueError("DoC production table missing")


def predict_adjustment(training, features, current):
    matrix = np.array([[signals[name] for name in features] for signals, _ in training])
    residuals = np.array([residual for _, residual in training])
    scale = matrix.std(axis=0)
    if np.any(scale == 0):
        return None
    # Fixed ridge penalty per standardized feature, estimated through the baseline.
    design = matrix / scale
    weights = np.linalg.solve(design.T @ design + np.eye(len(features)), design.T @ residuals)
    return float((np.array(current) / scale) @ weights)


def evaluate(cases, workbook_dir, production):
    history = defaultdict(list)
    evaluated = []
    books = {}
    for case in sorted(cases, key=lambda row: (row["release_date"] or "", row["horizon_months"])):
        horizon = case["horizon_months"]
        if horizon not in (2, 3) or not case.get("release_date") or "vintage_naive" not in case:
            continue
        issue = date.fromisoformat(case["issue_month"])
        released = date.fromisoformat(case["release_date"])
        target = date.fromisoformat(case["target_month"])
        name = case["source"].rsplit("/", 1)[-1]
        if name not in books:
            books[name] = read_vintage(workbook_dir / name, include_inventory=True)
        workbook_issue, last_historical, vintage, inventories = books[name]
        if workbook_issue != issue or issue != released.replace(day=1):
            raise ValueError(f"Unexpected issue or release date: {name}")
        eligible = [row for row in production
                    if 0 < (released - date.fromisoformat(row["usable_after"])).days <= MAX_AGE_DAYS]
        source = max(eligible, key=lambda row: row["issue"]) if eligible else None
        baseline = case["vintage_naive"]
        signals = {"inventories": inventories.get(target)}
        older = shift_month(issue, -3)
        if older in vintage and older <= last_historical:
            signals["momentum"] = baseline - vintage[older]
        if source:
            signals["production"] = source["production"]
        signals = {key: value for key, value in signals.items() if value is not None}
        forecasts = {"blend": (baseline + case["steo"]) / 2}
        counts = {}
        for hypothesis, features in FEATURES.items():
            if not all(name in signals for name in features):
                continue
            training = [
                (past, vintage[month] - quote)
                for month, past, quote in history[horizon]
                if month < issue and month <= last_historical and month in vintage
                and all(name in past for name in features)
            ]
            if len(training) >= MIN_TRAIN:
                correction = predict_adjustment(training, features, [signals[name] for name in features])
                if correction is not None:
                    forecasts[hypothesis] = baseline + correction
                    counts[hypothesis] = len(training)
        history[horizon].append((target, signals, baseline))
        evaluated.append({**case, "production_source": source, "signals": signals,
                          "forecasts": forecasts, "training_counts": counts})
    return evaluated


def summarize(rows, methods):
    scores = {}
    for horizon in (2, 3):
        sample = [row for row in rows if row["horizon_months"] == horizon
                  and all(method in row["forecasts"] for method in methods)]
        losses = {"naive": [abs(row["actual"] - row["vintage_naive"]) for row in sample],
                  "steo": [abs(row["actual"] - row["steo"]) for row in sample]}
        for method in methods:
            losses[method] = [abs(row["actual"] - row["forecasts"][method]) for row in sample]
        mae = {method: round(mean(values), 2) if values else None for method, values in losses.items()}
        sensitivity = {}
        deltas = {}
        for method in methods:
            deltas[method] = {
                base: round(mean(a - b for a, b in zip(losses[method], losses[base])), 2)
                if sample else None for base in ("naive", "steo")
            }
            if len(sample) > 1:
                differences = [a - b for a, b in zip(losses[method], losses["naive"])]
                total = sum(differences)
                omitted = [(total - value) / (len(sample) - 1) for value in differences]
                sensitivity[method] = [round(min(omitted), 2), round(max(omitted), 2)]
        scores[horizon] = {
            "matched": len(sample),
            "issues": [row["issue_month"] for row in sample],
            "mae": mae,
            "mae_delta": deltas,
            "exclude_one_issue_delta_vs_naive": sensitivity,
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steo_benchmark", type=Path)
    parser.add_argument("workbook_dir", type=Path)
    parser.add_argument("opec_dir", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.steo_benchmark.read_text())["cases"]
    production, failures = [], []
    for path in sorted(args.opec_dir.glob("*.pdf")):
        try:
            production.append(read_production(path))
        except (ValueError, KeyError) as error:
            failures.append({"file": path.name, "error": str(error)})
    rows = evaluate(cases, args.workbook_dir, production)
    methods = (*FEATURES, "blend")
    years = sorted({row["issue_month"][:4] for row in rows})
    by_period = {year: summarize([row for row in rows if row["issue_month"].startswith(year)], ("momentum",))
                 for year in years}
    print(json.dumps({"paired": {method: summarize(rows, (method,)) for method in methods},
                      "common": summarize(rows, methods),
                      "paired_note": "Compare each hypothesis only with its own matched baselines.",
                      "unscored": {"brent_f1_f3": "No verified settlement coverage for the benchmark window."},
                      "production_reports": production,
                      "production_parse_failures": failures, "cases": rows,
                      "momentum_by_period": by_period}, indent=2))


if __name__ == "__main__":
    main()
