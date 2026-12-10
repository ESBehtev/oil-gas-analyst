"""Compare the Brent forecaster and EIA on the same archived STEO releases."""
import argparse
from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean
from xml.etree import ElementTree
from zipfile import ZipFile

from analyst.forecast import DATASET, HORIZONS, METHODS, backtest, load_series, shift_month
from scripts.fetch_latest_report import archive_issues


MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def read_vintage(path, *, include_inventory=False):
    with ZipFile(path) as workbook:
        strings = ["".join(item.itertext()) for item in
                   ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))]
        sheets = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        relationships = ElementTree.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        targets = {entry.get("Id"): entry.get("Target") for entry in relationships}

        def read_sheet(name):
            sheet = next(item for item in sheets.findall(".//{*}sheet") if item.get("name") == name)
            relationship = next(value for key, value in sheet.attrib.items() if key.endswith("}id"))
            target = targets[relationship]
            location = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            root = ElementTree.fromstring(workbook.read(location))
            return {
                cell.get("r"): strings[int(value.text)] if cell.get("t") == "s" else value.text
                for cell in root.findall(".//{*}c")
                if (value := cell.find("{*}v")) is not None
            }

        dates = read_sheet("Dates")
        issue_month, issue_year = dates["D1"].strip().split()
        issue = date(int(issue_year), MONTHS.index(issue_month[:3]) + 1, 1)
        last_historical = date(int(dates["D7"][:4]), int(dates["D7"][4:]), 1)
        if include_inventory:
            cells = read_sheet("3atab")
            rows = [address[1:] for address, value in cells.items()
                    if re.fullmatch(r"A\d+", address) and value == "t3_stchange_world"]
            inventory = monthly_values(cells, rows[0], positive=False) if len(rows) == 1 else {}
        cells = read_sheet("2tab")
        series_row, = [address[1:] for address, value in cells.items()
                       if re.fullmatch(r"A\d+", address) and value == "BREPUUS"]
        standard = issue, last_historical, monthly_values(cells, series_row)
        return (*standard, inventory) if include_inventory else standard


def monthly_values(cells, row, *, positive=True):
    values = {}
    year = None
    for address, month in cells.items():
        if not re.fullmatch(r"[A-Z]+4", address) or month not in MONTHS:
            continue
        column = address[:-1]
        year = int(cells[column + "3"]) if column + "3" in cells else year
        value = cells.get(column + row)
        if year is not None and value not in (None, ".", ""):
            number = float(value)
            if math.isfinite(number) and (not positive or number > 0):
                values[date(year, MONTHS.index(month) + 1, 1)] = number
    return values


def vintage_history(vintage, previous):
    """Use only the consecutive historical tail ending before the issue month."""
    months = []
    month = previous
    while month in vintage:
        months.append(month)
        month = shift_month(month, -1)
    return [vintage[month] for month in reversed(months)]


def score_cases(cases, methods):
    scores = {}
    for horizon in range(1, HORIZONS + 1):
        matched = [case for case in cases if case["horizon_months"] == horizon
                   and all(name in case for name in methods)]
        scores[horizon] = {
            "matched": len(matched),
            **{f"{name}_mae": round(mean(abs(case[name] - case["actual"]) for case in matched), 2)
               if matched else None for name in methods},
        }
    return scores


def evaluate(paths, dataset, *, release_dates=None):
    months, prices = load_series(dataset)
    actuals = dict(zip(months, prices))
    cases, skipped, seen = [], [], set()
    require_release_dates = release_dates is not None
    release_dates = release_dates or {}
    for path in paths:
        issue, last_historical, vintage = read_vintage(path)
        if issue in seen:
            raise ValueError(f"Duplicate STEO issue: {issue}")
        seen.add(issue)
        previous = shift_month(issue, -1)
        if last_historical < previous or previous not in vintage:
            skipped.append({"issue_month": issue.isoformat(), "reason": "previous month unavailable"})
            continue
        history = [vintage.get(month, actuals[month]) for month in months if month < issue]
        if not history or previous not in actuals:
            skipped.append({"issue_month": issue.isoformat(), "reason": "reference history unavailable"})
            continue
        methods, _, _ = backtest(history)
        archived = vintage_history(vintage, previous)
        strict = {f"vintage_{name}": METHODS[name](archived)
                  for name in ("naive", "arima_110") if len(archived) >= 3}
        slug = f"{MONTHS[issue.month - 1].lower()}{issue:%y}"
        pdf_url = f"https://www.eia.gov/outlooks/steo/archives/{slug}.pdf"
        published = release_dates.get(pdf_url)
        if require_release_dates and (published is None or published.replace(day=1) != issue):
            raise ValueError(f"Missing or mismatched release date in EIA archive: {issue}")
        for index, method in enumerate(methods):
            target = shift_month(issue, index)
            if target not in vintage or target not in actuals or target <= last_historical:
                skipped.append({"issue_month": issue.isoformat(), "target_month": target.isoformat(),
                                "reason": "forecast or actual unavailable"})
                continue
            cases.append({
                "issue_month": issue.isoformat(),
                "target_month": target.isoformat(),
                "source": pdf_url.removesuffix(".pdf") + "_base.xlsx",
                "release_date": published.isoformat() if published else None,
                "evaluation_type": "release_month_nowcast" if index == 0 else "future_month",
                "training_last_month": previous.isoformat(),
                "vintage_history_months": len(archived),
                "reference_history_months": sum(month < issue and month not in vintage for month in months),
                "horizon_months": index + 1,
                "method": method,
                "model": round(METHODS[method](history)[index], 6),
                "steo": vintage[target],
                **{name: round(values[index], 6) for name, values in strict.items()},
                "actual": actuals[target],
            })
    strict_methods = ("vintage_naive", "vintage_arima_110", "steo")
    strict_cases = [case for case in cases if all(name in case for name in strict_methods)]
    available = {}
    for case in strict_cases:
        available.setdefault(case["issue_month"], set()).add(case["horizon_months"])
    complete = {issue for issue, horizons in available.items() if len(horizons) == HORIZONS}
    common_cases = [case for case in strict_cases if case["issue_month"] in complete]
    return {
        "metrics_usd_per_bbl": score_cases(cases, ("model", "steo")),
        "reference_history_note": "Model uses modern FRED history where the STEO vintage has no values.",
        "vintage_only_metrics_usd_per_bbl": score_cases(strict_cases, strict_methods),
        "common_release_metrics_usd_per_bbl": score_cases(common_cases, strict_methods),
        "common_releases": sorted(complete),
        "actuals_snapshot_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "cases": cases,
        "skipped": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbooks", type=Path, nargs="+")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--archive-html", type=Path, help="Local EIA archive HTML with release dates")
    args = parser.parse_args()
    releases = None
    if args.archive_html:
        releases = {url: day for day, url in archive_issues(args.archive_html.read_text(encoding="utf-8"))}
    print(json.dumps(evaluate(args.workbooks, args.dataset, release_dates=releases), indent=2))


if __name__ == "__main__":
    main()
