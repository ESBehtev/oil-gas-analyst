"""Test whether dated OPEC demand revisions improve the archived Brent baseline."""
import argparse
from calendar import month_name
from collections import defaultdict
from datetime import date
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean

from pypdf import PdfReader

from analyst.forecast import shift_month
from scripts.evaluate_brent_steo import read_vintage


# OPEC's published MOMR schedules in its December 2024 and December 2025 issues.
SCHEDULE = {
    2025: (15, 12, 12, 14, 14, 16, 15, 12, 11, 13, 12, 11),
    2026: (14, 11, 11, 13, 13, 11, 13, 12, 10, 13, 11, 14),
}
MIN_TRAIN = 8
MAX_AGE_DAYS = 45


def report_dates(report, month):
    metadata = report.metadata or {}
    dates = [date(month.year, month.month, SCHEDULE[month.year][month.month - 1])]
    for label in ("/CreationDate", "/ModDate"):
        raw = metadata.get(label, "")
        if match := re.match(r"D:(\d{4})(\d{2})(\d{2})", raw):
            dates.append(date(*map(int, match.groups())))
    if len(dates) < 2:
        raise ValueError("No PDF version date; availability cannot be bounded")
    return dates[0], max(dates)


def annual_demand_revision(path):
    month = date.fromisoformat(path.stem + "-01")
    report = PdfReader(path)
    scheduled, availability = report_dates(report, month)
    header = re.compile(rf"Table\s+4\s*-\s*1:\s*World oil demand in {month.year}\b", re.I)
    for page_number, page in enumerate(report.pages, 1):
        content = page.extract_text()
        match = header.search(content)
        if not match:
            continue
        table = content[match.end():]
        current = re.search(r"^\s*Total World\s+([^\n]+)", table, re.MULTILINE)
        if not current:
            continue
        year_short = month.year % 100
        expected_columns = rf"\b{month.year - 1}\s+" + r"\s+".join(
            rf"{quarter}Q\s*{year_short:02d}" for quarter in range(1, 5)
        ) + rf"\s+{month.year}\b"
        if not re.search(expected_columns, table[:current.start()]):
            raise ValueError("Current-year columns do not match the World Oil Demand table")
        remainder = table[current.end():]
        current_table_tail = re.split(r"^\s*Total World\s+", remainder, maxsplit=1, flags=re.MULTILINE)[0]
        previous = re.search(r"^\s*Previous Estimate\s+([^\n]+)", current_table_tail, re.MULTILINE)
        rows = [re.sub(r"(?<=\d)\.\s+(?=\d)", ".", row[1]).split()
                for row in (current, previous) if row]
        if any(len(row) not in (7, 8) for row in rows):
            raise ValueError("Unexpected World Oil Demand table columns")
        # Previous year, Q1–Q4, full-year forecast, and growth columns.
        totals = [Decimal(row[5]) for row in rows]
        return {
            "issue": month.isoformat(),
            "scheduled_release": scheduled.isoformat(),
            "usable_after": availability.isoformat(),
            "forecast_mbpd": str(totals[0]),
            "previous_mbpd": str(totals[1]) if len(totals) == 2 else None,
            "source": f"https://www.opec.org/assets/assetdb/momr-{month_name[month.month].lower()}-{month.year}.pdf#page={page_number}",
        }
    raise ValueError("No current-year World Oil Demand revision table")


def build_revisions(reports):
    by_month = {row["issue"]: row for row in reports}
    revisions = []
    for row in reports:
        issue = date.fromisoformat(row["issue"])
        previous_month = shift_month(issue, -1)
        previous_total = row["previous_mbpd"]
        source = None
        available = row["usable_after"]
        if previous_total is None:
            previous = by_month.get(previous_month.isoformat())
            if not previous or previous_month.year != issue.year:
                continue
            previous_total = previous["forecast_mbpd"]
            source = previous["source"]
            available = max(available, previous["usable_after"])
        revisions.append({
            **row, "usable_after": available, "previous_source": source,
            "revision_mbpd": float(Decimal(row["forecast_mbpd"]) - Decimal(previous_total)),
        })
    return revisions


def evaluate(cases, releases, workbook_dir):
    records = releases
    history = defaultdict(list)
    output = []
    skipped = defaultdict(int)
    vintages = {}
    seen_issues = set()
    for case in sorted(cases, key=lambda row: (row["release_date"] or "", row["horizon_months"])):
        horizon = case["horizon_months"]
        if horizon not in (2, 3) or "vintage_naive" not in case or not case["release_date"]:
            continue
        values = (case.get(name) for name in ("vintage_naive", "steo", "actual"))
        if not all(isinstance(value, (int, float)) and isfinite(value) for value in values):
            skipped["unpaired_values"] += 1
            continue
        issue = case["issue_month"]
        released = date.fromisoformat(case["release_date"])
        available = [record for record in records
                     if 0 < (released - date.fromisoformat(record["usable_after"])).days <= MAX_AGE_DAYS]
        if not available:
            skipped["no_eligible_opec"] += 1
            continue
        selected = max(available, key=lambda report: report["issue"])
        revision = selected["revision_mbpd"]
        seen_issues.add(issue)
        if issue not in vintages:
            name = case["source"].rsplit("/", 1)[-1]
            workbook_issue, last_historical, vintage = read_vintage(workbook_dir / name)
            if workbook_issue.isoformat() != issue:
                raise ValueError(f"Unexpected workbook issue: {name}")
            vintages[issue] = last_historical, vintage
        last_historical, vintage = vintages[issue]
        training = [
            (feature, vintage[target] - baseline)
            for target, feature, baseline in history[horizon]
            if target < released.replace(day=1) and target <= last_historical and target in vintage
        ]
        variance = sum(feature ** 2 for feature, _ in training)
        baseline = case["vintage_naive"]
        history[horizon].append((date.fromisoformat(case["target_month"]), revision, baseline))
        if len(training) < MIN_TRAIN or not variance:
            skipped["insufficient_calibration"] += 1
            continue
        slope = sum(feature * residual for feature, residual in training) / variance
        output.append({**case, "opec": selected, "training_pairs": len(training),
                       "opec_adjusted": round(baseline + slope * revision, 6)})
    metrics = {}
    for horizon in (2, 3):
        sample = [case for case in output if case["horizon_months"] == horizon]
        metrics[horizon] = {
            "matched": len(sample),
            "nonzero_revisions": sum(bool(case["opec"]["revision_mbpd"]) for case in sample),
            **{name + "_mae": round(mean(abs(case[name] - case["actual"]) for case in sample), 2)
               if sample else None for name in ("vintage_naive", "steo", "opec_adjusted")},
        }
    return {"metrics_usd_per_bbl": metrics, "eligible_issues": len(seen_issues), "cases": output, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steo_benchmark", type=Path)
    parser.add_argument("workbook_dir", type=Path)
    parser.add_argument("opec_dir", type=Path)
    args = parser.parse_args()
    reports, failures = [], []
    for path in sorted(args.opec_dir.glob("*.pdf")):
        try:
            reports.append(annual_demand_revision(path))
        except (ValueError, ArithmeticError, KeyError) as error:
            failures.append({"file": path.name, "error": str(error)})
    cases = json.loads(args.steo_benchmark.read_text())["cases"]
    revisions = build_revisions(reports)
    result = evaluate(cases, revisions, args.workbook_dir)
    print(json.dumps({**result, "opec_reports": reports, "opec_revisions": revisions, "opec_parse_failures": failures}, indent=2))


if __name__ == "__main__":
    main()
