"""Download additional dated OPEC reports and public IEA highlights."""
import argparse
from calendar import month_name
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
import shutil
from urllib.request import urlopen

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from scripts.fetch_latest_report import read_pdf, write_pdf
from scripts.report_sources import open_opec
from scripts.update_corpus import ROOT, update_iea, update_issue


def archive_months(start, end):
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield date(year, month, 1)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def opec_issue(month, reports, output, *, opener=open_opec):
    name = month_name[month.month].lower()
    url = f"https://www.opec.org/assets/assetdb/momr-{name}-{month.year}.pdf"
    pdf = reports / f"opec-momr-{month:%Y-%m}.pdf"
    if not pdf.exists():
        write_pdf(pdf, read_pdf(url, opener))
    first = PdfReader(pdf).pages[0].extract_text()
    match = re.search(r"\b(\d{1,2})\s+([A-Za-z]+)\s+(20\d{2})\b", first)
    if not match:
        raise ValueError("OPEC cover does not contain a publication date")
    published = datetime.strptime(" ".join(match.groups()), "%d %B %Y").date()
    if (published.year, published.month) != (month.year, month.month):
        raise ValueError("OPEC cover date does not match issue month")
    metadata = {"title": f"OPEC Monthly Oil Market Report — {month_name[month.month]} {month.year}",
                "publisher": "Organization of the Petroleum Exporting Countries", "date": published.isoformat(),
                "language": "en", "url": url, "filename": pdf.name}
    shard = update_issue(metadata, reports, output, {}, opener)
    target = output / "extra-sources" / f"opec-{month:%Y-%m}.jsonl"
    shutil.copyfile(shard, target)
    return target


def iea_issue(month, output, *, opener=urlopen):
    name = month_name[month.month].lower()
    url = f"https://www.iea.org/reports/oil-market-report-{name}-{month.year}"
    title = f"IEA Oil Market Report — {month_name[month.month]} {month.year}"
    shard = update_iea(output, opener, url=url, title=title)
    with shard.open(encoding="utf-8") as source:
        first = json.loads(next(source))
    if first["date"][:7] != month.strftime("%Y-%m"):
        raise ValueError("IEA publication date does not match issue month")
    target = output / "extra-sources" / f"iea-{month:%Y-%m}.jsonl"
    shutil.copyfile(shard, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--until", type=date.fromisoformat, default=(date.today().replace(day=1) - timedelta(days=1)).replace(day=1))
    args = parser.parse_args()
    reports = ROOT / "data/reports"
    output = ROOT / "data/index/steo"
    reports.mkdir(parents=True, exist_ok=True)
    (output / "extra-sources").mkdir(parents=True, exist_ok=True)
    results = {"ok": [], "failed": []}
    for month in archive_months(args.since, args.until):
        # Already included by the standard corpus configuration.
        for publisher, fn in (("opec", opec_issue), ("iea", iea_issue)):
            if (publisher, month.strftime("%Y-%m")) in (("opec", "2025-03"), ("iea", "2026-09")):
                continue
            try:
                target = fn(month, reports, output) if publisher == "opec" else fn(month, output)
                results["ok"].append(str(target))
                print(f"{publisher} {month:%Y-%m}: OK", flush=True)
            except (OSError, ValueError, PyPdfError, IndexError, StopIteration) as error:
                results["failed"].append({"publisher": publisher, "month": month.isoformat(), "error": str(error)})
                print(f"{publisher} {month:%Y-%m}: {error}", flush=True)
    print(json.dumps(results, ensure_ascii=False))
    if results["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
