"""Verify live source downloads and parsing without publishing data or indexing."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from analyst.ingest import extract_report
from analyst.web import EnergyWebSearch
from scripts.fetch_latest_report import fetch_latest, read_pdf, read_source
from scripts.refresh_brent import FRED_CSV, publish


from scripts.report_sources import IEA_URL, OPEC_METADATA, iea_highlights, open_opec


def report_result(path, *, title, date, url):
    chunks = list(extract_report(path, title=title, date=date, url=url))
    if not chunks:
        raise ValueError("No searchable PDF text")
    return {"published": date, "pages_with_text": len({chunk.page for chunk in chunks}),
            "chunks": len(chunks), "url": url}


def check_eia(directory):
    report = fetch_latest(directory)
    return report_result(Path(report["path"]), **{key: report[key] for key in ("title", "date", "url")})


def check_opec(directory):
    path = directory / OPEC_METADATA["filename"]
    path.write_bytes(read_pdf(OPEC_METADATA["url"], open_opec))
    return report_result(path, **{key: OPEC_METADATA[key] for key in ("title", "date", "url")})


def check_iea():
    html = read_source(IEA_URL, 4 * 1024 * 1024, urlopen).decode()
    published, items = iea_highlights(html)
    if not items:
        raise ValueError("No searchable IEA highlights")
    return {"published": published, "scope": "public highlights", "items": len(items), "url": IEA_URL}


def check_monthly(directory, today):
    raw = read_source(FRED_CSV, 512 * 1024, urlopen)
    count, latest = publish(raw, directory / "brent.csv", today)
    return {"observations": count, "latest_month": latest.isoformat(), "url": FRED_CSV}


def check_web(question, today):
    result = EnergyWebSearch(today=lambda: today).search(question)
    return {"matches": len(result.items), "latest": result.items[0].date if result.items else None,
            "sufficient": result.sufficient}


def main():
    today = datetime.now(ZoneInfo("Europe/Moscow")).date()
    results = {}
    with TemporaryDirectory() as temporary, ThreadPoolExecutor(max_workers=4) as executor:
        directory = Path(temporary)
        checks = {
            "eia_steo_pdf": executor.submit(check_eia, directory),
            "opec_momr_pdf": executor.submit(check_opec, directory),
            "iea_omr_public": executor.submit(check_iea),
            "fred_brent_monthly": executor.submit(check_monthly, directory, today),
            "fred_brent_daily": executor.submit(check_web, "Какая текущая цена Brent?", today),
            "eia_news": executor.submit(check_web, "Свежие новости о нефти и газе", today),
        }
        for name, result in checks.items():
            try:
                results[name] = result.result()
            except Exception as error:
                results[name] = {"error": str(error), "type": type(error).__name__}
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return int(any("error" in result or result.get("sufficient") is False
                   for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
