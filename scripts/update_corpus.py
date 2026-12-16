"""Build the EIA STEO dataset from dated archive issues and page-level excerpts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from pypdf.errors import PyPdfError

from analyst.ingest import extract_report
from scripts.fetch_latest_report import (
    ARCHIVE_URL, archive_issues, issue_metadata, read_pdf, read_source, write_pdf,
)


from scripts.report_sources import IEA_TITLE, IEA_URL, OPEC_METADATA, iea_highlights, open_opec


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 3


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def update_issue(metadata, reports, output, pinned, opener):
    pdf = reports / metadata["filename"]
    expected = pinned.get(metadata["url"])
    content = pdf.read_bytes() if pdf.exists() else b""
    checksum = hashlib.sha256(content).hexdigest()
    valid = content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")
    if not valid or (expected and checksum != expected):
        content = read_pdf(metadata["url"], opener)
        checksum = hashlib.sha256(content).hexdigest()
        if expected and checksum != expected:
            raise ValueError("PDF does not match the pinned SHA-256")
        write_pdf(pdf, content)

    metadata_hash = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    shard = output / "shards" / f"v{SCHEMA_VERSION}-{checksum}-{metadata_hash}.jsonl"
    if not shard.exists():
        chunks = [
            {
                **metadata, "sha256": checksum, "id": chunk.id,
                "page": chunk.page, "locator": chunk.evidence.locator,
                "text": chunk.evidence.excerpt,
            }
            for chunk in extract_report(
                pdf, **{key: metadata[key] for key in ("title", "date", "url")}
            )
        ]
        from scripts.enrich_price_tables import enrich
        chunks, table_errors, _ = enrich(chunks, reports)
        if table_errors:
            shard.parent.mkdir(parents=True, exist_ok=True)
            shard.with_suffix(".tables-errors.json").write_text(json.dumps(table_errors, ensure_ascii=False))
        if not chunks:
            raise ValueError("PDF has no extractable text")
        shard.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=shard.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            write_jsonl(temp_path, chunks)
            temp_path.replace(shard)
        finally:
            temp_path.unlink(missing_ok=True)
    return shard


def process_issue(issue, *, reports, output, pinned, opener):
    published, url = issue
    metadata = issue_metadata(published, url)
    try:
        for attempt in range(3):
            try:
                return update_issue(metadata, reports, output, pinned, opener), None
            except (URLError, TimeoutError) as error:
                if isinstance(error, HTTPError) and error.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                if attempt == 2:
                    raise
                sleep(2 ** attempt)
    except (OSError, ValueError, PyPdfError) as error:
        return None, {"url": url, "error": str(error)}


def collect_results(results, *, progress):
    shards = []
    failures = []
    for index, (shard, error) in enumerate(results, start=1):
        if error:
            failures.append(error)
            if progress:
                print(f"{error['url']}: {error['error']}", file=sys.stderr, flush=True)
        else:
            shards.append(shard)
        if progress and index % 20 == 0:
            print(f"STEO: checked {index}, extracted {len(shards)}", file=sys.stderr, flush=True)
    return shards, failures


def update_iea(output, opener, *, url=IEA_URL, title=IEA_TITLE):
    html = read_source(url, 4 * 1024 * 1024, opener).decode()
    published, items = iea_highlights(html)
    if not items:
        raise ValueError("No searchable IEA highlights")
    checksum = hashlib.sha256(json.dumps([published, items], ensure_ascii=False).encode()).hexdigest()
    records = [
        {"id": f"iea-highlights:{checksum}:{index}", "title": title,
         "publisher": "International Energy Agency", "date": published, "language": "en",
         "url": url, "locator": url, "sha256": checksum, "text": item}
        for index, item in enumerate(items)
    ]
    shard = output / f"iea-highlights-{checksum}.jsonl"
    with NamedTemporaryFile(dir=output, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        write_jsonl(temp_path, records)
        temp_path.replace(shard)
    finally:
        temp_path.unlink(missing_ok=True)
    return shard


def update_corpus(issues, reports, output, pinned, *, opener=urlopen, workers=1, progress=False, publish_partial=True, include_opec=False, include_iea=False):
    output.mkdir(parents=True, exist_ok=True)
    by_url = {}
    for published, url in issues:
        by_url.setdefault(url, (published, url))
    process = partial(process_issue, reports=reports, output=output, pinned=pinned, opener=opener)
    if workers == 1:
        shards, failures = collect_results(map(process, by_url.values()), progress=progress)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            shards, failures = collect_results(pool.map(process, by_url.values()), progress=progress)
    if include_opec:
        try:
            shards.append(update_issue(OPEC_METADATA, reports, output, pinned, open_opec))
        except (OSError, ValueError, PyPdfError) as error:
            failures.append({"url": OPEC_METADATA["url"], "error": str(error)})
    if include_iea:
        try:
            shards.append(update_iea(output, opener))
        except (OSError, ValueError) as error:
            failures.append({"url": IEA_URL, "error": str(error)})
    extra = output / "extra-sources"
    if extra.exists():
        if include_opec:
            shards.extend(sorted(extra.glob("opec-*.jsonl")))
        if include_iea:
            shards.extend(sorted(extra.glob("iea-*.jsonl")))
    # Multiple manifests can reference identical content; publish each shard only once.
    shards = list(dict.fromkeys(shards))
    if shards and (publish_partial or not failures):
        with NamedTemporaryFile(dir=output, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                for shard in shards:
                    with shard.open("rb") as source:
                        shutil.copyfileobj(source, temp)
                temp.flush()
                temp_path.chmod(0o644)
                temp_path.replace(output / "steo.jsonl")
            finally:
                temp_path.unlink(missing_ok=True)
    return {"reports": len(shards), "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=date.fromisoformat, help="Earliest release date (YYYY-MM-DD)")
    parser.add_argument("--archive-html", type=Path, help="Local copy of the EIA archive page")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4,
                        help="Parallel archive workers (default: 4)")
    parser.add_argument("--require-complete", action="store_true",
                        help="Keep the last dataset if any issue fails")
    parser.add_argument("--include-opec", action="store_true")
    parser.add_argument("--include-iea", action="store_true")
    args = parser.parse_args()
    pinned = json.loads((ROOT / "data/report_sources.json").read_text(encoding="utf-8"))
    try:
        if args.archive_html:
            html = args.archive_html.read_text(encoding="utf-8")
        else:
            html = read_source(ARCHIVE_URL, 4 * 1024 * 1024, urlopen).decode("utf-8")
        issues = [(day, url) for day, url in archive_issues(html) if not args.since or day >= args.since]
        if not issues:
            raise ValueError("No matching STEO issues in the requested date range")
        result = update_corpus(
            issues, ROOT / "data/reports", ROOT / "data/index/steo", {pinned["url"]: pinned["sha256"]},
            workers=args.workers, progress=True, publish_partial=not args.require_complete, include_opec=args.include_opec,
            include_iea=args.include_iea,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"STEO corpus update failed: {error}") from None
    print(json.dumps(result, ensure_ascii=False))
    if result["failures"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
