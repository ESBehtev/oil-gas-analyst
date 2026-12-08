"""Build the EIA STEO dataset from dated archive issues and page-level excerpts."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from pypdf.errors import PyPdfError

from analyst.ingest import extract_report
from scripts.fetch_latest_report import (
    ARCHIVE_URL, archive_issues, issue_metadata, read_pdf, read_source, write_pdf,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1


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


def update_corpus(issues, reports, output, pinned, *, opener=urlopen):
    output.mkdir(parents=True, exist_ok=True)
    shards = []
    failures = []
    seen = set()
    for published, url in issues:
        if url in seen:
            continue
        seen.add(url)
        metadata = issue_metadata(published, url)
        try:
            shards.append(update_issue(metadata, reports, output, pinned, opener))
        except (OSError, ValueError, PyPdfError) as error:
            failures.append({"url": url, "error": str(error)})
    if shards:
        with NamedTemporaryFile(dir=output, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                for shard in shards:
                    with shard.open("rb") as source:
                        shutil.copyfileobj(source, temp)
                temp.flush()
                temp_path.replace(output / "steo.jsonl")
            finally:
                temp_path.unlink(missing_ok=True)
    return {"reports": len(shards), "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=date.fromisoformat, help="Earliest release date (YYYY-MM-DD)")
    parser.add_argument("--archive-html", type=Path, help="Local copy of the EIA archive page")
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
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"STEO corpus update failed: {error}") from None
    print(json.dumps(result, ensure_ascii=False))
    if result["failures"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
