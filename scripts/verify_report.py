"""Verify the pinned January 2024 EIA report with the actual PDF parser."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.ingest import extract_report


def main():
    from pypdf import PdfReader

    source = json.loads((ROOT / "data/report_sources.json").read_text(encoding="utf-8"))
    path = ROOT / "data/reports/eia-steo-2024-01.pdf"
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != source["sha256"]:
        raise ValueError("Report does not match the pinned SHA-256")
    pages = len(PdfReader(path).pages)
    if pages != 52:
        raise ValueError(f"Expected 52 physical pages, got {pages}")
    metadata = {key: source[key] for key in ("title", "date", "url")}
    chunks = list(extract_report(path, **metadata))
    if chunks != list(extract_report(path, **metadata)):
        raise ValueError("Repeated extraction changed chunk IDs or evidence")
    if len({chunk.id for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")
    quote = "Brent crude oil spot price (dollars per barrel)"
    matches = [chunk for chunk in chunks if chunk.page == 3 and quote in chunk.evidence.excerpt]
    if not matches:
        raise ValueError("Brent reference missing from physical page 3")
    for chunk in chunks:
        if chunk.evidence.date != source["date"]:
            raise ValueError("Publication date was not preserved")
        if chunk.evidence.locator != f'{source["url"]}#page={chunk.page}':
            raise ValueError("Physical page locator was not preserved")
    print(json.dumps({
        "status": "passed", "sha256": checksum, "physical_pages": pages,
        "chunks": len(chunks), "date": source["date"],
        "control_page": 3, "quote": quote, "locator": matches[0].evidence.locator,
        "stable_chunk_ids": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
