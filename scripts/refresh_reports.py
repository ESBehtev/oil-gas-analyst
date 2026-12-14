"""Refresh the EIA archive and the active local Qdrant index in one run."""
import argparse
import fcntl
import json
from urllib.request import urlopen

from analyst.snapshot import persist_snapshot
from analyst.retrieval import QDRANT_URL, Qdrant
from scripts.fetch_latest_report import ARCHIVE_URL, archive_issues, read_source
from scripts.index_reports import index_reports
from scripts.update_corpus import ROOT, update_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--include-opec", action="store_true")
    parser.add_argument("--include-iea", action="store_true")
    args = parser.parse_args()
    output = ROOT / "data/index/steo"
    output.mkdir(parents=True, exist_ok=True)
    try:
        with (output / "refresh.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            qdrant = Qdrant(args.qdrant_url)
            qdrant.request("GET", "/aliases")
            html = read_source(ARCHIVE_URL, 4 * 1024 * 1024, urlopen).decode("utf-8")
            issues = archive_issues(html)
            pinned = json.loads((ROOT / "data/report_sources.json").read_text(encoding="utf-8"))
            dataset = output / "steo.jsonl"
            if dataset.is_file():
                persist_snapshot(dataset, dataset.read_bytes())
            result = update_corpus(
                issues, ROOT / "data/reports", output, {pinned["url"]: pinned["sha256"]},
                workers=args.workers, progress=True, publish_partial=False, include_opec=args.include_opec,
                include_iea=args.include_iea,
            )
            if result["failures"]:
                print(json.dumps(result, ensure_ascii=False))
                parser.exit(1, "STEO refresh stopped before indexing: archive scan incomplete.\n")
            count, name = index_reports(output / "steo.jsonl", qdrant, progress=True)
            print(json.dumps({"reports": result["reports"], "points": count, "collection": name}))
    except BlockingIOError:
        parser.exit(1, "Another STEO refresh is running.\n")
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"STEO refresh failed: {error}\n")


if __name__ == "__main__":
    main()
