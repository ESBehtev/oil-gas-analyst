"""Download the corpus PDF after verifying its SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def fetch(url, destination, expected_sha, *, opener=urlopen):
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha or ""):
        raise ValueError("A verified SHA-256 is required")
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected_sha:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with opener(url, timeout=30) as response:
            with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                temporary = Path(output.name)
                digest = hashlib.sha256()
                for block in iter(lambda: response.read(65536), b""):
                    digest.update(block)
                    output.write(block)
        if digest.hexdigest() != expected_sha:
            raise ValueError("Downloaded bytes do not match the expected SHA-256")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parents[1]
    source = json.loads((root / "data/report_sources.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", help="Verified checksum, required until pinned in the manifest")
    args = parser.parse_args()
    destination = root / "data/reports/eia-steo-2024-01.pdf"
    try:
        fetch(source["url"], destination, source["sha256"] or args.sha256)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(destination)


if __name__ == "__main__":
    main()
