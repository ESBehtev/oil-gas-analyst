"""Publish a validated monthly EIA/FRED Brent series for live forecasts."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import io
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

from analyst.forecast import DATASET, RUNTIME_DATASET, load_series


FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MCOILBRENTEU"
COLUMNS = ["observation_date", "MCOILBRENTEU"]
MAX_BYTES = 256 * 1024


def publish(raw, output, today, seed=DATASET):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    if next(reader, None) != COLUMNS:
        raise ValueError("Unexpected FRED CSV columns.")
    current_month = today.replace(day=1).isoformat()
    rows = []
    for row in reader:
        if len(row) != 2:
            raise ValueError("Malformed FRED row.")
        month = datetime.strptime(row[0], "%Y-%m-%d").date()
        if month.day != 1 or month.isoformat() != row[0]:
            raise ValueError("Invalid FRED month.")
        if row[0] < current_month:
            rows.append(row)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        months, _ = load_series(temporary)
        previous, _ = load_series(output if output.exists() else seed)
        if not months or months[0] > previous[0] or months[-1] < previous[-1]:
            raise ValueError("FRED snapshot would remove previously available history.")
        if not output.exists() or temporary.read_bytes() != output.read_bytes():
            temporary.chmod(0o644)
            os.replace(temporary, output)
        return len(months), months[-1]
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNTIME_DATASET)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with urlopen(FRED_CSV, timeout=20) as response:
                raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("FRED response exceeds the size limit.")
            count, latest = publish(raw, args.output, datetime.now(timezone.utc).date())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Brent refresh failed: {error}\n")
    print(f"Brent: {count} observations through {latest:%Y-%m}", flush=True)


if __name__ == "__main__":
    main()
