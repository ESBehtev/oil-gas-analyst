"""Find and download the latest dated PDF in the EIA STEO archive."""
from datetime import datetime
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin
from urllib.request import urlopen



ARCHIVE_URL = "https://www.eia.gov/outlooks/steo/outlook.php"
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
ISSUE_URL = re.compile(
    r"https://www\.eia\.gov/outlooks/steo/archives/"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\d{2}\.pdf"
)


class ArchiveRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = ([], [])
        if tag == "a" and self.row is not None:
            href = dict(attrs).get("href")
            if href:
                self.row[1].append(urljoin(ARCHIVE_URL, href))

    def handle_data(self, data):
        if self.row is not None:
            self.row[0].append(data)

    def handle_endtag(self, tag):
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def latest_issue(html):
    archive = ArchiveRows()
    archive.feed(html)
    issues = []
    for text, links in archive.rows:
        urls = list(dict.fromkeys(url for url in links if ISSUE_URL.fullmatch(url)))
        dates = re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b", " ".join(text))
        if len(urls) != 1 or len(dates) != 1:
            continue
        try:
            published = datetime.strptime(dates[0], "%m/%d/%Y").date()
        except ValueError:
            continue
        issues.append((published, urls[0]))
    if not issues:
        raise ValueError("No dated STEO PDF releases found in the EIA archive")
    return max(issues)


def read_source(url, limit, opener):
    with opener(url, timeout=30) as response:
        if response.geturl() != url:
            raise ValueError("EIA redirected to an unexpected URL")
        content = response.read(limit + 1)
    if len(content) > limit:
        raise ValueError("EIA response exceeded the size limit")
    return content


def fetch_latest(directory, *, opener=urlopen):
    html = read_source(ARCHIVE_URL, 4 * 1024 * 1024, opener).decode("utf-8")
    published, url = latest_issue(html)
    content = read_source(url, 32 * 1024 * 1024, opener)
    if not content.startswith(b"%PDF-") or not content.rstrip().endswith(b"%%EOF"):
        raise ValueError("EIA did not return a complete PDF")

    directory.mkdir(parents=True, exist_ok=True)
    slug = url.rsplit("/", 1)[1]
    issue_year = published.year // 100 * 100 + int(slug[3:5])
    issue = f"{issue_year:04d}-{MONTHS.index(slug[:3]) + 1:02d}"
    destination = directory / f"eia-steo-{issue}.pdf"
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, delete=False) as output:
            temporary = Path(output.name)
            output.write(content)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return {
        "title": f"Short-Term Energy Outlook — {issue}",
        "publisher": "U.S. Energy Information Administration",
        "date": published.isoformat(),
        "language": "en",
        "url": url,
        "sha256": hashlib.sha256(content).hexdigest(),
        "path": str(destination),
    }


def main():
    directory = Path(__file__).resolve().parents[1] / "data/reports"
    try:
        print(json.dumps(fetch_latest(directory), ensure_ascii=False))
    except (OSError, ValueError) as error:
        raise SystemExit(f"STEO download failed: {error}") from None


if __name__ == "__main__":
    main()
