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
        if tag == "tr" or (tag == "td" and self.row is None):
            if self.row is not None:
                self.rows.append(self.row)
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


def archive_issues(html):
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
    return sorted(set(issues), reverse=True)


def latest_issue(html):
    return archive_issues(html)[0]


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
    metadata = issue_metadata(published, url)
    content = read_pdf(url, opener)
    destination = directory / metadata["filename"]
    write_pdf(destination, content)
    return {
        **{key: value for key, value in metadata.items() if key != "filename"},
        "sha256": hashlib.sha256(content).hexdigest(),
        "path": str(destination),
    }


def issue_metadata(published, url):
    slug = url.rsplit("/", 1)[1]
    issue_year = published.year + ((int(slug[3:5]) - published.year + 50) % 100 - 50)
    issue = f"{issue_year:04d}-{MONTHS.index(slug[:3]) + 1:02d}"
    return {
        "title": f"Short-Term Energy Outlook — {issue}",
        "publisher": "U.S. Energy Information Administration",
        "date": published.isoformat(),
        "language": "en",
        "url": url,
        "filename": f"eia-steo-{issue}.pdf",
    }


def read_pdf(url, opener):
    content = read_source(url, 32 * 1024 * 1024, opener)
    if not content.startswith(b"%PDF-") or not content.rstrip().endswith(b"%%EOF"):
        raise ValueError("EIA did not return a complete PDF")
    return content


def write_pdf(destination, content):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(content)
        temporary.chmod(0o644)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)



def main():
    directory = Path(__file__).resolve().parents[1] / "data/reports"
    try:
        print(json.dumps(fetch_latest(directory), ensure_ascii=False))
    except (OSError, ValueError) as error:
        raise SystemExit(f"STEO download failed: {error}") from None


if __name__ == "__main__":
    main()
