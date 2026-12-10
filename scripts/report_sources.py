"""Metadata and transport for additional dated industry reports."""
from urllib.request import Request, urlopen


OPEC_METADATA = {
    "title": "OPEC Monthly Oil Market Report — March 2025",
    "publisher": "Organization of the Petroleum Exporting Countries",
    "date": "2025-03-12",
    "language": "en",
    "url": "https://www.opec.org/assets/assetdb/momr-march-2025.pdf",
    "filename": "opec-momr-2025-03.pdf",
}


def open_opec(url, *, timeout):
    request = Request(url, headers={"User-Agent": "OilGasAnalyst/1.0", "Accept": "application/pdf"})
    return urlopen(request, timeout=timeout)


def iea_highlights(html):
    """Read the dated public Highlights list from the selected IEA OMR page."""
    from datetime import date
    from html import unescape
    import re

    published = re.search(r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})T', html)
    block = re.search(
        r"<h[2-4]\b[^>]*>\s*Highlights\s*</h[2-4]>\s*</div>\s*<div\b[^>]*>\s*<ul>(.*?)</ul>",
        html, re.DOTALL,
    )
    if not published or not block:
        raise ValueError("Missing IEA publication date or public highlights")
    items = [" ".join(unescape(re.sub(r"<[^>]+>", "", item)).split())
             for item in re.findall(r"<li\b[^>]*>(.*?)</li>", block[1], re.DOTALL)]
    return date.fromisoformat(published[1]).isoformat(), [item for item in items if item]


IEA_URL = "https://www.iea.org/reports/oil-market-report-september-2026"
IEA_TITLE = "IEA Oil Market Report — September 2026"
