"""Публичные тезисы Oil Market Report на сайте IEA."""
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
