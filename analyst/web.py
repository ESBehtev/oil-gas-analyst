"""Dated energy releases and published daily Brent prices from EIA/FRED."""
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from html import unescape
import io
import re
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from .contracts import Evidence, Retrieval


EIA_FEED = "https://www.eia.gov/rss/todayinenergy.xml"
BRENT_SERIES = "https://fred.stlouisfed.org/series/DCOILBRENTEU"
BRENT_TITLE = "Brent spot · EIA/FRED"
MAX_BYTES = 512 * 1024
PRICE_MAX_AGE_DAYS = 5
NEWS_MAX_AGE_DAYS = 30
BRENT = re.compile(r"\bbrent\b|\bбрент\w*", re.I)
OTHER_BENCHMARK = re.compile(r"\b(?:wti|urals|юралс)\b", re.I)
PRICE = re.compile(r"цен[аыуеой]|котиров|сколько\s+(?:\w+\s+){0,2}стоит|стоимост|\bprices?\b|\bquote\b", re.I)
TOPICS = (
    (r"\b(?:brent|брент\w*)\b", r"\bbrent\b"),
    (r"\b(?:wti|urals)\b|\bюралс\b", r"\b(?:wti|urals|west texas intermediate)\b"),
    (r"\bспг\b|сжиж\w*\s+природн\w*\s+газ|\blng\b", r"\blng\b|liquefied natural gas"),
    (r"переработ|\bнпз\b|\brefiner", r"refiner|refining"),
    (r"газ\w*\s+(?:в\s+)?хранилищ|запас\w*\s+газ|\bgas storage\b", r"natural gas (?:inventor|storage)"),
    (r"\bопек\b|\bopec\b", r"\bopec\b"),
    (r"\bвиэ\b|возобновляем|renewable", r"renewable"),
)
MARKETS = (
    (r"нефт|\boil\b|\bcrude\b", r"\b(?:oil|crude|petroleum)\b"),
    (r"\bгаз[аеоуы]?\b|\bgas\b", r"\bnatural gas\b|\blng\b"),
)


def oil_price_question(question):
    return bool((BRENT.search(question) or OTHER_BENCHMARK.search(question)) and PRICE.search(question)
                and not re.search(r"сравн|разниц|спред|почему|изменил|прогноз|compare|forecast|why", question, re.I))


def download(url):
    request = Request(url, headers={"User-Agent": "OilGasAnalyst/1.0"})
    with urlopen(request, timeout=8) as response:
        payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError("Energy data response is too large.")
    return payload


def price_evidence(payload, today):
    rows = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    if not rows.fieldnames or not {"observation_date", "DCOILBRENTEU"} <= set(rows.fieldnames):
        raise ValueError("Unexpected FRED CSV columns.")
    observations = []
    for row in rows:
        try:
            day = datetime.strptime(row["observation_date"], "%Y-%m-%d").date()
            value = Decimal(row["DCOILBRENTEU"])
        except (ValueError, InvalidOperation, TypeError):
            continue
        if day <= today and value.is_finite() and value > 0:
            observations.append((day, value))
    if not observations:
        return Retrieval((), False)
    day, value = max(observations)
    label = day.isoformat()
    excerpt = f"Последнее опубликованное наблюдение Brent spot за {label} — {value:.2f} USD/барр."
    item = Evidence("web", BRENT_TITLE, label, BRENT_SERIES, excerpt)
    return Retrieval((item,), (today - day).days <= PRICE_MAX_AGE_DAYS)


def news_evidence(payload, question, today):
    terms = [en for ru, en in TOPICS if re.search(ru, question, re.I)]
    if not terms:
        terms = [en for ru, en in MARKETS if re.search(ru, question, re.I)]
    if not terms:
        return Retrieval((), False)
    root = ElementTree.fromstring(payload)
    items = {}
    for entry in root.findall("./channel/item"):
        title = unescape((entry.findtext("title") or "").strip())
        url = (entry.findtext("link") or "").strip()
        summary = unescape((entry.findtext("description") or "").strip())
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "www.eia.gov" or not title or not summary:
            continue
        try:
            day = parsedate_to_datetime(entry.findtext("pubDate") or "").date()
        except (TypeError, ValueError, OverflowError):
            continue
        if not 0 <= (today - day).days <= NEWS_MAX_AGE_DAYS:
            continue
        content = f"{title} {summary}"
        if not any(re.search(term, content, re.I) for term in terms):
            continue
        published = day.isoformat()
        if url not in items or published > items[url].date:
            items[url] = Evidence("web", title, published, url, summary[:700])
    result = tuple(sorted(items.values(), key=lambda item: item.date, reverse=True)[:3])
    return Retrieval(result, bool(result))


class EnergyWebSearch:
    def __init__(self, fetch=download, today=lambda: datetime.now(timezone.utc).date()):
        self.fetch = fetch
        self.today = today

    def search(self, question):
        today = self.today()
        if oil_price_question(question):
            if not BRENT.search(question) or OTHER_BENCHMARK.search(question):
                return Retrieval((), False)
            query = urlencode({"id": "DCOILBRENTEU", "cosd": today - timedelta(days=30)})
            return price_evidence(self.fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?{query}"), today)
        try:
            return news_evidence(self.fetch(EIA_FEED), question, today)
        except ElementTree.ParseError as error:
            raise ValueError("Invalid EIA RSS feed.") from error
