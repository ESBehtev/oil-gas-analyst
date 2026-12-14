"""Dated energy releases and published daily Brent prices from EIA/FRED."""
import csv
from datetime import date, datetime, timedelta, timezone
from .iea import iea_highlights
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from html import unescape
import io
import logging
import os
import re
from urllib.parse import urlsplit
from urllib.request import urlopen
from xml.etree import ElementTree

from .settings import remaining
from .contracts import Evidence, Retrieval


logger = logging.getLogger(__name__)

EIA_FEED = "https://www.eia.gov/rss/todayinenergy.xml"
BRENT_SERIES = "https://fred.stlouisfed.org/series/DCOILBRENTEU"
BRENT_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU"
SEARCH_DOMAINS = ("eia.gov", "iea.org", "opec.org", "reuters.com", "europa.eu", "gov.uk", "treasury.gov")
BRENT_TITLE = "Brent spot · EIA/FRED"
MAX_BYTES = 512 * 1024
PRICE_MAX_AGE_DAYS = 5
NEWS_MAX_AGE_DAYS = 30
BRENT = re.compile(r"\bbrent\b|\bбрент\w*", re.I)
OTHER_BENCHMARK = re.compile(r"\b(?:wti|urals|юралс)\b", re.I)
PRICE = re.compile(r"цен[аыуеой]|котиров|сколько\s+(?:\w+\s+){0,2}стоит|стоимост|\bprices?\b|\bquote\b", re.I)
TOPICS = (
    (r"\b(?:brent|брент\w*)\b", r"\bbrent\b"),
    (r"\bwti\b", r"\b(?:wti|west texas intermediate)\b"),
    (r"\b(?:urals|юралс)\b", r"\burals\b"),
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
    with urlopen(url, timeout=remaining(12)) as response:
        if urlsplit(response.geturl()).hostname != urlsplit(url).hostname:
            raise ValueError("Unexpected source domain.")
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


def tavily_search(key, question, today):
    import httpx

    try:
        response = httpx.post(
            "https://api.tavily.com/search", headers={"Authorization": f"Bearer {key}"},
            json={"query": question[:400], "topic": "news", "search_depth": "basic",
                  "max_results": 6, "time_range": "month", "include_published_date": True,
                  "auto_parameters": False,
                  "include_domains": SEARCH_DOMAINS}, timeout=remaining(8),
        )
        response.raise_for_status()
        document = response.json()
        results = document.get("results") if isinstance(document, dict) else None
        if not isinstance(results, list):
            return Retrieval((), False)
    except (httpx.HTTPError, ValueError):
        logger.warning("Tavily search unavailable")
        return Retrieval((), False)

    items = {}
    for result in results:
        fields = ("url", "published_date", "title", "content")
        if not isinstance(result, dict) or not all(isinstance(result.get(k), str) for k in fields):
            continue
        url = result["url"].strip()
        try:
            parsed = urlsplit(url)
            host = parsed.hostname or ""
        except ValueError:
            continue
        if parsed.scheme != "https" or not any(host == domain or host.endswith("." + domain)
                                               for domain in SEARCH_DOMAINS):
            continue
        try:
            day = datetime.fromisoformat(result.get("published_date") or "").date()
        except ValueError:
            try:
                day = parsedate_to_datetime(result.get("published_date") or "").date()
            except (TypeError, ValueError, OverflowError):
                continue
        if not 0 <= (today - day).days <= NEWS_MAX_AGE_DAYS:
            continue
        title = (result.get("title") or "").strip()
        content = (result.get("content") or "").strip()
        if "oil demand" in question.lower() and not re.search(
            r"(?:oil|liquid fuels|petroleum).{0,35}(?:demand|consumption)|demand for oil|спрос\w* на нефть",
            title + " " + content, re.I):
            continue
        if title and content and url not in items:
            items[url] = Evidence("web", title, day.isoformat(), url, content[:700])
        if len(items) == 3:
            break
    return Retrieval(tuple(items.values()), bool(items))


def iea_demand_news(fetch, today):
    """Проверяем дату публикации, даже если адрес месяца уже доступен."""
    months = ("january february march april may june july august september october november december").split()
    for month in (today, today.replace(day=1) - timedelta(days=1)):
        slug = f"{months[month.month-1]}-{month.year}"
        url = f"https://www.iea.org/reports/oil-market-report-{slug}"
        try:
            stamp, highlights = iea_highlights(fetch(url).decode("utf-8"))
            published = date.fromisoformat(stamp)
        except (OSError, ValueError):
            continue
        if not 0 <= (today - published).days <= NEWS_MAX_AGE_DAYS:
            continue
        for item in highlights:
            if re.search(r"oil demand|demand for oil", item, re.I):
                return Retrieval((Evidence("web", "IEA Oil Market Report · Highlights", stamp, url, item[:1200]),), True)
    return Retrieval((), False)


class EnergyWebSearch:
    def __init__(self, fetch=download, today=lambda: datetime.now(timezone.utc).date(), *,
                 search_key=None):
        self.fetch = fetch
        self.today = today
        self.search_key = os.getenv("TAVILY_API_KEY", "") if search_key is None else search_key

    def search(self, question):
        today = self.today()
        if oil_price_question(question):
            if not BRENT.search(question) or OTHER_BENCHMARK.search(question):
                return Retrieval((), False)
            return price_evidence(self.fetch(BRENT_CSV), today)
        if re.search(r"oil demand|спрос\w* на нефть", question, re.I):
            result = iea_demand_news(self.fetch, today)
            if result.sufficient:
                return result
        if self.search_key:
            result = tavily_search(self.search_key, question, today)
            if result.sufficient:
                return result
        try:
            return news_evidence(self.fetch(EIA_FEED), question, today)
        except ElementTree.ParseError as error:
            raise ValueError("Invalid EIA RSS feed.") from error
