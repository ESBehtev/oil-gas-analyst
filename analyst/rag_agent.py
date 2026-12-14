"""Deterministic annual STEO table tool used by the report research graph."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from .contracts import Evidence
from .retrieval import DATASET, ISSUE_MONTH, issue_date_range, requested_publishers
from .steo_tables import table_chunks


REPORTS = DATASET.parents[2] / "reports"
YEAR = re.compile(r"\b(?:в|на|за)\s+(20\d{2})\s+год(?:у|а)?\b", re.I)
OTHER_PERIOD = re.compile(r"квартал|полугоди|месяц|сезон|весн|летом|осен|зим|\b(?:Q[1-4]|[1-4]Q)\b", re.I)
METRICS = (
    (r"(?:цен\w*|стоимост\w*)[^?]*\bBrent\b|\bBrent\b[^?]*цен", "Brent crude oil spot price", "Средняя спотовая цена Brent"),
    (r"бензин\w*[^?]*розниц|рознич\w*[^?]*бензин", "Retail gasoline price", "Розничная цена бензина в США"),
    (r"(?=.*\bСША\b)(?=.*добыч)(?=.*(?:сыр\w*\s+нефт|нефт\w*))", "U.S. crude oil production", "Добыча сырой нефти в США"),
    (r"\bHenry Hub\b", "Natural gas price at Henry Hub", "Средняя цена Henry Hub"),
    (r"(?=.*\bСША\b)экспорт\w*[^?]*\b(?:СПГ|LNG)\b", "U.S. liquefied natural gas gross exports", "Валовой экспорт СПГ из США"),
    (r"(?:дол[яиеюь]\w*|процент)[^?]*природн\w* газ", "generation from Natural gas", "Доля газа в электрогенерации США"),
    (r"(?:дол[яиеюь]\w*|процент)[^?]*угол", "generation from Coal", "Доля угля в электрогенерации США"),
    (r"(?:дол[яиеюь]\w*|процент)[^?]*(?:\bВИЭ\b|возобновляем)", "generation from Renewables", "Доля ВИЭ в электрогенерации США"),
    (r"(?:дол[яиеюь]\w*|процент)[^?]*(?:\bАЭС\b|атомн|ядерн)", "generation from Nuclear", "Доля АЭС в электрогенерации США"),
    (r"\bВВП\s+США\b", "U.S. GDP", "Темп роста ВВП США"),
    (r"выброс\w*[^?]*(?:CO[2₂]|СО[2₂])[^?]*\bСША\b", "U.S. CO2 emissions", "Выбросы CO₂ в США"),
)
UNITS = {
    "dollars per barrel": "долл. США за баррель",
    "dollars per gallon": "долл. США за галлон",
    "million barrels per day": "млн баррелей в сутки",
    "dollars per million British thermal units": "долл. США за млн БТЕ",
    "billion cubic feet per day": "млрд куб. футов в сутки",
    "billion metric tons": "млрд метрических тонн",
    "percentage change": "%",
    "percent": "%",
}


@dataclass(frozen=True)
class TableFact:
    metric: str
    year: str
    value: str
    unit: str
    source: Evidence

    def render(self):
        amount = self.value + "%" if self.unit == "%" else f"{self.value} {self.unit}"
        return f"{self.metric}, {self.year} год — {amount} [1]"


def annual_table_fact(question, client, reports_dir: Path = REPORTS):
    publishers = requested_publishers(question)
    if publishers and publishers != ("U.S. Energy Information Administration",):
        return None
    bounds = issue_date_range(question)
    if not bounds:
        return None
    target = ISSUE_MONTH.sub(" ", question)
    years = YEAR.findall(target)
    if (len(years) != 1 or len(re.findall(r"\b20\d{2}\b", target)) != 1
            or OTHER_PERIOD.search(target)
            or re.search(r"сравн|почему|причин|\bи\s+(?:сколько|как|како\w*|каку\w*|каки\w*)\b|\bна сколько\b|изменил|пересмотр|динамик|разниц|прибав|снизил", target, re.I)):
        return None
    if re.search(r"\b(?:WTI|Urals|Юралс|Россия|России|Китай\w*|Европ\w*|ЕС|ОПЕК|OPEC)\b|"
                 r"фьючерс|контракт|спред|(?:январ|феврал|март|апрел|май|мая|мае|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*\b",
                 target, re.I):
        return None
    if re.search(r"дол[яиеюь]\w*|процент", target, re.I) and not (
        re.search(r"\bСША\b",target,re.I) and re.search(r"генерац|выработк|электр", target,re.I)
    ):
        return None
    metrics = [(label, name) for pattern, label, name in METRICS if re.search(pattern, target, re.I)]
    if len(metrics) != 1:
        return None
    label, metric = metrics[0]
    start, end = bounds
    pdf = reports_dir / f"eia-steo-{start[:7]}.pdf"
    if not pdf.is_file():
        return None
    result = client.request("POST", "/collections/steo/points/scroll", {
        "filter": {"must": [
            {"key": "date", "range": {"gte": start, "lt": end}},
            {"key": "page", "match": {"value": 3}},
            {"key": "publisher", "match": {"value": "U.S. Energy Information Administration"}},
        ]},
        "limit": 1, "with_payload": True, "with_vector": False,
    }, missing_ok=True)
    if not result or not result["points"]:
        return None
    record = result["points"][0]["payload"]
    raw = pdf.read_bytes()
    if sha256(raw).hexdigest() != record.get("sha256"):
        return None
    from pypdf import PdfReader

    pages = PdfReader(BytesIO(raw)).pages
    if len(pages) < 3:
        return None
    rows = table_chunks(pages[2].extract_text() or "", record)
    candidates = []
    for row in rows:
        match = re.fullmatch(r"(.+) \(([^()]+)\)\. (.+)\.", row["text"])
        if not match or not re.search(rf"\b{re.escape(label)}\b", match[1], re.I):
            continue
        value = re.search(rf"(?:^|; ){years[0]}: (\$?[-+]?\d+(?:\.\d+)?%?)(?=;|$)", match[3])
        if value and match[2] in UNITS:
            source = Evidence("report", record["title"], record["date"], record["locator"], row["text"])
            candidates.append(TableFact(metric, years[0], value[1].strip("$%"), UNITS[match[2]], source))
    return candidates[0] if len(candidates) == 1 else None
