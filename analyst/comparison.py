"""Find comparable annual figures in scoped report excerpts."""
from decimal import Decimal
import re

from .contracts import Evidence, Retrieval

BRENT = re.compile(
    r"energy market indicators ((?:20\d\d ){2}20\d\d) Brent crude oil spot price "
    r"\(dollars per barrel\) (\$\d+(?:\.\d+)? \$\d+(?:\.\d+)? \$\d+(?:\.\d+)?)(?=\s|$)", re.I)
BRENT_PROSE = re.compile(
    r"Brent (?:crude oil )?(?:spot )?price will average \$(\d+(?:\.\d+)?) "
    r"per barrel(?: \(b\))? in (20\d\d)\b", re.I)
LIQUIDS = re.compile(
    r"Global liquid fuels consumption (falls|rises|declines|increases) by "
    r"(\d+(?:\.\d+)?) million b/d (this year|in 20\d\d)", re.I)
OIL = re.compile(
    r"In (20\d\d)\s*, global oil demand growth is forecast at (?:about )?"
    r"(-?\d+(?:\.\d+)?) mb/d\b", re.I)


def metric(question):
    years = set(re.findall(r"\bна\s+(20\d\d)\b", question, re.I))
    if len(years) != 1 or re.search(r"квартал|фьючерс|WTI|Urals", question, re.I):
        return None
    if re.search(r"\bBrent\b", question, re.I) and re.search(r"средн\w* (?:спотов\w* )?цен", question, re.I):
        return "brent", years.pop()
    if re.search(r"рост|прирост|измен|сниж|увелич", question, re.I) and re.search(r"миров\w* спрос\w* на нефть", question, re.I):
        return "demand", years.pop()


def figure(key, text, date):
    text = " ".join(text.split())
    kind, year = key
    if kind == "brent":
        row = re.search(r"Brent crude oil spot price \(dollars per barrel\)\. ([^\n]+)", text, re.I)
        if row:
            cell = re.search(rf"\b{year}: \$?(\d+(?:\.\d+)?)", row[1])
            if cell:
                return Decimal(cell[1]), row.start()
    if kind == "brent":
        match = BRENT.search(text)
        if match and year in match[1].split():
            return Decimal(match[2].split()[match[1].split().index(year)][1:]), match.start()
        for match in BRENT_PROSE.finditer(text):
            if match[2] == year:
                return Decimal(match[1]), match.start()
    else:
        for match in LIQUIDS.finditer(text):
            period = date[:4] if match[3].lower() == "this year" else match[3][-4:]
            if period == year:
                sign = -1 if match[1].lower() in ("falls", "declines") else 1
                return sign * Decimal(match[2]), match.start()
        for match in OIL.finditer(text):
            if match[1] == year:
                return Decimal(match[2]), match.start()


def prioritize(key, records, result, limit):
    for row in records:
        found = figure(key, row["text"], row["date"])
        if found:
            start = max(0, found[1] - 100)
            fact = Evidence("report", row["title"], row["date"], row["locator"], row["text"][start:])
            rest = tuple(e for e in result.items if e.locator != fact.locator)
            return Retrieval((fact, *rest)[:limit], True)
    return result


def comparison(key, items, refs=(1, 2)):
    if not key or len(items) < 2:
        return ""
    a, b = items[:2]
    first = figure(key, a.excerpt, a.date)
    second = figure(key, b.excerpt, b.date)
    if not first or not second:
        return ""
    x, y = first[0], second[0]
    year = key[1]
    if key[0] == "brent" and a.date < b.date and all("eia.gov/" in e.locator for e in (a, b)):
        change = "снижение на" if x > y else "рост на" if y > x else "изменение на"
        return (f"Средняя цена Brent на {year} год по прогнозам EIA: "
                f"{a.date} — ${x} [{refs[0]}], {b.date} — ${y} [{refs[1]}]. "
                f"По округлённым значениям {change} ${abs(y-x)} за баррель.")
    if key[0] == "demand" and "eia.gov/" in a.locator and "opec.org/" in b.locator:
        leader = "Выше оценка OPEC" if y > x else "Выше оценка EIA" if x > y else "Оценки равны"
        return (f"Изменение спроса в {year} году, млн барр./сут.: EIA ({a.date}) {x:+} [{refs[0]}], "
                f"OPEC ({b.date}) {y:+} [{refs[1]}]. {leader}. Разница — {abs(y-x)} млн барр./сут. "
                "Сравнение ориентировочное: EIA учитывает жидкое топливо, OPEC — нефть.")
    return ""
