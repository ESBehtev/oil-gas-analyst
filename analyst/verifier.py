"""Accept only year-labelled, comparable rows in the selected report."""
from decimal import Decimal
import re

from .comparison import figure

EIA = re.compile(r"((?:20\d\d ){2}20\d\d) Petroleum and other liquid fuels consumption (?:\(a\) )?World total [ .]*((?:\d+\.\d+ ){14}\d+\.\d+)")
OPEC = re.compile(r"4Q\d\d (20\d\d) \1/\d\d (?:(?!Total World).)*?Total World ((?:\d+\.\d+ ){5}\d+\.\d+) (-?\d+\.\d+)")


def baseline(year, publisher, text):
    """Previous annual level in the same table, for a like-for-like decomposition."""
    if publisher == "EIA":
        return annual_value("demand_level", year - 1, publisher, text, "")
    for match in OPEC.finditer(re.sub(r"(?<=\d)\. (?=\d)", ".", text)):
        if match[1] == str(year) and match[0].split()[2].endswith(f"/{(year-1)%100:02d}"):
            return Decimal(match[2].split()[0])


def annual_value(metric, year, publisher, text, published):
    if metric == "brent":
        found = figure(("brent", str(year)), text, published)
        return found[0] if found else None
    text = re.sub(r"(?<=\d)\. (?=\d)", ".", text)
    if publisher == "EIA":
        match = EIA.search(text)
        if match and str(year) in match[1].split():
            i = match[1].split().index(str(year))
            values = list(map(Decimal, match[2].split()[-3:]))
            if metric == "demand_level":
                return values[i]
            if i and int(match[1].split()[i-1]) == year - 1:
                return values[i] - values[i-1]
    else:
        for match in OPEC.finditer(text):
            if match[1] == str(year):
                return Decimal(match[2].split()[-1] if metric == "demand_level" else match[3])
    if metric == "demand_growth":
        found = figure(("demand", str(year)), text, published)
        return found[0] if found else None
