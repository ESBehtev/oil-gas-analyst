"""Проверки, которые можно выполнить без второго вызова модели."""

from decimal import Decimal
import re


NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")


def numbers(text):
    text = re.sub(r"(?<=\d)\.\s+(?=\d\b)", ".", text)
    return {Decimal(x.replace(",", ".")) for x in NUMBER.findall(text)}


# Publication dates can support a date in the answer, never a market value.
VALUE = re.compile(
    r"(?<!\w)(?:\$\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*"
    r"(?:%|\$|usd\b|долл|процент|млн|млрд|тыс\.|баррел|б/с))", re.I
)


def backed_values(claim, sources):
    values = {Decimal((a or b).replace(",", ".")) for a, b in VALUE.findall(claim)}
    if not values:
        return True
    content = " ".join(s["excerpt"] for s in sources)
    content = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", content)
    return values <= numbers(content)


def checked_findings(synthesis, indexed, russian):
    """Only direct quotations of numeric values are allowed in report synthesis.

    Calculations have a separate, deterministic response path. Checking a number
    is necessary but does not prove that the interpretation of a source is correct.
    """
    if not synthesis:
        return []
    accepted = []
    for finding in synthesis.findings:
        if not all(1 <= i <= len(indexed) for i in finding.sources):
            continue
        if russian and not re.search("[А-Яа-яЁё]{2,}", finding.text):
            continue
        if re.search(r"compare_reports|search_reports|forecast_brent|market_update|инструмент\w* сравнения|https?://|www\.|\[\d+\]", finding.text, re.I):
            continue
        sources = [indexed[i - 1] for i in finding.sources]
        text = " ".join(f"{s['title']} {s['date']} {s['excerpt']}" for s in sources)
        if not numbers(finding.text) <= numbers(text) or not backed_values(finding.text, sources):
            continue
        accepted.append(finding)
    return accepted
