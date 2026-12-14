"""Проверки, которые можно выполнить без второго вызова модели."""

from decimal import Decimal
import re


NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")


def numbers(text):
    text = re.sub(r"(?<=\d)\.\s+(?=\d\b)", ".", text)
    return {Decimal(x.replace(",", ".")) for x in NUMBER.findall(text)}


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
        if re.search(r"https?://|www\.|\[\d+\]", finding.text, re.I):
            continue
        sources = [indexed[i - 1] for i in finding.sources]
        text = " ".join(f"{s['title']} {s['date']} {s['excerpt']}" for s in sources)
        if not numbers(finding.text) <= numbers(text):
            continue
        accepted.append(finding)
    return accepted
