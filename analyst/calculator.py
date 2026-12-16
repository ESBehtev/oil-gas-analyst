"""Arithmetic on verified annual observations."""
from decimal import Decimal


def difference(first: Decimal, second: Decimal, percent: bool):
    delta = second - first
    text = f"{delta:+f}"
    if percent:
        text += f" ({delta * 100 / first:+.2f}%)" if first else " (процент не определён при нулевой базе)"
    return text.replace(".", ",")
