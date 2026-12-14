"""Общий бюджет на последовательные обращения к внешним источникам."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
import os
from time import monotonic

_deadline = ContextVar("analyst_deadline", default=None)


def number(key, default, low, high):
    try:
        value = type(default)(os.getenv(key) or default)
    except ValueError:
        raise ValueError(f"{key} должен быть числом.") from None
    if not isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} должен быть в диапазоне от {low} до {high}.")
    return value


@contextmanager
def request_budget():
    token = _deadline.set(monotonic() + number("AGENT_TIMEOUT_SECONDS", 75, 5, 300))
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining(limit):
    end = _deadline.get()
    if end is None:
        return limit
    left = end - monotonic()
    if left <= 0:
        raise TimeoutError("Время ожидания источников истекло.")
    return min(limit, left)
