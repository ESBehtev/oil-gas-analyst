"""Boundaries between routing, evidence retrieval and numerical forecasting."""
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class Evidence:
    kind: Literal["report", "web"]
    title: str
    date: str
    locator: str  # Page for a report or canonical URL for a web result.
    excerpt: str


@dataclass(frozen=True)
class Retrieval:
    items: tuple[Evidence, ...]
    sufficient: bool


@dataclass(frozen=True)
class Forecast:
    benchmark: str
    as_of: str
    horizon_months: int
    method: str
    estimate: float
    lower: float
    upper: float
    coverage: float
    unit: str


class Search(Protocol):
    def search(self, question: str) -> Retrieval: ...


class PriceModel(Protocol):
    def predict(self, question: str) -> Forecast | None: ...


@dataclass(frozen=True)
class Answer:
    message: str
    steps: tuple[str, ...]
    evidence: tuple[Evidence, ...] = ()
    forecast: Forecast | None = None
