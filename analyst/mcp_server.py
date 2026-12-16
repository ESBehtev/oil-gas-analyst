"""Read-only MCP adapter for external clients. stdout is reserved for stdio."""
from dataclasses import asdict
from datetime import date
from functools import lru_cache
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from .agent import calculate_brent
from .retrieval import LiveReports, search_scopes
from .routing import Route
from .settings import request_budget
from .skills import SKILLS, compare_result
from .web import EnergyWebSearch

server = FastMCP("oil-gas-analyst")
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False)
Question = Annotated[str, Field(min_length=1, max_length=2000)]


@lru_cache(maxsize=1)
def reports():
    return LiveReports()


def retrieve(search, question):
    if not question.strip():
        raise ValueError("Пустой вопрос")
    try:
        with request_budget():
            return search.search(question)
    except (RuntimeError, ValueError, OSError):
        raise ValueError("Источник временно недоступен") from None


@server.tool(annotations=READ)
def search_reports(question: Question) -> dict[str, object]:
    """Find report passages with publication dates and original page URLs."""
    return asdict(retrieve(reports(), question))


@server.tool(annotations=READ)
def compare_reports(question: Question) -> dict[str, object]:
    """Retrieve both issues or publishers. Only supported annual metrics yield a computed difference."""
    scopes = search_scopes(question)
    if len(scopes) < 2:
        raise ValueError("Укажите два выпуска или двух издателей")
    result = retrieve(reports(), question)
    summary = compare_result(question, result)
    return {"scopes": scopes, "comparison": summary or None,
            "items": [asdict(item) for item in result.items]}


@server.tool(annotations=READ)
def market_update(question: Question) -> dict[str, object]:
    """Get dated Brent evidence or market news from configured providers. May use search credits."""
    return asdict(retrieve(EnergyWebSearch(), question))


@server.tool(annotations=READ)
def forecast_brent(horizon: Annotated[int, Field(ge=1, le=3)], as_of: date | None = None) -> dict[str, object]:
    """Compute a baseline Brent forecast. Optional as_of must be YYYY-MM-01."""
    if as_of and as_of.day != 1:
        raise ValueError("Используйте первое число месяца")
    return calculate_brent(Route(intent="forecast", benchmark="Brent", horizon_months=horizon, as_of=as_of))


def register(skill):
    @server.prompt(name=skill.name, description=skill.description)
    def prompt() -> str:
        return skill.instructions


for skill in SKILLS.values():
    register(skill)


@server.resource("analyst://skills/catalog")
def catalog() -> dict[str, object]:
    """Installed skills and their content revisions."""
    return {s.name: {"version": s.version, "description": s.description} for s in SKILLS.values()}


if __name__ == "__main__":
    server.run(transport="stdio")
