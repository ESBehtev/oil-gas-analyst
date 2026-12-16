"""Packaged instructions shared by LangGraph, MCP and the review queue."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from ..comparison import comparison, metric
from ..retrieval import issue_date_range, issue_month, search_scopes
from ..routing import split_mixed_question


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str
    version: str


def load(path):
    raw = path.read_text(encoding="utf-8")
    _, header, body = raw.split("---", 2)
    fields = dict(line.split(": ", 1) for line in header.strip().splitlines())
    if fields["name"] != path.parent.name or not body.strip():
        raise ValueError(f"Invalid skill {path}")
    return Skill(fields["name"], fields["description"], body.strip(), sha256(raw.encode()).hexdigest()[:12])


SKILLS = {s.name: s for s in map(load, sorted(Path(__file__).parent.glob("*/SKILL.md")))}


def select(question, steps):
    names = []
    if "forecast" in steps:
        names.append("brent-forecast")
    if "reports" in steps:
        report, _ = split_mixed_question(question)
        names.append("compare-reports" if len(search_scopes(report)) > 1 else "report-research")
    if "web" in steps:
        names.append("market-update")
    return [SKILLS[name] for name in names]


def compare_result(question, result):
    parts = search_scopes(question)
    if len(parts) != 2 or not result.sufficient or len(result.items) < 2:
        return ""
    key = metric(question)
    if not key:
        return ""
    def candidates(part):
        bounds = issue_date_range(part)
        return [(i, item) for i, item in enumerate(result.items, 1)
                if item.kind == "report" and (not bounds or bounds[0][:7] == issue_month(asdict(item)))]

    right = candidates(parts[1])
    for i, first in candidates(parts[0]):
        for j, second in right:
            if i != j:
                summary = comparison(key, (first, second), (i, j))
                if summary:
                    return summary
    return ""
