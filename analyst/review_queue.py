"""Durable local queue for optional post-answer reviews."""
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from .skills import select


def enqueue_review(question, answer):
    directory = Path(os.environ["OUROBOROS_REVIEW_QUEUE"])
    directory.mkdir(parents=True, exist_ok=True)
    job = {
        "skills": [{"name": s.name, "version": s.version, "criteria": s.instructions}
                   for s in select(question, answer.steps)],
        "question": question,
        "answer": answer.message,
        "forecast": answer.forecast,
        "sources": [item.locator for item in answer.evidence],
        "excerpts": [item.excerpt[:750] for item in answer.evidence[:5]],
        "steps": list(answer.steps),
    }
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(job, file, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, directory / f"{uuid4().hex}.pending.json")
