"""Extract report evidence with physical PDF page numbers."""
from dataclasses import dataclass
import hashlib
from io import BytesIO

from .contracts import Evidence


@dataclass(frozen=True)
class ReportChunk:
    id: str
    page: int
    evidence: Evidence


def extract_report(path, *, title, date, url):
    from pypdf import PdfReader

    content = path.read_bytes()
    source_hash = hashlib.sha256(content).hexdigest()
    for page_number, page in enumerate(PdfReader(BytesIO(content)).pages, start=1):
        words = (page.extract_text() or "").split()
        for start in range(0, len(words), 260):
            excerpt = " ".join(words[start:start + 320])
            yield ReportChunk(
                id=f"{source_hash}:v1:{page_number}:{start}",
                page=page_number,
                evidence=Evidence("report", title, date, f"{url}#page={page_number}", excerpt),
            )
            if start + 320 >= len(words):
                break
