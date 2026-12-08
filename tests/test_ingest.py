import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analyst.ingest import extract_report
from scripts.fetch_report import fetch


class CorpusTests(unittest.TestCase):
    def test_fragment_keeps_physical_page_after_empty_page(self):
        reader = SimpleNamespace(pages=[
            SimpleNamespace(extract_text=lambda: "First page"),
            SimpleNamespace(extract_text=lambda: ""),
            SimpleNamespace(extract_text=lambda: "Production rose in January"),
        ])
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / "report.pdf"
            pdf.write_bytes(b"fixture")
            with patch.dict("sys.modules", {"pypdf": SimpleNamespace(PdfReader=lambda _: reader)}):
                metadata = dict(title="Report", date="2024-01-09", url="https://example.org/report.pdf")
                chunks = list(extract_report(pdf, **metadata))
                self.assertEqual(chunks, list(extract_report(pdf, **metadata)))
        self.assertEqual([chunk.page for chunk in chunks], [1, 3])
        self.assertEqual(chunks[1].evidence.excerpt, "Production rose in January")
        self.assertEqual(chunks[1].evidence.date, "2024-01-09")
        self.assertEqual(chunks[1].evidence.locator, "https://example.org/report.pdf#page=3")

    def test_verified_download_is_reused_and_bad_download_preserves_file(self):
        content = b"fixture"
        checksum = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.pdf"
            fetch("unused", path, checksum, opener=lambda url, timeout: BytesIO(content))
            fetch("unused", path, checksum, opener=lambda *a, **k: self.fail("cache missed"))
            with self.assertRaisesRegex(ValueError, "do not match"):
                fetch("unused", path, "0" * 64, opener=lambda url, timeout: BytesIO(b"wrong"))
            self.assertEqual(path.read_bytes(), content)
            self.assertEqual(list(path.parent.iterdir()), [path])
