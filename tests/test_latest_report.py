import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from scripts.fetch_latest_report import archive_issues, ARCHIVE_URL, fetch_latest, latest_issue


ARCHIVE = """
<table>
<tr><td>October 2026</td><td>10/6/2026</td><td><a href="archives/oct26.pdf">PDF</a></td></tr>
<tr><td>November 2026</td><td>11/10/2026</td><td><a href="/outlooks/steo/archives/nov26.pdf">PDF</a></td></tr>
<tr><td>December 2026</td><td>12/8/2026</td><td><a href="https://example.org/outlooks/steo/archives/dec26.pdf">PDF</a></td></tr>
</table>
"""
PDF_URL = "https://www.eia.gov/outlooks/steo/archives/nov26.pdf"
PDF_BYTES = b"%PDF-1.7\nfixture\n%%EOF\n"


class Response(BytesIO):
    def __init__(self, content, url):
        super().__init__(content)
        self.url = url

    def geturl(self):
        return self.url


class LatestReportTests(unittest.TestCase):
    def test_selects_latest_official_dated_release(self):
        published, url = latest_issue(ARCHIVE)
        self.assertEqual(published.isoformat(), "2026-11-10")
        self.assertEqual(url, PDF_URL)

    def test_downloads_latest_and_preserves_it_on_invalid_response(self):
        responses = {ARCHIVE_URL: ARCHIVE.encode(), PDF_URL: PDF_BYTES}

        def opener(url, *, timeout):
            self.assertEqual(timeout, 30)
            return Response(responses[url], url)

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            result = fetch_latest(directory, opener=opener)
            destination = directory / "eia-steo-2026-11.pdf"
            self.assertEqual(result["path"], str(destination))
            self.assertEqual(result["date"], "2026-11-10")
            self.assertEqual(result["sha256"], hashlib.sha256(PDF_BYTES).hexdigest())
            responses[PDF_URL] = b"%PDF-1.7\ntruncated"
            with self.assertRaisesRegex(ValueError, "complete PDF"):
                fetch_latest(directory, opener=opener)
            self.assertEqual(destination.read_bytes(), PDF_BYTES)
            self.assertEqual(list(directory.iterdir()), [destination])

    def test_fails_when_archive_has_no_dated_issue(self):
        with self.assertRaisesRegex(ValueError, "No dated STEO"):
            latest_issue('<a href="archives/steo_full.pdf">Full Report</a>')

    def test_reads_archive_rows_without_opening_tr(self):
        html = """
        <table>
        <tr><td>June 2019</td><td>6/11/2019</td><td><a href="archives/jun19.pdf">PDF</a></td></tr>
        <td>July 2019</td><td>7/9/2019</td><td><a href="archives/jul19.pdf">PDF</a></td></tr>
        </table>
        """
        self.assertEqual(len(archive_issues(html)), 2)
        self.assertTrue(latest_issue(html)[1].endswith("/jul19.pdf"))
