from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analyst.contracts import Evidence
from analyst.ingest import ReportChunk
from scripts.fetch_latest_report import ARCHIVE_URL
from scripts.update_corpus import update_corpus


class UpdateCorpusTests(unittest.TestCase):
    def test_expanded_shards_are_included_only_for_enabled_publishers(self):
        issue = (date(2026, 10, 6), ARCHIVE_URL.replace("outlook.php", "archives/oct26.pdf"))
        with TemporaryDirectory() as folder:
            output = Path(folder) / "index"
            reports = Path(folder) / "reports"
            extra = output / "extra-sources"
            extra.mkdir(parents=True)
            (extra / "opec-2025-01.jsonl").write_text('{"id":"opec-extra"}\n')
            (extra / "iea-2025-01.jsonl").write_text('{"id":"iea-extra"}\n')
            base = output / "base.jsonl"
            base.write_text('{"id":"base"}\n')
            opec = output / "opec.jsonl"
            opec.write_text('{"id":"opec"}\n')
            with patch("scripts.update_corpus.process_issue", return_value=(base, None)), \
                 patch("scripts.update_corpus.update_issue", return_value=opec):
                result = update_corpus([issue], reports, output, {}, include_opec=True)
            records = [json.loads(line)["id"] for line in (output / "steo.jsonl").read_text().splitlines()]
            self.assertEqual(result["reports"], 3)
            self.assertEqual(records, ["base", "opec", "opec-extra"])

    def test_new_release_reuses_existing_pdf_and_extracted_chunks(self):
        october = (date(2026, 10, 6), ARCHIVE_URL.replace("outlook.php", "archives/oct26.pdf"))
        november = (date(2026, 11, 10), ARCHIVE_URL.replace("outlook.php", "archives/nov26.pdf"))

        def extract(path, *, title, date, url):
            return [ReportChunk(path.stem, 3, Evidence("report", title, date, url + "#page=3", "Brent"))]

        with TemporaryDirectory() as folder:
            reports = Path(folder) / "reports"
            output = Path(folder) / "index"
            with (
                patch("scripts.update_corpus.read_pdf", return_value=b"%PDF-1.7\n%%EOF") as download,
                patch("scripts.update_corpus.extract_report", side_effect=extract) as parse,
            ):
                self.assertEqual(update_corpus([october], reports, output, {})["reports"], 1)
                result = update_corpus([november, october, october], reports, output, {})
                self.assertEqual(result, {"reports": 2, "failures": []})
                self.assertEqual([call.args[0] for call in download.call_args_list], [october[1], november[1]])
                self.assertEqual(parse.call_count, 2)
            records = [json.loads(line) for line in (output / "steo.jsonl").read_text().splitlines()]
        self.assertEqual([record["locator"] for record in records], [november[1] + "#page=3", october[1] + "#page=3"])
