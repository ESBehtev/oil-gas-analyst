from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.refresh_brent import publish


class RefreshBrentTests(unittest.TestCase):
    def test_append_complete_month_and_preserve_snapshot_on_invalid_input(self):
        header = b"observation_date,MCOILBRENTEU\n"
        january = b"2026-01-01,70\n"
        march = b"2026-03-01,90\n"
        with TemporaryDirectory() as directory:
            output = Path(directory) / "brent.csv"
            output.write_bytes(header + january)
            self.assertEqual(publish(header + january + b"2026-02-01,80\n" + march,
                                     output, date(2026, 3, 5)), (2, date(2026, 2, 1)))
            snapshot = output.read_bytes()
            self.assertNotIn(march, snapshot)
            for invalid in (header + january + march, header + january, header + january + b"2026-02-01,.\n"):
                with self.assertRaises(ValueError):
                    publish(invalid, output, date(2026, 4, 5))
                self.assertEqual(output.read_bytes(), snapshot)
