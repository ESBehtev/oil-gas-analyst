import io
import unittest
from datetime import date
from zipfile import ZipFile

from analyst.forecast import current_world_crude_supply
from scripts.expand_sources import archive_months


def workbook():
    output = io.BytesIO()
    with ZipFile(output, "w") as book:
        book.writestr("xl/sharedStrings.xml", "<sst><si><t>copr_world</t></si><si><t>Nov</t></si></sst>")
        book.writestr("xl/workbook.xml", '<workbook xmlns:r="r"><sheets><sheet name="Dates" r:id="r1"/><sheet name="3atab" r:id="r2"/></sheets></workbook>')
        book.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="r1" Target="worksheets/a.xml"/><Relationship Id="r2" Target="worksheets/b.xml"/></Relationships>')
        book.writestr("xl/worksheets/a.xml", '<worksheet><c r="D7"><v>202611</v></c></worksheet>')
        book.writestr("xl/worksheets/b.xml", '<worksheet><c r="B3"><v>2026</v></c><c r="B4" t="s"><v>1</v></c><c r="A7" t="s"><v>0</v></c><c r="B7"><v>78.5</v></c></worksheet>')
    return output.getvalue()


class ScenarioSourceTests(unittest.TestCase):
    def test_supply_reads_historical_month_from_eia_workbook(self):
        result = current_world_crude_supply(date(2026, 11, 1), today=date(2026, 12, 10),
                                            opener=lambda *args, **kwargs: io.BytesIO(workbook()))
        self.assertEqual(result, 78.5)

    def test_current_workbook_cannot_be_used_for_historical_backtest(self):
        with self.assertRaisesRegex(ValueError, "историческую базу"):
            current_world_crude_supply(date(2025, 12, 1), today=date(2026, 12, 10))

    def test_archive_months_cross_year(self):
        self.assertEqual(list(archive_months(date(2025, 12, 1), date(2026, 2, 1))),
                         [date(2025, 12, 1), date(2026, 1, 1), date(2026, 2, 1)])
