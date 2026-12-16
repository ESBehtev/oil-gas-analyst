import unittest
from analyst.price_tables import opec_cells, price_records

TABLE = '''Table 1 - 2: Crude oil futures, US$/b
Change Year-to-date
Crude oil futures Jan 25 Feb 25 Feb 25/Jan 25 % 2024 2025
ICE Brent 78.35 74.95 -3.40 -4.3 80.40 76.73
Spread
ICE Brent-NYMEX WTI 3.25 3.74 0.49 15.1 5.20 3.48
Sources: ICE and OPEC.'''


class PriceTableTests(unittest.TestCase):
    def test_months_and_ytd_are_distinct(self):
        cells = opec_cells(TABLE)
        self.assertEqual([(c.period, c.value) for c in cells[:2]], [('2025-01','78.35'),('2025-02','74.95')])
        self.assertEqual(cells[-1].aggregation, 'year_to_date_mean')
        self.assertEqual(cells[-1].period, '2025-01/2025-02')
        self.assertEqual(len(cells),4)
        self.assertTrue(all(c.price_type=='front_month_futures' for c in cells))

    def test_changed_layout_without_percentage(self):
        text=TABLE.replace(' % 2024', ' 2024').replace('-3.40 -4.3', '-3.40')
        self.assertEqual(opec_cells(text)[1].value,'74.95')

    def test_rejects_missing_header_and_shifted_columns(self):
        for text in [TABLE.replace('Jan 25 Feb 25 Feb 25/Jan 25','Feb 25 Jan 25 Feb 25/Jan 25'),
                     TABLE.replace('74.95 -3.40','74.95'),TABLE.replace('-3.40 -4.3','-1.00 -4.3')]:
            with self.assertRaises(ValueError):
                opec_cells(text)

    def test_provenance_and_stable_ids(self):
        base={'id':'sha:13','locator':'https://opec.org/report.pdf#page=13','sha256':'sha'}
        rows=price_records(TABLE,base)
        self.assertEqual(rows,price_records(TABLE,base))
        self.assertEqual(rows[1]['locator'],base['locator'])
        self.assertEqual(rows[1]['table']['period'],'2025-02')
        self.assertIn('74.95 USD/bbl',rows[1]['text'])
