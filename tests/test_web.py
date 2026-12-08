import unittest
from datetime import date
from unittest.mock import Mock

from analyst.web import BRENT_SERIES, EnergyWebSearch, EIA_FEED


CSV = b"observation_date,DCOILBRENTEU\n2026-12-01,98.28\n2026-12-05,\n2026-12-12,999\n"
RSS = b"""<rss><channel>
<item><title>Renewables gain market share</title><link>https://www.eia.gov/news</link>
<pubDate>Tue, 8 Dec 2026 09:00:00 EST</pubDate><description>Summary.</description></item>
<item><title>Renewables gain market share</title><link>https://www.eia.gov/news</link>
<pubDate>Mon, 7 Dec 2026 09:00:00 EST</pubDate><description>Duplicate.</description></item>
<item><title>Old renewables news</title><link>https://www.eia.gov/old</link>
<pubDate>Thu, 1 Oct 2026 09:00:00 EST</pubDate><description>Old item.</description></item>
<item><title>Renewables offsite</title><link>https://example.com/</link>
<pubDate>Tue, 8 Dec 2026 09:00:00 EST</pubDate><description>Offsite.</description></item>
</channel></rss>"""


class WebTests(unittest.TestCase):
    def test_price_preserves_last_observation_and_marks_it_stale(self):
        fetch = Mock(return_value=CSV)
        search = EnergyWebSearch(fetch, today=lambda: date(2026, 12, 9))
        result = search.search("Сколько сейчас стоит Brent?")
        self.assertFalse(result.sufficient)
        self.assertEqual(len(result.items), 1)
        self.assertEqual(result.items[0].date, "2026-12-01")
        self.assertEqual(result.items[0].locator, BRENT_SERIES)
        self.assertIn("98.28", result.items[0].excerpt)
        fetch.assert_called_once()

    def test_recent_price_and_unsupported_benchmark(self):
        fetch = Mock(return_value=CSV)
        search = EnergyWebSearch(fetch, today=lambda: date(2026, 12, 3))
        self.assertTrue(search.search("Какова цена Brent?").sufficient)
        self.assertFalse(search.search("Какая цена WTI сегодня?").items)
        self.assertEqual(fetch.call_count, 1)

    def test_news_filters_by_topic_age_and_publisher(self):
        fetch = Mock(return_value=RSS)
        search = EnergyWebSearch(fetch, today=lambda: date(2026, 12, 9))
        result = search.search("Какие новости про ВИЭ?")
        self.assertTrue(result.sufficient)
        self.assertEqual([item.locator for item in result.items], ["https://www.eia.gov/news"])
        self.assertEqual(result.items[0].date, "2026-12-08")
        fetch.assert_called_once_with(EIA_FEED)
        self.assertFalse(search.search("Какие новости про ОПЕК?").sufficient)
