"""Metadata and transport for additional dated industry reports."""
from urllib.request import Request, urlopen
from analyst.iea import iea_highlights as iea_highlights


OPEC_METADATA = {
    "title": "OPEC Monthly Oil Market Report — March 2025",
    "publisher": "Organization of the Petroleum Exporting Countries",
    "date": "2025-03-12",
    "language": "en",
    "url": "https://www.opec.org/assets/assetdb/momr-march-2025.pdf",
    "filename": "opec-momr-2025-03.pdf",
}


def open_opec(url, *, timeout):
    request = Request(url, headers={"User-Agent": "OilGasAnalyst/1.0", "Accept": "application/pdf"})
    return urlopen(request, timeout=timeout)


IEA_URL = "https://www.iea.org/reports/oil-market-report-september-2026"
IEA_TITLE = "IEA Oil Market Report — September 2026"
