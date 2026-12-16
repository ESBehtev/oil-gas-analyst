"""Parse structured rows from EIA STEO overview tables."""
import re

HEADER = re.compile(r"U\.S\. energy market indicators\s+((?:20\d{2}\s+){2}20\d{2})")
VALUE = r"[-+]?\$?\d+(?:\.\d+)?%?"
ROW = re.compile(rf"([A-Za-z][^$%]*?)\s+({VALUE})\s+({VALUE})\s+({VALUE})(?=\s|$)")
GENERATION = {"Natural gas", "Coal", "Renewables", "Nuclear", "Wind", "Solar",
              "Conventional hydropower", "Other energy sources"}


def table_chunks(text, page_record):
    """Emit complete rows of the three-year overview table, if present."""
    normalized = " ".join(text.split())
    header = HEADER.search(normalized)
    if not header:
        return []
    years = header[1].split()
    if [int(year) for year in years] != list(range(int(years[0]), int(years[0]) + 3)):
        raise ValueError(f"Unexpected table years on {page_record['locator']}")
    table = normalized[header.end():].split("Data source:", 1)[0].strip()
    if table == normalized[header.end():].strip():
        raise ValueError(f"No end marker on {page_record['locator']}")
    table = table.replace("Shares of U.S. electricity generation", "")
    rows = []
    end = 0
    for match in ROW.finditer(table):
        if table[end:match.start()].strip():
            raise ValueError(f"Unparsed table content on {page_record['locator']}")
        label, *values = match.groups()
        end = match.end()
        if label in GENERATION:
            label = f"Share of U.S. electricity generation from {label} (percent)"
        elif "(" not in label or not label.endswith(")"):
            raise ValueError(f"Missing unit on {page_record['locator']}: {label}")
        cells = "; ".join(f"{year}: {value}" for year, value in zip(years, values, strict=True))
        rows.append({**page_record, "id": f"{page_record['id']}:table-v1:{len(rows)}",
                     "text": f"{label}. {cells}.",
                     "table": {"parser": "steo-overview-v1", "metric": label,
                               "aggregation": "annual", "values": dict(zip(years, values, strict=True))}})
    if table[end:].strip() or not rows:
        raise ValueError(f"Incomplete table on {page_record['locator']}")
    return rows
