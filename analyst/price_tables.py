"""Validated price tables. Layout extraction preserves header and row boundaries."""
from dataclasses import dataclass, asdict
from decimal import Decimal
import re

VERSION = 'price-table-v1'
MONTHS = {m.lower(): i for i, m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(), 1)}


@dataclass(frozen=True)
class PriceCell:
    benchmark: str
    price_type: str
    period: str
    aggregation: str
    value: str
    unit: str = 'USD/bbl'


def opec_cells(layout):
    lines = [' '.join(line.split()).replace('M ay', 'May') for line in layout.splitlines()]
    for index, line in enumerate(lines):
        for month in MONTHS:
            pattern = r'\b' + r'\s*'.join(month) + r'\b'
            line = re.sub(pattern, month.title(), line, flags=re.I)
        lines[index] = line.replace('future s', 'futures').replace('NY MEX', 'NYMEX').replace('Bre nt', 'Brent').replace('Om an', 'Oman')
    starts = [i for i, line in enumerate(lines) if re.search(r'Table\s+1\s*-\s*2: Crude oil futures, US\$/b', line)]
    if not starts:
        return []
    section = lines[starts[0]:]
    header = next((line for line in section[:6] if line.startswith('Crude oil futures ')), '')
    months = re.findall(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{2})\b', header)
    years = re.findall(r'\b20\d{2}\b', header)
    if len(months) != 4 or len(years) != 2 or not re.search(r'Year-to-date|Annual average', ' '.join(section[:4])):
        raise ValueError('Unrecognised OPEC futures table header')
    first, second, change_to, change_from = months
    if (change_to, change_from) != (second, first):
        raise ValueError('Inconsistent OPEC change columns')
    periods = [f'20{y}-{MONTHS[m.lower()]:02}' for m, y in (first, second)]
    if periods[0] >= periods[1] or years[1] != '20' + second[1]:
        raise ValueError('Inconsistent OPEC periods')
    cells = []
    for line in section[3:]:
        if line.startswith(('Note:', 'Sources:')):
            break
        match = re.fullmatch(r'(ICE Brent|NYM\s*EX WTI|GM\s*E Oman)\s+(.+)', line)
        if not match:
            continue
        values = match[2].split()
        expected = 6 if '%' in header else 5
        if len(values) != expected or any(not re.fullmatch(r'-?\d+\.\d+', v) for v in values):
            raise ValueError('Invalid OPEC futures row')
        if any(Decimal(v) <= 0 for v in values[:2] + values[-2:]):
            raise ValueError('Nonpositive OPEC price')
        if abs(Decimal(values[1]) - Decimal(values[0]) - Decimal(values[2])) > Decimal('.02'):
            raise ValueError('OPEC monthly change does not reconcile')
        name = match[1].replace('NYM EX', 'NYMEX').replace('GM E', 'GME')
        for period, value in zip(periods, values[:2]):
            cells.append(PriceCell(name, 'front_month_futures', period, 'monthly_mean', value))
        for year, value in zip(years, values[-2:]):
            annual = 'Annual average' in ' '.join(section[:4])
            cells.append(PriceCell(name, 'front_month_futures', year if annual else f'{year}-01/{year}-{periods[1][-2:]}', 'annual_mean' if annual else 'year_to_date_mean', value))
    if not any(cell.benchmark == 'ICE Brent' for cell in cells):
        raise ValueError('Missing ICE Brent row')
    return cells


def price_records(layout, record):
    cells = opec_cells(layout)
    result = []
    for index, cell in enumerate(cells):
        text = (f'{cell.benchmark}. Price type: {cell.price_type}. Period: {cell.period}. '
                f'Aggregation: {cell.aggregation}. Price: {cell.value} {cell.unit}. '
                'Monthly and year-to-date averages of front-month futures, not spot prices or spreads.')
        result.append({**record, 'id': f"{record['id']}:{VERSION}:{index}", 'text': text,
                       'table': {'parser': VERSION, **asdict(cell)}})
    return result


def lookup_opec(question, records, reports_dir):
    """Use validated monthly cells for a single scoped Brent report request."""
    from hashlib import sha256
    from pypdf import PdfReader
    from .contracts import Evidence, Retrieval
    from .retrieval import issue_date_range
    if not re.search(r'opec|опек', question, re.I) or not re.search(r'brent|брент', question, re.I):
        return None
    if re.search(r'eia|steo|спред|spread|M1/M3|среднегод|на\s+20\d\d\s+год', question, re.I):
        return None
    bounds = issue_date_range(question)
    selected = [r for r in records if 'opec.org/' in r.get('url', '') and
                (not bounds or bounds[0] <= r['date'] < bounds[1])]
    if not selected:
        return None
    source = max(selected, key=lambda r: r['date'])
    filename = source.get('filename')
    if not filename:
        return None
    path = reports_dir / filename
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != source.get('sha256'):
        return None
    found = []
    for i, page in enumerate(PdfReader(path).pages[:20], 1):
        plain = page.extract_text() or ''
        if 'Crude oil futures' not in plain or 'ICE Brent' not in plain:
            continue
        try:
            cells = opec_cells(page.extract_text(extraction_mode='layout'))
        except ValueError:
            continue
        cells = [c for c in cells if c.benchmark == 'ICE Brent' and c.aggregation == 'monthly_mean']
        if cells:
            text = '\n'.join(f'ICE Brent front-month futures, monthly average for {c.period}: {c.value} USD/bbl.' for c in cells)
            text += '\nParser metadata (not a quotation from OPEC): price_type=front_month_futures; aggregation=monthly_mean. Daily spot and monthly futures prices have different definitions.'
            found.append(Evidence('report', source['title'], source['date'], f"{source['url']}#page={i}", text))
    return Retrieval(tuple(found), True) if found else None
