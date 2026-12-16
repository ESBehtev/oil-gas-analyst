"""Enrich existing corpus with validated price rows from its pinned PDFs."""
import argparse
import hashlib
import json
from pathlib import Path
from pypdf import PdfReader
from analyst.price_tables import price_records
from analyst.steo_tables import table_chunks


def enrich(records, reports):
    groups = {}
    for row in records:
        if 'table' not in row:
            groups.setdefault(row['url'], []).append(row)
    added, errors = [], []
    for url, rows in groups.items():
        base = rows[0]
        if not ('opec.org' in url or 'eia.gov' in url):
            continue
        if not any('Crude oil futures' in r.get('text', '') or 'energy market indicators' in r.get('text', '') for r in rows):
            continue
        filename = base.get('filename')
        if not filename:
            continue
        path = reports / filename
        if not path.is_file():
            errors.append({'file': filename, 'error': 'Missing PDF'}); continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != base['sha256']:
            errors.append({'file': filename, 'error': 'SHA-256 mismatch'}); continue
        reader = PdfReader(path)
        pages = range(min(20, len(reader.pages))) if 'opec.org' in url else range(min(4, len(reader.pages)))
        for index in pages:
            record = {**base, 'id': f"{base['sha256']}:table-page:{index+1}", 'page': index+1, 'locator': f'{url}#page={index+1}'}
            page = reader.pages[index]
            try:
                if 'opec.org' in url:
                    plain = page.extract_text() or ''
                    if 'Crude oil futures' not in plain or 'ICE Brent' not in plain:
                        continue
                    added.extend(price_records(page.extract_text(extraction_mode='layout'), record))
                else:
                    for row in table_chunks(page.extract_text() or '', record):
                        row.setdefault('table', {'parser': 'steo-overview-v1'})
                        added.append(row)
            except ValueError as exc:
                errors.append({'file': filename, 'page': index+1, 'error': str(exc)})
    clean = [row for row in records if 'table' not in row]
    return clean + added, errors, len(added)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('data/index/steo/steo.jsonl'))
    p.add_argument('--reports', type=Path, default=Path('data/reports'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    records, errors, count = enrich([json.loads(l) for l in a.dataset.read_text().splitlines()], a.reports)
    a.output.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    a.output.with_suffix('.errors.json').write_text(json.dumps(errors, ensure_ascii=False, indent=2))
    print(json.dumps({'rows': count, 'errors': len(errors), 'records': len(records)}))

if __name__ == '__main__':
    main()
