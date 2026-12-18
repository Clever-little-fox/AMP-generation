#!/usr/bin/env python3
"""审计 DBAASP 列表并筛选候选。"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from common import ROOT

STANDARD = set('ACDEFGHIKLMNPQRSTVWY')
PAGE_RE = re.compile(r'peptides_offset_(\d+)\.json$', re.I)


def write_csv(path, rows, columns):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='DBAASP list JSON audit and screening')
    parser.add_argument('--input', required=True, help='Folder containing peptides_offset_*.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/processed/dbaasp_audit')
    parser.add_argument('--min-length', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=50)
    args = parser.parse_args()
    source, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    pages = sorted((p for p in source.glob('peptides_offset_*.json') if PAGE_RE.search(p.name)),
                   key=lambda p: int(PAGE_RE.search(p.name).group(1)))
    if not pages:
        raise SystemExit(f'No peptides_offset_*.json files in {source}')

    records, invalid_pages, page_rows, seen_ids, totals = [], [], [], set(), []
    for page in pages:
        offset = int(PAGE_RE.search(page.name).group(1))
        try:
            with page.open(encoding='utf-8') as f:
                payload = json.load(f)
            if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
                raise ValueError('Expected dict with data list')
            data = payload['data']
            total = payload.get('totalCount')
            if isinstance(total, int): totals.append(total)
            for item in data:
                if not isinstance(item, dict):
                    continue
                ident = item.get('id')
                if ident is not None and ident in seen_ids:
                    continue
                if ident is not None: seen_ids.add(ident)
                records.append(item)
            page_rows.append(
                {'file': page.name, 'offset': offset, 'records': len(data), 'totalCount': total, 'status': 'ok'})
        except (OSError, ValueError, json.JSONDecodeError) as e:
            invalid_pages.append(f'{page.name}: {e}')
            page_rows.append(
                {'file': page.name, 'offset': offset, 'records': '', 'totalCount': '', 'status': 'invalid'})

    rows = []
    for item in records:
        seq = item.get('sequence') or ''
        seq = seq.strip() if isinstance(seq, str) else ''
        complexity = item.get('complexity')
        if isinstance(complexity, dict): complexity = complexity.get('name', '')
        complexity = str(complexity or '').strip().lower()
        length = len(seq)
        seq_standard = bool(seq) and all(aa in STANDARD for aa in seq)
        uppercase_standard = bool(seq) and all(aa.upper() in STANDARD for aa in seq)
        term_n = item.get('nTerminus') or item.get('NTerminus')
        term_c = item.get('cTerminus') or item.get('CTerminus')
        monomer = complexity == 'monomer'
        in_range = args.min_length <= length <= args.max_length
        reasons = []
        if not monomer: reasons.append('not_monomer')
        if not seq:
            reasons.append('empty_sequence')
        elif not seq_standard:
            reasons.append('nonstandard_or_case_sensitive_sequence')
        if not in_range: reasons.append('outside_length_range')
        if term_n or term_c: reasons.append('terminal_modification_review')

        sequence_candidate = monomer and seq_standard and in_range
        rows.append({
            'id': item.get('id'), 'dbaaspId': item.get('dbaaspId'), 'name': item.get('name'),
            'complexity': complexity, 'sequence': seq, 'sequence_length': length,
            'api_sequence_length': item.get('sequenceLength'),
            'standard_20aa_exact': seq_standard, 'standard_if_uppercased': uppercase_standard,
            'length_in_range': in_range, 'n_terminus': str(term_n or ''), 'c_terminus': str(term_c or ''),
            'has_terminal_modification': bool(term_n or term_c),
            'sequence_candidate': sequence_candidate,
            'strict_candidate_pending_detail': sequence_candidate and not (term_n or term_c),
            'detail_structure_verified': False,
            'screening_notes': ';'.join(reasons) if reasons else 'pending_detail_structure_check',
        })

    seq_counts = Counter(r['sequence'] for r in rows if r['sequence'])
    for r in rows:
        r['sequence_duplicate_count'] = seq_counts.get(r['sequence'], 0)
    columns = list(rows[0]) if rows else ['id']
    write_csv(out / 'peptides_audit.csv', rows, columns)
    write_csv(out / 'sequence_candidates.csv', [r for r in rows if r['sequence_candidate']], columns)
    write_csv(out / 'priority_detail_ids.csv',
              [{'id': r['id'], 'dbaaspId': r['dbaaspId'], 'sequence': r['sequence']} for r in rows if
               r['sequence_candidate']],
              ['id', 'dbaaspId', 'sequence'])
    write_csv(out / 'page_audit.csv', page_rows, ['file', 'offset', 'records', 'totalCount', 'status'])
    length_bands = {'<8': 0, '8-20': 0, '21-35': 0, '36-50': 0, '51-100': 0, '>100': 0, 'empty': 0}
    for r in rows:
        n = r['sequence_length']
        key = 'empty' if n == 0 else '<8' if n < 8 else '8-20' if n <= 20 else '21-35' if n <= 35 else '36-50' if n <= 50 else '51-100' if n <= 100 else '>100'
        length_bands[key] += 1
    summary = {
        'files_found': len(pages), 'valid_files': len(pages) - len(invalid_pages),
        'records_unique_id': len(rows), 'totalCount_reported': max(totals) if totals else None,
        'coverage_of_reported_total': round(len(rows) / max(totals), 4) if totals and max(totals) else None,
        'complexity_counts': dict(Counter(r['complexity'] for r in rows)),
        'standard_20aa_exact': sum(r['standard_20aa_exact'] for r in rows),
        'standard_if_uppercased': sum(r['standard_if_uppercased'] for r in rows),
        'has_terminal_modification': sum(r['has_terminal_modification'] for r in rows),
        'sequence_candidates': sum(r['sequence_candidate'] for r in rows),
        'candidates_without_terminal_modifications': sum(r['strict_candidate_pending_detail'] for r in rows),
        'duplicate_sequence_groups': sum(n > 1 for n in seq_counts.values()),
        'duplicate_sequence_records': sum(n for n in seq_counts.values() if n > 1),
        'length_distribution': length_bands,
        'invalid_files': invalid_pages,
        'notes': ['Candidates are NOT verified linear/unmodified: requires detailed JSON.',
                  'No MIC or Gram-negative species classification is possible from list records alone.',
                  'This script does not download any records or modify original JSON.']
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'\nOutputs: {out.resolve()}')


if __name__ == '__main__': main()
