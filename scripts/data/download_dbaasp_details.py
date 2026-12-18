"""下载候选肽的详情并记录进度。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import requests

from common import ROOT
DEFAULT_AUDIT = ROOT / 'data' / 'processed' / 'dbaasp_audit' / 'peptides_audit.csv'
DETAIL_DIR = ROOT / 'data' / 'raw' / 'dbaasp' / 'details'
REPORT_DIR = ROOT / 'data' / 'processed' / 'dbaasp_details'
URL = 'https://dbaasp.org/peptides/{id}'


def truthy(value: str | None) -> bool:
    return str(value).strip().lower() in ('true', '1', 'yes')


def valid_detail(path: Path, peptide_id: int) -> bool:
    try:
        with path.open(encoding='utf-8') as f:
            item = json.load(f)
        return isinstance(item, dict) and str(item.get('id')) == str(peptide_id) and isinstance(
            item.get('targetActivities', []), list)
    except (OSError, ValueError, TypeError):
        return False


def atomic_save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def log_row(path: Path, fields: list[str], record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def main() -> None:
    parser = argparse.ArgumentParser(description='Download screened DBAASP peptide detail records')
    parser.add_argument('--audit', type=Path, default=DEFAULT_AUDIT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--max-new', type=int, default=20, help='Maximum new downloads in this run (default: 20)')
    group.add_argument('--all', action='store_true', help='Attempt all eligible IDs (with resumability)')
    parser.add_argument('--include-modified', action='store_true',
                        help='Include all sequence_candidate rows, not only unmodified-terminal candidates')
    parser.add_argument('--sleep', type=float, default=1.5, help='Seconds between requests (default: 1.5)')
    parser.add_argument('--read-timeout', type=float, default=90)
    parser.add_argument('--connect-timeout', type=float, default=15)
    parser.add_argument('--retries', type=int, default=4)
    parser.add_argument('--max-consecutive-failures', type=int, default=8)
    parser.add_argument('--proxy', default=None, help='Optional SOCKS/HTTP proxy URL; otherwise uses environment settings')
    args = parser.parse_args()
    if args.max_new is not None and args.max_new < 1:
        parser.error('--max-new must be >= 1')
    if args.retries < 1 or args.sleep < 0:
        parser.error('--retries must be >= 1 and --sleep >= 0')
    if not args.audit.exists():
        parser.error(f'Audit CSV not found: {args.audit}')

    eligible = []
    seen = set()
    flag = 'sequence_candidate' if args.include_modified else 'strict_candidate_pending_detail'
    with args.audit.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if flag not in (reader.fieldnames or []) or 'id' not in (reader.fieldnames or []):
            parser.error(f'Audit CSV must contain id and {flag}')
        for row in reader:
            if truthy(row.get(flag)):
                try:
                    peptide_id = int(row['id'])
                except (ValueError, TypeError):
                    continue
                if peptide_id not in seen:
                    eligible.append(peptide_id)
                    seen.add(peptide_id)

    DETAIL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = REPORT_DIR / 'download_log.csv'
    fields = ['timestamp', 'peptide_id', 'status', 'attempts', 'elapsed_s', 'bytes', 'message']
    session = requests.Session()
    session.headers.update({'Accept': 'application/json', 'User-Agent': 'AMP-research-data-client/1.0'})
    if args.proxy:
        session.proxies.update({'http': args.proxy, 'https': args.proxy})

    stats = Counter()
    new_attempted = 0
    consecutive_failures = 0
    print(f'Eligible IDs: {len(eligible)} | audit: {args.audit}')
    print(f'Details: {DETAIL_DIR} | logs: {log_path}')
    try:
        for peptide_id in eligible:
            out = DETAIL_DIR / f'peptide_{peptide_id}.json'
            if valid_detail(out, peptide_id):
                stats['skipped_valid'] += 1
                continue
            if not args.all and new_attempted >= args.max_new:
                break
            new_attempted += 1
            start = time.monotonic()
            last_error = ''
            status = 'failed'
            byte_count = 0
            attempts = 0
            for attempt in range(1, args.retries + 1):
                attempts = attempt
                try:
                    response = session.get(URL.format(id=peptide_id), timeout=(args.connect_timeout, args.read_timeout))
                    if response.status_code in (429, 500, 502, 503, 504):
                        retry_after = response.headers.get('Retry-After')
                        raise requests.HTTPError(f'HTTP {response.status_code}; Retry-After={retry_after}',
                                                 response=response)
                    response.raise_for_status()
                    payload = response.json()
                    if not isinstance(payload, dict) or str(payload.get('id')) != str(peptide_id):
                        raise ValueError(f'Unexpected response structure or ID: {str(payload)[:120]}')
                    if not isinstance(payload.get('targetActivities', []), list):
                        raise ValueError('targetActivities is not a list')
                    atomic_save(out, payload)
                    byte_count = out.stat().st_size
                    status = 'saved'
                    break
                except (requests.RequestException, ValueError, OSError) as e:
                    last_error = str(e).replace('\n', ' ')[:350]
                    if attempt < args.retries:
                        delay = min(60.0, 3.0 * 2 ** (attempt - 1)) + random.uniform(0, 1)
                        if isinstance(e,
                                      requests.HTTPError) and e.response is not None and e.response.status_code == 429:
                            header = e.response.headers.get('Retry-After', '')
                            if re.fullmatch(r'\d+', header):
                                delay = max(delay, min(int(header), 3600))
                        time.sleep(delay)
            elapsed = round(time.monotonic() - start, 2)
            log_row(log_path, fields,
                    {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'peptide_id': peptide_id, 'status': status,
                     'attempts': attempts, 'elapsed_s': elapsed, 'bytes': byte_count,
                     'message': last_error if status == 'failed' else ''})
            stats[status] += 1
            print(
                f'{status.upper():6} id={peptide_id} attempts={attempts} time={elapsed}s {last_error if status == "failed" else ""}',
                flush=True)
            if status == 'failed':
                consecutive_failures += 1
                if consecutive_failures >= args.max_consecutive_failures:
                    print('Too many consecutive failures; stopping safely. Resume by running again.')
                    break
            else:
                consecutive_failures = 0
            time.sleep(args.sleep)
    except KeyboardInterrupt:
        print('\nInterrupted; saved JSON files remain available for resumption.')
    finally:
        report = {'eligible_ids': len(eligible), 'new_attempted': new_attempted, 'saved_this_run': stats['saved'],
                  'failed_this_run': stats['failed'], 'already_valid_skipped': stats['skipped_valid'],
                  'detail_directory': str(DETAIL_DIR), 'log_file': str(log_path),
                  'note': 'List-stage screening only; detail structure and Gram-negative MIC have not yet been validated.'}
        report_path = REPORT_DIR / 'last_download_summary.json'
        atomic_save(report_path, report)
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
