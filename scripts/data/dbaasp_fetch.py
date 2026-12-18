"""下载 DBAASP 列表分页。"""
import argparse
import datetime as dt
import hashlib
import json
import pathlib
import time
from common import ROOT
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = 'https://dbaasp.org/peptides'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pages', type=int, default=1)
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--sleep', type=float, default=2.0)
    parser.add_argument('--out', type=pathlib.Path, default=ROOT / 'data/raw/dbaasp/peptides')
    args = parser.parse_args()
    if args.pages < 1 or not 1 <= args.limit <= 100:
        parser.error('pages must be positive; limit must be between 1 and 100 (conservative client cap)')
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({'Accept': 'application/json', 'User-Agent': 'AMP-research-data-collector/0.1'})
    retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                    respect_retry_after_header=True)
    session.mount('https://', HTTPAdapter(max_retries=retries))
    manifest = out / 'manifest.jsonl'
    for i in range(args.pages):
        offset = i * args.limit
        dest = out / f'peptides_offset_{offset:07d}.json'
        if dest.exists():
            print('SKIP existing', dest)
            continue
        try:
            resp = session.get(BASE, params={'limit': args.limit, 'offset': offset}, timeout=40)
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            print(f'FAILED offset={offset}: {exc}')
            break
        content = json.dumps(payload, ensure_ascii=False, indent=2)
        dest.write_text(content, encoding='utf-8')
        record = {'source': 'DBAASP', 'url': resp.url, 'retrieved_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'file': str(dest), 'sha256': hashlib.sha256(content.encode('utf-8')).hexdigest(),
                  'top_level_type': type(payload).__name__,
                  'top_level_keys': list(payload)[:30] if isinstance(payload, dict) else None,
                  'list_length': len(payload) if isinstance(payload, list) else None}
        with manifest.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(
            f'SAVED {dest}; top-level type={record["top_level_type"]}, keys={record["top_level_keys"]}, list length={record["list_length"]}')
        if isinstance(payload, list) and len(payload) < args.limit:
            print('Short final page; stopping')
            break
        if i < args.pages - 1:
            time.sleep(args.sleep)
    print('Inspect first JSON response before assuming field names or continuing full export.')


if __name__ == '__main__':
    main()
