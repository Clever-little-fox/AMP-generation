"""核对划分、标准化与可选最近邻检查。"""
import argparse
import csv, json, math, random
from fractions import Fraction
from pathlib import Path
import numpy as np
from common import edit_distance

from common import ROOT
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed/dbaasp_split_v2')
    parser.add_argument('--out', type=Path, required=True, help='Fresh report directory; source data is read-only')
    parser.add_argument('--nearest', action='store_true', help='Also run exhaustive held-out nearest-neighbor audit')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output directory must not already exist')
    from common import read_csv
    OUT = args.data_dir
    def read(name): return read_csv(OUT / name)
    tables = {name: read(name + '.csv') for name in ['train', 'val', 'test']}
    run = json.loads((OUT / 'summary.json').read_text());
    expected_rows = run['input_rows'];
    threshold = float(Fraction(run['threshold']))
    scaler = json.loads((OUT / 'scaler.json').read_text());
    features = scaler['features']
    ids = [r['peptide_id'] for table in tables.values() for r in table]
    sequences = [r['sequence'] for table in tables.values() for r in table]
    assert len(ids) == len(set(ids)) == len(sequences) == len(set(sequences)) == expected_rows
    manifest = read('split_manifest.csv');
    cluster_splits = {}
    for r in manifest:
        assert cluster_splits.setdefault(r['cluster_id'], r['split']) == r['split']
    training = tables['train'];
    train_x = np.array([[float(r[k]) for k in features] for r in training])
    assert np.allclose(train_x.mean(axis=0), scaler['mean'], atol=1e-12)
    assert np.allclose(train_x.std(axis=0), scaler['std'], atol=1e-12)
    for name, raw in tables.items():
        scaled = read(name + '_scaled.csv')
        assert [r['peptide_id'] for r in scaled] == [r['peptide_id'] for r in raw]
        x = np.array([[float(r[k]) for k in features] for r in raw])
        z = np.array([[float(r[k]) for k in features] for r in scaled])
        assert np.allclose(z, (x - np.array(scaler['mean'])) / np.array(scaler['scale']), atol=1e-12)

    # 用另一个递推方向复核距离函数，包括空串、插入、删除与替换。
    def reference(a, b):
        table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a) + 1): table[i][0] = i
        for j in range(len(b) + 1): table[0][j] = j
        for j in range(1, len(b) + 1):
            for i in range(1, len(a) + 1): table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1,
                                                             table[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
        return table[-1][-1]

    for a, b, d in [('', 'ABC', 3), ('ABC', 'ABC', 0), ('kitten', 'sitting', 3),
                    ('ABCDEFGH', 'ABCDEFG', 1)]: assert edit_distance(a, b) == d
    rng = random.Random(42)
    for _ in range(300):
        a, b = rng.sample(sequences, 2);
        assert edit_distance(a, b) == reference(a, b)

    args.out.mkdir(parents=True)
    if not args.nearest:
        summary = dict(status='passed', unique_sequences=expected_rows, disjoint_ids=True,
                       cluster_not_split=True, train_only_scaler_verified=True,
                       scaled_values_verified=True, random_distance_checks=300,
                       nearest_neighbor_checked=False)
        (args.out / 'verification.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2))
        return

    # 组成差/长度差给出距离下界，只跳过不可能超过当前最佳值的候选。
    train_seq = [r['sequence'] for r in training];
    lengths = np.array(list(map(len, train_seq)))
    counts = np.array([[s.count(a) for a in 'ACDEFGHIKLMNPQRSTVWY'] for s in train_seq], dtype=np.int16)
    nearest = [];
    distance_calls = 0
    for name in ['val', 'test']:
        for row in tables[name]:
            s = row['sequence'];
            n = len(s);
            longest = np.maximum(n, lengths)
            composition_difference = np.abs(counts - np.array([s.count(a) for a in 'ACDEFGHIKLMNPQRSTVWY'])).sum(axis=1)
            lower = np.maximum(abs(n - lengths), (composition_difference + 1) // 2)
            upper = 1 - lower / longest;
            best = -1.0;
            best_j = None;
            best_distance = None
            for j in np.argsort(-upper, kind='stable'):
                if upper[j] <= best: break
                distance = edit_distance(s, train_seq[j]);
                distance_calls += 1
                similarity = 1 - distance / max(n, len(train_seq[j]))
                if similarity > best: best = similarity;best_j = int(j);best_distance = distance
            assert best < threshold - 1e-12, (row['peptide_id'], best)
            nearest.append(
                dict(peptide_id=row['peptide_id'], split=name, nearest_train_peptide_id=training[best_j]['peptide_id'],
                     edit_distance=best_distance, global_edit_similarity=best))
        print(f'{name}最近邻检查完成', flush=True)
    with (args.out / 'eval_nearest_train.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(nearest[0]));
        writer.writeheader();
        writer.writerows(nearest)
    summary = dict(status='passed', unique_sequences=expected_rows, disjoint_ids=True, cluster_not_split=True,
                   train_only_scaler_verified=True, scaled_values_verified=True, random_distance_checks=300,
                   eval_sequences_with_exact_nearest_train=len(nearest), nearest_search_distance_calls=distance_calls,
                   max_val_to_train_similarity=max(r['global_edit_similarity'] for r in nearest if r['split'] == 'val'),
                   max_test_to_train_similarity=max(
                       r['global_edit_similarity'] for r in nearest if r['split'] == 'test'),
                   metric='global normalized Levenshtein similarity; not alignment identity')
    (args.out / 'verification.json').write_text(json.dumps(summary, indent=2), encoding='utf-8');
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
