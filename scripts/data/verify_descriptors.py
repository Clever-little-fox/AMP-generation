"""用独立公式复核保存的基础描述符。"""
import json, math, sys
from pathlib import Path
import numpy as np

from common import ROOT, read_csv
sys.path.insert(0, str(ROOT / 'src'))
from amp_generation.paths import DATA_DIR
from amp_generation.descriptors import BASE_FEATURES as FEATURES, CONFIG, describe_base as describe
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, help="Optional report file; source tables are never modified")
    parser.add_argument('--split', choices=('train', 'val', 'test', 'all'), default='train')
    args = parser.parse_args()
    cfg = CONFIG
    rows = []
    names = ('train', 'val', 'test') if args.split == 'all' else (args.split,)
    for name in names:          #检查数据集划分文件存在与各条数据划分标签匹配
        group = read_csv(args.data_dir / f'{name}.csv')
        if not group or any(r['split'] != name for r in group):
            raise ValueError(f'Empty or mismatched split: {name}')
        rows.extend(group)
    if len({r['peptide_id'] for r in rows}) != len(rows):           #重复检查
        raise ValueError('Duplicate IDs')
    maximum_error = 0.0
    for row in rows:
        s = row['sequence'];
        n = len(s)

        h = 10.0 ** (-cfg['ph']);
        groups = []
        for aa, pka in cfg['positive_sidechain_pka'].items(): groups.extend([(1, pka)] * s.count(aa))
        for aa, pka in cfg['negative_sidechain_pka'].items(): groups.extend([(-1, pka)] * s.count(aa))
        groups.append((1, cfg['n_terminal_residue_pka'].get(s[0], cfg['n_terminal_default_pka'])))
        groups.append((-1, cfg['c_terminal_residue_pka'].get(s[-1], cfg['c_terminal_default_pka'])))
        expected_charge = sum(
            h / (h + 10.0 ** (-pka)) if sign == 1 else -(10.0 ** (-pka)) / (h + 10.0 ** (-pka)) for sign, pka in groups)
        values = np.array([cfg['moment_scale'][aa] for aa in s])
        expected_moment = abs(np.dot(values, np.exp(1j * np.arange(n) * np.deg2rad(cfg['moment_angle_degrees'])))) / n
        expected = {'length': n, 'net_charge': expected_charge, 'gravy_kd': np.mean([cfg['gravy_scale'][aa] for aa in s]),
                    'hydrophobic_moment': expected_moment,
                    'hydrophobic_fraction': np.mean([aa in cfg['hydrophobic_residues'] for aa in s]),
                    'aromatic_fraction': np.mean([aa in cfg['aromatic_residues'] for aa in s])}
        for key, aa in [('lysine_fraction', 'K'), ('arginine_fraction', 'R'), ('histidine_fraction', 'H'),
                        ('glycine_fraction', 'G'), ('proline_fraction', 'P')]: expected[key] = np.mean([x == aa for x in s])
        for k, v in expected.items():
            error = abs(float(row[k]) - v);
            maximum_error = max(maximum_error, error)
            assert error < 1e-11, (row['peptide_id'], k, error)

    a = describe('AAAAAAAA')
    assert a['length'] == 8 and a['hydrophobic_fraction'] == 1 and a['gravy_kd'] == 1.8
    assert all(a[k] == 0 for k in
               ['lysine_fraction', 'arginine_fraction', 'histidine_fraction', 'aromatic_fraction', 'glycine_fraction',
                'proline_fraction'])
    expected_alanine_charge = 1 / (1 + 10 ** (7 - 7.59)) - 1 / (1 + 10 ** (3.55 - 7))
    assert math.isclose(a['net_charge'], expected_alanine_charge, abs_tol=1e-12)

    for bad in ['', 'aaaaAAAA', 'AAAAAAAX', 'AAAAAAA', 'A' * 51]:
        try:
            describe(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Bad sequence accepted')
    for s in [rows[0]['sequence'], rows[-1]['sequence'], 'DEKRHCYA']:
        assert math.isclose(describe(s)['hydrophobic_moment'], describe(s[::-1])['hydrophobic_moment'],
                            abs_tol=1e-12)
    report = {'status': 'passed', 'verified_sequences': len(rows), 'verified_features_per_sequence': len(FEATURES),
              'maximum_absolute_numeric_error': float(maximum_error), 'split': args.split, 'data_dir': str(args.data_dir.resolve()),
              'charge_reference': 'independent group protonation using Ka and H+',
              'moment_reference': 'NumPy complex-vector sum',
              'additional_checks': ['homogeneous-chain analytic values', 'invalid character and length rejection',
                                    'moment magnitude reversal invariance'],
              'numpy_version': np.__version__}
    if args.out:
        if args.out.exists():
            parser.error('Report file already exists')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
