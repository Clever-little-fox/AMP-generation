"""将原始详情展开为实验与序列表。"""
import argparse
import collections
import csv
import json
import math
import re
import zipfile
from pathlib import Path
from common import write_csv

from common import ROOT


def name(value):
    return (value or {}).get('name', '') if isinstance(value, dict) else ''


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def numeric_concentration(value):
    text = str(value or '').strip()
    number = r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    if re.fullmatch(number, text):
        v = float(text)
        return ('exact', v) if math.isfinite(v) and v > 0 else ('nonpositive_or_invalid', '')
    if re.match(r'^(?:>=|<=|>|<|≥|≤)', text):
        return 'censored', ''
    if re.fullmatch(number + r'\s*[-–~]\s*' + number, text):
        return 'range', ''
    return ('missing' if text.lower() in ('', 'na', 'none', 'null', '-') else 'unparsed'), ''


def process(source, output):
    output.mkdir(parents=True, exist_ok=True)
    items = [(str(p.relative_to(source)), p.read_bytes()) for p in sorted(source.glob('*.json'))]
    peptides, activities, cytotoxic, articles, invalid = [], [], [], [], []
    seen = set()
    for filename, data in items:
        try:
            r = json.loads(data)
            if not isinstance(r, dict) or not isinstance(r.get('id'), int) or not isinstance(r.get('sequence'), str):
                raise ValueError('Missing valid id/sequence')
            if r['id'] in seen:
                raise ValueError('Duplicate peptide ID')
            for key in ('targetActivities', 'hemoliticCytotoxicActivities', 'articles'):
                if not isinstance(r.get(key), list):
                    raise ValueError(key + ' must be a list')
                if not all(isinstance(x, dict) for x in r[key]):
                    raise ValueError(key + ' must contain objects')
            seq = r['sequence']
            flags = []

            # 核心筛选规则
            if name(r.get('complexity')).lower() != 'monomer': flags.append('not_monomer')
            if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+', seq): flags.append('nonstandard_sequence')
            if not 8 <= len(seq) <= 50: flags.append('length_outside_8_50')
            if r.get('sequenceLength') != len(seq): flags.append('sequence_length_mismatch')
            for key in ('nTerminus', 'NTerminus', 'cTerminus', 'CTerminus'):
                if r.get(key): flags.append('terminal_modification_recorded'); break
            for key in ('intrachainBonds', 'interchainBonds', 'coordinationBonds', 'unusualAminoAcids', 'monomers'):
                if r.get(key): flags.append(key + '_recorded')

            eligible = not flags
            p = {'peptide_id': r['id'], 'dbaasp_id': r.get('dbaaspId'), 'name': r.get('name'),
                 'sequence': seq, 'length': len(seq), 'complexity': name(r.get('complexity')),
                 'baseline_candidate': eligible, 'review_flags': ';'.join(flags),
                 'target_activity_count': len(r['targetActivities']),
                 'hemolytic_cytotoxic_count': len(r['hemoliticCytotoxicActivities']),
                 'source_file': filename, 'url': r.get('url')}
            for key in ('nTerminus', 'NTerminus', 'cTerminus', 'CTerminus', 'intrachainBonds',
                        'interchainBonds', 'coordinationBonds', 'unusualAminoAcids',
                        'targetGroups', 'physicoChemicalProperties', 'pdbs', 'structureModel'):
                p[key + '_json'] = compact(r.get(key))
            peptides.append(p)
            for a in r['targetActivities']:
                status, value = numeric_concentration(a.get('concentration'))
                group, endpoint = name(a.get('activityMeasureGroup')), str(a.get('activityMeasureValue') or '').strip()
                unit = name(a.get('unit')).strip()
                unit_norm = unit.replace('μ', 'µ')
                row = {'peptide_id': r['id'], 'sequence': seq, 'activity_id': a.get('id'),
                       'target': name(a.get('targetSpecies')), 'measure_group': group,
                       'measure_value': endpoint, 'concentration_raw': a.get('concentration'),
                       'concentration_kind': status, 'concentration_exact': value,
                       'unit_raw': unit, 'unit_normalized': unit_norm,
                       'api_activity_raw': a.get('activity'), 'medium': name(a.get('medium')),
                       'cfu': a.get('cfu'), 'ph': a.get('ph'), 'salt_type': a.get('saltType'),
                       'ionic_strength': a.get('ionicStrength'), 'note': a.get('note'),
                       'reference_local': a.get('reference'), 'baseline_candidate': eligible,
                       'strict_MIC': group == 'MIC' and endpoint == 'MIC',
                       'source_file': filename, 'raw_assay_json': compact(a)}
                activities.append(row)
            for a in r['hemoliticCytotoxicActivities']:
                cytotoxic.append({'peptide_id': r['id'], 'sequence': seq, 'activity_id': a.get('id'),
                                  'target_cell': name(a.get('targetCell')), 'raw_assay_json': compact(a)})
            for i, a in enumerate(r['articles'], 1):
                articles.append({'peptide_id': r['id'], 'article_array_index_1based': i,
                                 'article_id': a.get('id'), 'pubmed_id': (a.get('pubmed') or {}).get('pubmedId'),
                                 'title': a.get('title'), 'year': a.get('year'), 'raw_article_json': compact(a)})
            seen.add(r['id'])
        except (ValueError, TypeError, KeyError) as e:
            invalid.append({'source_file': filename, 'error': str(e)})
    if not peptides:
        raise ValueError('No valid peptide records')
    candidates = [p for p in peptides if p['baseline_candidate']]
    exact = [a for a in activities if a['baseline_candidate'] and a['strict_MIC'] and
             a['concentration_kind'] == 'exact' and a['target'] and a['unit_normalized'] in ('µM', 'µg/ml')]
    native = [a for a in exact if a['unit_normalized'] == 'µM']
    targets = collections.Counter(a['target'] for a in exact)
    summary = {'input_json_files': len(items), 'valid_unique_peptide_ids': len(peptides),
               'invalid_files': invalid, 'unique_sequences_all': len({p['sequence'] for p in peptides}),
               'baseline_candidate_ids': len(candidates),
               'baseline_candidate_unique_sequences': len({p['sequence'] for p in candidates}),
               'review_flag_counts_overlapping': dict(
                   collections.Counter(f for p in peptides for f in p['review_flags'].split(';') if f)),
               'all_target_assays': len(activities), 'hemolytic_cytotoxic_assays': len(cytotoxic),
               'all_assay_measure_counts': dict(collections.Counter(a['measure_group'] for a in activities)),
               'all_assay_concentration_kinds': dict(collections.Counter(a['concentration_kind'] for a in activities)),
               'strict_MIC_all_structures': sum(a['strict_MIC'] for a in activities),
               'baseline_exact_MIC_supported_units': len(exact),
               'baseline_exact_MIC_peptide_ids': len({a['peptide_id'] for a in exact}),
               'baseline_exact_MIC_unique_sequences': len({a['sequence'] for a in exact}),
               'baseline_exact_MIC_unit_counts': dict(collections.Counter(a['unit_normalized'] for a in exact)),
               'baseline_exact_native_uM_assays': len(native),
               'baseline_exact_native_uM_unique_sequences': len({a['sequence'] for a in native}),
               'top_exact_MIC_targets': targets.most_common(15),
               'notes': ['baseline_candidate means no excluded features recorded, not proof of unmodified chemistry.',
                         'MIC requires both group and value equal MIC; MIC50/MIC90 and other endpoints remain separate.',
                         'Use concentration_raw plus unit, never substitute api_activity_raw for censored/range values.',
                         'No mass-to-molar conversion or assay aggregation has been performed.',
                         'Exact MIC exports include all target taxa, not only bacteria.',
                         'Local reference numbers retained; article array index is not a verified reference mapping.',
                         'These are candidate tables, not split or deduplicated final training sets.']}
    for filename, rows, fields in [
        ('peptides.csv', peptides, None), ('activities.csv', activities, None),
        ('hemolytic_cy  totoxic.csv', cytotoxic,
         ['peptide_id', 'sequence', 'activity_id', 'target_cell', 'raw_assay_json']),
        ('articles.csv', articles,
         ['peptide_id', 'article_array_index_1based', 'article_id', 'pubmed_id', 'title', 'year', 'raw_article_json']),
        ('baseline_exact_MIC.csv', exact, list(activities[0])),
        ('baseline_exact_native_uM.csv', native, list(activities[0]))]:
        write_csv(output / filename, rows, fields)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    with (output / 'baseline_sequences.fasta').open('w', encoding='utf-8') as f:
        groups = collections.defaultdict(list)
        for p in candidates: groups[p['sequence']].append(str(p['peptide_id']))
        for seq, ids in sorted(groups.items()): f.write('>DBAASP_ids=' + ','.join(ids) + '\n' + seq + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/raw/dbaasp/details')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/interim/dbaasp_batch')
    args = parser.parse_args()
    process(args.input, args.output)
