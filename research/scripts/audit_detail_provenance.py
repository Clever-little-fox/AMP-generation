"""逐条审计原始详情的字段来源、覆盖率及恢复任务适用性。"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/data'))
from parse_dbaasp_details import numeric_concentration


def present(value):
    if isinstance(value,str):
        return bool(value.strip())
    if isinstance(value,dict):
        return any(present(v) for v in value.values())
    return value is not None and value != []


def write_csv(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8-sig') as file:
            fields=list(dict.fromkeys(k for row in rows for k in row))
            writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def field_policy(field):
    """按已核对的数据库说明及本地字段结构分类，不替代原论文核验。"""
    if field=='physicoChemicalProperties':
        return 'sequence_calculated','exclude','数据库性质计算器输出；其中 ID 还可能包含完整序列。'
    if field in ('structureModel','opms'):
        return 'computed_structure','exclude','完整化学结构的模型或膜定位链接，不是未知序列的独立测量。'
    if field in ('sequence','smiles','uniprots','id','dbaaspId','url','name','majorName','articles','noteReference'):
        return 'answer_or_identity','exclude_as_features','完整答案、化学编码、可回查答案的标识符或可能含答案的自由文本。'
    if field in ('targetActivities','hemoliticCytotoxicActivities','antibiofilmActivities','synergies'):
        return 'reported_experiment','conditional_candidate','原始数值、单位、终点、对象及条件联合使用；需实际已知并保留删失与区间。'
    if field=='synthesisType':
        return 'reported_metadata','coarse_candidate','仅使用低基数类别，不输入条目标识。'
    if field=='sourceGenes':
        return 'mixed_metadata_identity','taxonomy_only','只考虑来源分类；基因、位点、登录号及链接可能回查完整答案。'
    if field in ('targetGroups','targetObjects'):
        return 'curated_annotation','provenance_review','标签未逐条标明实验验证强度；只在任务输入已知时使用。'
    if field=='pdbs':
        return 'structure_link_unverified','review_backbone_only','需核对实验方法，禁用完整侧链身份和可回查序列的 PDB 编号。'
    if field=='sequenceLength':
        return 'template_observable','use_if_known','本任务模板已知长度；不是独立测量证明。'
    if field in ('nTerminus','cTerminus','NTerminus','CTerminus','intrachainBonds','interchainBonds',
                 'coordinationBonds','unusualAminoAcids','monomers','complexity','pubChem'):
        return 'chemistry_or_structure_annotation','review_or_constant','需核对实验或相似性推断来源；当前 v2 多为恒定或未记录。'
    return 'unresolved','review','尚无足够来源证据，先不进入模型。'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=ROOT/'data/raw/dbaasp/details')
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/processed/dbaasp_split_v2/split_manifest.csv')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    with args.manifest.open(encoding='utf-8-sig') as file:
        manifest=list(csv.DictReader(file))
    members={r['peptide_id']:r for r in manifest}
    counts=defaultdict(Counter); values=defaultdict(Counter)
    properties=defaultdict(Counter); assays=defaultdict(Counter)
    endpoints=defaultdict(Counter); units=defaultdict(Counter)
    assay_fields=defaultdict(Counter); model_protocols=Counter()
    unknown=[]; invalid=[]; seen=Counter(); membership=Counter()
    digest=hashlib.sha256()
    for path in sorted(args.raw.glob('*.json')):
        data=path.read_bytes();digest.update(path.name.encode());digest.update(data)
        try:
            r=json.loads(data)
            pid=str(r['id']);seq=r['sequence']
        except (ValueError,KeyError,TypeError) as error:
            invalid.append(dict(file=path.name,error=str(error)));continue
        seen[pid]+=1
        split=members[pid]['split'] if pid in members else 'outside_v2'
        if pid in members:
            assert seq==members[pid]['sequence'],pid
            membership[split]+=1
        cohorts=['all_raw']+([split] if pid in members else [])
        features=set()
        for key,value in r.items():
            for cohort in cohorts:
                counts[(key,'key_exists')][cohort]+=1
                if present(value):
                    counts[(key,'nonempty')][cohort]+=1
            if isinstance(value,dict) and value.get('name'):
                for cohort in cohorts: values[(key,cohort)][value['name']]+=1
        for key in ('targetObjects','targetGroups'):
            for item in r.get(key) or []:
                for cohort in cohorts:
                    if item.get('name'): values[(key,cohort)][item['name']]+=1
        source_present=set()
        for item in r.get('sourceGenes') or []:
            for key in ('source','kingdom','subkingdom'):
                value=item.get(key)
                if isinstance(value,dict): value=value.get('name')
                if present(value):
                    source_present.add(key)
                    for cohort in cohorts: values[('sourceGenes.'+key,cohort)][str(value).strip()]+=1
        for key in source_present:
            for cohort in cohorts: counts[('sourceGenes.'+key,'nonempty')][cohort]+=1
        for p in r.get('physicoChemicalProperties') or []:
            for cohort in cohorts:
                properties[(p.get('name',''),cohort)]['records']+=1
                if p.get('name')=='ID':
                    properties[(p['name'],cohort)]['equals_full_sequence']+=int(p.get('value')==seq)
        model=r.get('structureModel') or {}
        if model:
            model_protocols[model.get('protocolDescription','')]+=1
        for section in ('targetActivities','hemoliticCytotoxicActivities','antibiofilmActivities','synergies'):
            rows=r.get(section) or []
            row_fields=set()
            for a in rows:
                if not isinstance(a,dict):
                    unknown.append(dict(file=path.name,section=section));continue
                group=a.get('activityMeasureGroup') or a.get('activityMeasureForLysisGroup') or {}
                group=group.get('name','') if isinstance(group,dict) else str(group)
                endpoint=a.get('activityMeasureValue') or a.get('activityMeasureForLysisValue') or group
                unit=(a.get('unit') or {}).get('name','').strip()
                numeric_field='fici' if section=='synergies' else 'concentration'
                status,_=numeric_concentration(a.get(numeric_field))
                for cohort in cohorts:
                    assays[(section,cohort)]['rows']+=1
                    assays[(section,cohort)][status]+=1
                    endpoints[(section,cohort)][str(endpoint)]+=1
                    units[(section,cohort)][unit]+=1
                for key,value in a.items():
                    if present(value):
                        row_fields.add(key)
                        for cohort in cohorts: assay_fields[(section,key,'rows')][cohort]+=1
                if section=='targetActivities' and group=='MIC' and endpoint=='MIC':
                    features.add('MIC_any')
                    if status=='exact' and unit.replace('μ','µ')=='µM':
                        features.add('MIC_exact_native_uM')
                        target=(a.get('targetSpecies') or {}).get('name','')
                        if target=='Escherichia coli ATCC 25922': features.add('ecoli25922_MIC_exact_native_uM')
                if section=='hemoliticCytotoxicActivities' and (a.get('targetCell') or {}).get('name')=='Human erythrocytes':
                    features.add('human_erythrocyte_any')
            for cohort in cohorts:
                if rows: assays[(section,cohort)]['peptides']+=1
                for key in row_fields: assay_fields[(section,key,'peptides')][cohort]+=1
        for feature in features:
            for cohort in cohorts: counts[(feature,'eligible_reported_assay')][cohort]+=1
    assert set(members)<=set(seen),'Missing v2 details'
    assert all(n==1 for n in seen.values()),'Duplicate detail IDs'
    cohorts=('all_raw','train','val','test')
    write_csv(args.out/'field_coverage.csv',[dict(field=k,metric=m,**{c:v[c] for c in cohorts}) for (k,m),v in sorted(counts.items())])
    policies=[]
    for (key,metric),coverage in sorted(counts.items()):
        if metric!='key_exists': continue
        kind,usage,reason=field_policy(key)
        nonempty=counts.get((key,'nonempty'),Counter())
        policies.append(dict(field=key,source_class=kind,restoration_use=usage,reason=reason,
                             **{c:nonempty[c] for c in cohorts}))
    write_csv(args.out/'field_provenance.csv',policies)
    write_csv(args.out/'assay_field_coverage.csv',[dict(section=s,field=k,metric=m,**{c:v[c] for c in cohorts}) for (s,k,m),v in sorted(assay_fields.items())])
    summary=dict(raw_unique_details=len(seen),v2_matched=dict(membership),invalid=invalid,unexpected_assay_shapes=unknown,
        detail_content_sha256=digest.hexdigest(),manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        assays=[dict(section=s,cohort=c,**dict(v)) for (s,c),v in sorted(assays.items())],
        endpoints=[dict(section=s,cohort=c,counts=dict(v)) for (s,c),v in sorted(endpoints.items())],
        units=[dict(section=s,cohort=c,counts=dict(v)) for (s,c),v in sorted(units.items())],
        categorical_values=[dict(field=k,cohort=c,counts=dict(v)) for (k,c),v in sorted(values.items())],
        structure_model_protocols=dict(model_protocols),
        properties=[dict(property=k,cohort=c,**dict(v)) for (k,c),v in sorted(properties.items())],
        notes=['Presence is not proof of experimental provenance or deployment availability.',
               'Assay raw concentration and unit retained; API activity field not treated as raw measurement.',
               'Native uM here means raw JSON unit, not independently confirmed original publication unit.',
               'Counts use exact manifest ID representatives, not sequence-matched unselected duplicate entries.'])
    (args.out/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(raw_unique_details=len(seen),v2_matched=dict(membership),invalid=len(invalid),fields=len(policies)),ensure_ascii=False))


if __name__=='__main__':
    main()
