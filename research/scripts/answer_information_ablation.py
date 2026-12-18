"""训练并评估答案描述符消融，所有组使用相同冻结遮盖模板。"""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import numpy as np
import torch
from amp_generation.data import PeptideDataset, MASK_ID, TOKEN_TO_ID
from amp_generation.descriptors import (FEATURES, AMINO_ACIDS, CONFIG, MASSES, TRANSFER,
    describe, standardize, condition_scaler)
from amp_generation.paths import DATA_DIR
from amp_generation.plotting import plt, configure_plots, save_figure
from p1_common import build_any_model
from runtime import sha256

spec = importlib.util.spec_from_file_location('primary_training', ROOT / 'scripts/train_p1.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
MODES = ('context', 'visible', 'no_mass', 'no_composition', 'no_both', 'full')
COMPOSITION = tuple(f for f in FEATURES if f.endswith('_fraction'))
LABELS = ('Context only', 'Visible-only proxy', 'No mass', 'No fractions', 'No mass/fractions', 'Exact 13D')


def active_features(mode):
    """比例组包含全部七项残基或残基类别比例。"""
    excluded = set(COMPOSITION) if mode in ('no_composition', 'no_both') else set()
    if mode in ('no_mass', 'no_both'):
        excluded.add('molecular_weight_da')
    if mode == 'context':
        return ('length',)
    return tuple(f for f in FEATURES if f not in excluded)


def make_condition(template, mode, scaler, fill_residue, target=None):
    """无答案组只读取模板；诊断组显式接收完整目标描述符。"""
    if mode == 'context':
        values = [0.] * 13
        values[0] = (len(template)-scaler['mean'][0])/scaler['scale'][0]
        return values
    raw = describe(template.replace('X', fill_residue)) if mode == 'visible' else target
    values = standardize(raw, scaler)
    active = active_features(mode)
    return [v if f in active else 0. for f, v in zip(FEATURES, values)]


def candidate_features(sequences):
    """向量化计算候选描述符，公式与主包保持一致。"""
    ids = np.asarray([[AMINO_ACIDS.index(a) for a in s] for s in sequences])
    n = ids.shape[1]
    counts = np.stack([(ids == j).sum(1) for j in range(20)], axis=1)
    weights = lambda mapping: np.asarray([mapping.get(a, 0.) for a in AMINO_ACIDS])
    positive = {a: 1/(1+10**(CONFIG['ph']-p)) for a,p in CONFIG['positive_sidechain_pka'].items()}
    negative = {a: 1/(1+10**(p-CONFIG['ph'])) for a,p in CONFIG['negative_sidechain_pka'].items()}
    nt = weights({a: 1/(1+10**(CONFIG['ph']-CONFIG['n_terminal_residue_pka'].get(a, CONFIG['n_terminal_default_pka']))) for a in AMINO_ACIDS})
    ct = weights({a: 1/(1+10**(CONFIG['c_terminal_residue_pka'].get(a, CONFIG['c_terminal_default_pka'])-CONFIG['ph'])) for a in AMINO_ACIDS})
    fraction = lambda group: counts[:, [AMINO_ACIDS.index(a) for a in group]].sum(1)/n
    angles = np.arange(n)*np.deg2rad(CONFIG['moment_angle_degrees'])
    moment = weights(CONFIG['moment_scale'])[ids]
    columns = [np.full(len(ids), n), counts @ (weights(positive)-weights(negative))+nt[ids[:,0]]-ct[ids[:,-1]],
        fraction('K'), fraction('R'), fraction('H'), counts @ weights(CONFIG['gravy_scale'])/n,
        fraction(CONFIG['hydrophobic_residues']), fraction(CONFIG['aromatic_residues']),
        np.hypot(moment @ np.cos(angles), moment @ np.sin(angles))/n,
        fraction('G'), fraction('P'), counts @ weights(MASSES)-18.015*(n-1), counts @ weights(TRANSFER)/n]
    return np.stack(columns, axis=1)


def probability_beam(template, probabilities, width=1024):
    """仅按模型概率扩展，不访问目标描述符。"""
    scores = np.zeros(1)
    suffixes = np.empty((1,0), dtype=np.int64)
    for row in probabilities:
        expanded = (scores[:,None]+np.log(np.maximum(row,1e-30))).ravel()
        k = min(width, len(expanded))
        selected = np.argpartition(-expanded,k-1)[:k]
        selected = selected[np.argsort(-expanded[selected], kind='stable')]
        parent, aa = selected//20, selected%20
        suffixes = np.column_stack((suffixes[parent], aa))
        scores = expanded[selected]
    positions = [i for i,a in enumerate(template) if a == 'X']
    sequences = []
    for suffix in suffixes:
        seq = list(template)
        for pos, index in zip(positions,suffix):
            seq[pos] = AMINO_ACIDS[index]
        sequences.append(''.join(seq))
    return sequences


def train_mode(mode, out, epochs):
    """复用主线训练器，仅替换条件构造；按验证损失选择权重。"""
    class Dataset(PeptideDataset):
        def set_scaler(self, scaler):
            self.scaler = scaler
            self.cache = {}

        def __getitem__(self, index):
            sample = super().__getitem__(index)
            sequence = sample['sequence']
            template = ''.join('X' if m else a for a,m in zip(sequence,sample['mask']))
            if mode not in ('context','visible') and sequence not in self.cache:
                self.cache[sequence] = describe(sequence)
            sample['condition'] = torch.tensor(make_condition(template, mode, self.scaler, fill_residue,
                self.cache.get(sequence)), dtype=torch.float32)
            return sample
    train_rows = PeptideDataset('train').rows
    fill_residue = Counter(''.join(r['sequence'] for r in train_rows)).most_common(1)[0][0]
    training.ConditionDataset = Dataset
    saved = sys.argv
    sys.argv = ['train', '--out', str(out), '--epochs', str(epochs), '--patience', str(epochs)]
    try:
        training.main()
    finally:
        sys.argv = saved
    checkpoint = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    checkpoint['run_config'].update(ablation_mode=mode, active_features=list(active_features(mode)),
        fill_residue=fill_residue, ablation_script_sha256=sha256(Path(__file__)))
    torch.save(checkpoint, out/'best.pt')
    (out/'config.json').write_text(json.dumps(checkpoint['run_config'],indent=2),encoding='utf-8')


def evaluate_mode(mode, checkpoint_path, templates, out):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    base = json.loads((DATA_DIR/'scaler.json').read_text())
    scaler = condition_scaler(base, checkpoint['run_config'])
    model = build_any_model(checkpoint['model_config']).to(device).eval()
    model.load_state_dict(checkpoint['model_state'], strict=True)
    fill = checkpoint['run_config'].get('fill_residue', 'K')
    active = [FEATURES.index(f) for f in active_features(mode) if f != 'length']
    records = []
    for number, row in enumerate(templates,1):
        template, original = row['template'], row['original']
        # 完整序列只在诊断组构造条件；无答案组仅在预测结束后评分。
        target = describe(original) if mode not in ('context','visible') else None
        condition = make_condition(template,mode,scaler,fill,target)
        inputs = torch.tensor([[MASK_ID if a=='X' else TOKEN_TO_ID[a] for a in template]], device=device)
        with torch.inference_mode():
            logits = model(inputs, None, torch.tensor([condition],dtype=torch.float32,device=device))
            probs = logits[0,inputs[0]==MASK_ID,2:].softmax(-1).cpu().numpy()
        candidates = probability_beam(template,probs)
        direct = candidates[0]
        if target is not None:
            values = candidate_features(candidates)
            truth = np.asarray([target[f] for f in FEATURES])
            distances = (np.abs(values[:,active]-truth[active])/np.asarray(scaler['scale'])[active]).mean(1)
            candidates = [candidates[i] for i in np.argsort(distances,kind='stable')]
        prediction = candidates[0]
        assert all(a=='X' or a==b for a,b in zip(template,prediction))
        positions = [i for i,a in enumerate(template) if a=='X']
        records.append(dict(mode=mode,peptide_id=row['peptide_id'],cluster_id=row['cluster_id'],
            strategy=row['strategy'],matched=int(row['matched']),masked=len(positions),original=original,
            template=template,direct_prediction=direct,prediction=prediction,direct_top1=int(direct==original),
            top1=int(prediction==original),hit32=int(original in candidates[:32]),
            direct_correct=sum(direct[i]==original[i] for i in positions),correct=sum(prediction[i]==original[i] for i in positions)))
        if number%250==0:
            print(f'{mode}: evaluated {number}/{len(templates)}',flush=True)
    return records


def summarize(records):
    summaries=[]
    for mode in MODES:
        for strategy in ('random','contiguous','protected'):
            for cohort in ('all','matched','long'):
                rows=[r for r in records if r['mode']==mode and r['strategy']==strategy
                    and (cohort=='all' or r['matched']) and (cohort!='long' or r['masked']>=9)]
                if not rows:
                    continue
                n=len(rows);tokens=sum(r['masked'] for r in rows)
                summaries.append(dict(mode=mode,strategy=strategy,cohort=cohort,cases=n,
                    direct_recovered=sum(r['direct_top1'] for r in rows),recovered=sum(r['top1'] for r in rows),
                    direct_rate=sum(r['direct_top1'] for r in rows)/n,rate=sum(r['top1'] for r in rows)/n,
                    token_rate=sum(r['correct'] for r in rows)/tokens,hit32_rate=sum(r['hit32'] for r in rows)/n))
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--templates',type=Path,default=ROOT/'experiments/outputs/frozen_test_masks_v1/per_template.csv')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=dict(seed=42,epochs=args.epochs,selection='minimum validation cross entropy',
        composition_features=list(COMPOSITION),modes={m:list(active_features(m)) for m in MODES},
        visible_proxy='Replace X with most frequent training residue; no complete test descriptors',
        candidate_protocol='Static probability beam 1024; oracle groups rerank by active standardized descriptors only; no joint pruning or swaps',
        caveat='Single seed; oracle ablations retain other answer descriptors; protected mask reveals protected residue locations',
        inputs={str(p):sha256(p) for p in [args.templates,DATA_DIR/'train_scaled.csv',DATA_DIR/'val_scaled.csv',DATA_DIR/'test_scaled.csv',DATA_DIR/'scaler.json',Path(__file__)]})
    (args.out/'results.json').write_text(json.dumps(dict(protocol=protocol,status='training'),indent=2),encoding='utf-8')
    with args.templates.open(encoding='utf-8') as file:
        templates=[r for r in csv.DictReader(file) if r['mode']=='baseline']
    expected={r['peptide_id']:r['sequence'] for r in PeptideDataset('test').rows}
    assert {r['peptide_id']:r['original'] for r in templates}==expected
    assert len(templates)==1525
    # 所有训练完成后才评估测试集，不按测试分数选择超参数。
    for mode in MODES[:-1]:
        print(f'TRAINING {mode}',flush=True)
        train_mode(mode,args.out/mode,args.epochs)
    records=[]
    for mode in MODES:
        path=(ROOT/'experiments/outputs/descriptor_v3_global/best.pt') if mode=='full' else args.out/mode/'best.pt'
        records.extend(evaluate_mode(mode,path,templates,args.out))
    summaries=summarize(records)
    (args.out/'results.json').write_text(json.dumps(dict(protocol=protocol,status='complete',summary=summaries),indent=2),encoding='utf-8')
    with (args.out/'predictions.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    with (args.out/'summary.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    configure_plots()
    fig,axes=plt.subplots(1,3,figsize=(16,5.8))
    for ax,strategy in zip(axes,('random','contiguous','protected')):
        rows={r['mode']:r for r in summaries if r['strategy']==strategy and r['cohort']=='all'}
        x=np.arange(6)
        ax.bar(x-.18,[100*rows[m]['direct_rate'] for m in MODES],.36,label='Direct model')
        ax.bar(x+.18,[100*rows[m]['rate'] for m in MODES],.36,label='Available-feature ranking')
        ax.set_xticks(x,LABELS,rotation=45,ha='right');ax.set_title(strategy.title())
        ax.set_ylabel('Exact peptide recovery (%)');ax.set_ylim(0,100)
    axes[0].legend(fontsize=8)
    fig.suptitle('Answer-information ablation: fixed test templates, seed 42')
    fig.tight_layout();save_figure(fig,args.out/'recovery_comparison.png');plt.close(fig)
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    main()
