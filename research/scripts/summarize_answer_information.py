"""汇总答案信息消融，计算按肽簇重采样的配对差异区间。"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from answer_information_ablation import MODES, LABELS, np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=json.loads((args.out/'results.json').read_text())
    summaries=result['summary']
    tables={mode:{} for mode in MODES}
    with (args.out/'predictions.csv').open(encoding='utf-8') as file:
        for row in csv.DictReader(file):
            tables[row['mode']][(row['peptide_id'],row['strategy'])]=row
    assert all(table.keys()==tables['full'].keys() for table in tables.values())
    comparisons=[]
    # 正差值表示前一组恢复率较高；区间只刻画测试簇抽样不确定性。
    pairs=[('full','no_mass'),('full','no_composition'),('full','no_both'),
           ('no_composition','no_both'),('no_mass','no_both'),('visible','context')]
    for first,second in pairs:
        for strategy in ('random','contiguous','protected'):
            for metric in ('direct_top1','top1'):
                groups=defaultdict(lambda:[0,0])
                for key,a in tables[first].items():
                    if key[1]!=strategy:
                        continue
                    b=tables[second][key]
                    assert a['template']==b['template'] and a['original']==b['original']
                    groups[a['cluster_id']][0]+=int(a[metric])-int(b[metric])
                    groups[a['cluster_id']][1]+=1
                values=np.asarray(list(groups.values()))
                rng=np.random.default_rng(42)
                samples=values[rng.integers(len(values),size=(10000,len(values)))].sum(axis=1)
                ci=np.quantile(samples[:,0]/samples[:,1],[.025,.975])
                comparisons.append(dict(first=first,second=second,strategy=strategy,metric=metric,
                    difference=float(values[:,0].sum()/values[:,1].sum()),ci95=ci.tolist(),clusters=len(values)))
    result['paired_comparisons']=comparisons
    (args.out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=args.out/'summary.md'
    text='# 答案信息消融结果\n\n表内为逐肽整条恢复率。\n'
    for strategy,title in [('random','随机遮盖'),('contiguous','连续遮盖'),('protected','保护残基遮盖')]:
        text+=f'\n### {title}\n\n| 组别 | 直接预测 | 候选排序 | 遮盖至少 9 位：候选排序 |\n|---|---|---|---|\n'
        for mode,label in zip(MODES,LABELS):
            row=next(r for r in summaries if r['mode']==mode and r['strategy']==strategy and r['cohort']=='all')
            long=next(r for r in summaries if r['mode']==mode and r['strategy']==strategy and r['cohort']=='long')
            text+=f"| {label} | {row['direct_recovered']}/{row['cases']}（{row['direct_rate']:.2%}） | {row['recovered']}/{row['cases']}（{row['rate']:.2%}） | {long['recovered']}/{long['cases']}（{long['rate']:.2%}） |\n"
    text+='\n### 随机遮盖的配对差异\n\n正值表示前一组高于后一组，单位为百分点。95% 区间由测试肽簇重采样 10,000 次计算，不包含训练随机种子的变异。\n\n| 比较 | 直接预测差异及区间 | 候选排序差异及区间 |\n|---|---|---|\n'
    for first,second in pairs:
        cells=[]
        for metric in ('direct_top1','top1'):
            r=next(r for r in comparisons if r['first']==first and r['second']==second and r['strategy']=='random' and r['metric']==metric)
            cells.append(f"{100*r['difference']:+.2f} [{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}]")
        text+=f'| {first} − {second} | {cells[0]} | {cells[1]} |\n'
    text+='\n![逐肽恢复率对照](recovery_comparison.png)\n'
    report.write_text(text,encoding='utf-8')
    print(report)


if __name__=='__main__':
    main()
