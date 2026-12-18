"""三种遮盖策略的冻结测试评价。"""

import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np

from runtime import DATA_DIR, load_models, predict, read_table, sha256, torch
from amp_generation.data import PROTECTED
from amp_generation.descriptors import AMINO_ACIDS, describe_base as describe, distance
from descriptor_features import extra_features
from evaluate_descriptor_ablation import constrained_beam
from evaluate_masked_swaps import swap_scores, score_shortlist
from train_sequence_scorer import SequenceScorer


def summarize(rows):
    if not rows:
        return {"cases":0}
    total=sum(r["masked"] for r in rows)
    return dict(cases=len(rows),masked_tokens=total,
                direct_token_accuracy=sum(r["direct_correct"] for r in rows)/total,
                decoded_token_accuracy=sum(r["correct"] for r in rows)/total,
                peptide_mean_token_accuracy=float(np.mean([r["correct"]/r["masked"] for r in rows])),
                exact_recovered=sum(r["top1"] for r in rows),
                exact_recovery_rate=sum(r["top1"] for r in rows)/len(rows),
                final32_hits=sum(r["hit32"] for r in rows),
                final32_hit_rate=sum(r["hit32"] for r in rows)/len(rows),
                mean_seconds=float(np.mean([r["seconds"] for r in rows])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path, default=DATA_DIR)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--scorer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    scaler_path=args.data_dir/"scaler.json"
    test_path=args.data_dir/"test_scaled.csv"
    manifest_path=args.data_dir/"split_manifest.csv"
    protocol=dict(split="test",mask_seed=42,ratio=.30,strategies=["random","contiguous","protected"],
                  protected_residues="".join(sorted(PROTECTED)),beam_width=1024,output_budget=32,
                  swaps="none for 2-4; breadth 8 rounds 3 for 5-8; breadth 32 rounds 5 for 9+",
                  primary="descriptor-ranked static joint beam plus swaps for every strategy",
                  secondary="scorer-guided swaps for 9+ under the same per-template candidate ceiling",
                  exact_target_descriptors=True,inputs={str(path):sha256(path) for path in
                    (args.checkpoint,args.scorer,scaler_path,test_path,manifest_path)},
                  script_sha256=sha256(Path(__file__)))

    (args.out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    scaler=json.loads(scaler_path.read_text(encoding="utf-8"))
    test=read_table(test_path,"test",scaler)
    with manifest_path.open(encoding="utf-8-sig") as f:
        manifest=list(csv.DictReader(f))
    expected={r["peptide_id"]:r["sequence"] for r in manifest if r["split"]=="test"}
    assert {r["peptide_id"]:r["sequence"] for r in test}==expected
    train={r["sequence"] for r in manifest if r["split"]=="train"}
    assert train.isdisjoint(expected.values())
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    config=ckpt["run_config"]
    assert config["source_sha256"]["scaler.json"]==sha256(scaler_path)
    assert config["source_sha256"]["split_manifest.csv"]==sha256(manifest_path)
    assert config["extra_descriptors"]=="global"
    models=load_models([f"model={args.checkpoint}"],device)
    state=torch.load(args.scorer,map_location="cpu",weights_only=True)
    assert state["config"]["source_sha256"]["scaler.json"]==sha256(scaler_path)
    scorer=SequenceScorer().to(device);scorer.load_state_dict(state["model_state"]);scorer.eval()
    fit=config["extra_scaler"]
    records=[];unavailable=[]
    for number,row in enumerate(test,1):
        original,pid=row["sequence"],row["peptide_id"]
        n=len(original);count=max(1,min(n-1,round(n*.30)))
        editable=[i for i,a in enumerate(original) if a not in PROTECTED]
        matched=len(editable)>=count
        masks={"random":random.Random(f"42:{pid}").sample(range(n),count)}
        start=random.Random(f"42:contiguous:{pid}").randrange(n-count+1)
        masks["contiguous"]=list(range(start,start+count))
        if matched:
            masks["protected"]=random.Random(f"42:protected:{pid}").sample(editable,count)
        else:
            unavailable.append(pid)
        target=row["raw_descriptors"];global_target=extra_features(original,"global")
        extra=[(v-m)/s for v,m,s in zip(global_target,fit["mean"],fit["scale"],strict=True)]
        for strategy,positions in masks.items():
            positions=sorted(positions);hidden=set(positions)
            template="".join("X" if i in hidden else a for i,a in enumerate(original))
            begin=perf_counter()
            probs=predict(models,template,target,scaler,device,extra)
            direct=sum(AMINO_ACIDS[max(range(20),key=weights.__getitem__)]==original[i]
                       for i,weights in zip(positions,probs,strict=True))
            pool=constrained_beam(template,probs,target,1024,global_target=global_target,joint=True)
            initial={s:distance(describe(s),target,scaler) for s in pool}
            breadth,rounds=(32,5) if count>=9 else (8,3)
            errors=swap_scores(initial,template,target,scaler,breadth,rounds) if count>=5 else initial
            elapsed=perf_counter()-begin
            runs=[("baseline",errors,elapsed)]
            if count>=9:
                def select(candidates,breadth):
                    shortlist=sorted(candidates,key=candidates.__getitem__)[:2*breadth]
                    if len(shortlist)<=breadth:
                        return shortlist
                    keep=(breadth+1)//2
                    other=shortlist[keep:]
                    scores=score_shortlist(scorer,other,template,device)
                    return shortlist[:keep]+sorted(other,key=lambda s:-scores[s])[:breadth-keep]
                start_guided=perf_counter()
                guided=swap_scores(initial,template,target,scaler,breadth,rounds,select=select,
                                   max_extra=len(errors)-len(initial))
                assert len(guided)<=len(errors)
                runs.append(("guided_long",guided,elapsed+perf_counter()-start_guided))
            for mode,scores,seconds in runs:
                ranked=sorted(scores,key=scores.__getitem__)[:32]
                prediction=ranked[0]
                assert len(prediction)==n and all(i in hidden or a==b for i,(a,b) in enumerate(zip(original,prediction)))
                records.append(dict(peptide_id=pid,cluster_id=row["cluster_id"],strategy=strategy,mode=mode,
                                    matched=int(matched),original=original,template=template,masked=count,
                                    direct_correct=direct,correct=sum(prediction[i]==original[i] for i in positions),
                                    top1=int(prediction==original),hit32=int(original in ranked),prediction=prediction,
                                    candidates=len(scores),seconds=seconds))
        if number%50==0:
            print(f"Evaluated {number}/{len(test)} held-out peptides",flush=True)
    with (args.out/"per_template.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    summary=dict(protocol=protocol,device=str(device),test_peptides=len(test),
                 protected_unavailable=len(unavailable),protected_unavailable_ids=unavailable,runs={})
    for strategy in masks.keys()|{"protected"}:
        for cohort in ("all","matched"):
            rows=[r for r in records if r["strategy"]==strategy and r["mode"]=="baseline"
                  and (cohort=="all" or r["matched"])]
            groups={"all":rows,"2-4":[r for r in rows if r["masked"]<=4],
                    "5-8":[r for r in rows if 5<=r["masked"]<=8],
                    "9+":[r for r in rows if r["masked"]>=9]}
            summary["runs"][f"{strategy}_{cohort}"]={k:summarize(v) for k,v in groups.items()}
        long=[r for r in records if r["strategy"]==strategy and r["mode"]=="guided_long"]
        summary["runs"][f"{strategy}_guided_long"]=summarize(long)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["runs"],indent=2))


if __name__=="__main__":
    main()
