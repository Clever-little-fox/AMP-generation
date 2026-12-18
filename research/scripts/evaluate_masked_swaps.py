"""遮盖位点交换与候选重排实验。"""

import argparse
import csv
import json
import math
import random
from itertools import combinations
from pathlib import Path
from time import perf_counter

from runtime import DATA_DIR, describe, distance, load_models, predict, read_table, sha256, torch
from descriptor_features import extra_features
from amp_generation.descriptors import AMINO_ACIDS
from amp_generation.data import MASK_ID, TOKEN_TO_ID
from amp_generation.descriptors import standardize_base as standardize
from evaluate_descriptor_ablation import cluster_interval, constrained_beam
from template_io import read_templates
from train_sequence_scorer import SequenceScorer


def swap_scores(initial, template, target, scaler, breadth, rounds, *, select=None, max_extra=None):
    """保留全部已评分候选以统计候选池覆盖。"""
    errors = initial.copy()
    def frontier_of(candidates):
        if select is not None:
            return select(candidates, breadth)
        return sorted(candidates, key=candidates.__getitem__)[:breadth]

    pairs = list(combinations((i for i, aa in enumerate(template) if aa == "X"), 2))
    frontier = frontier_of(errors)
    for _ in range(rounds):
        neighbors = {}
        for sequence in frontier:
            for i, j in pairs:
                if sequence[i] == sequence[j]:
                    continue
                candidate = sequence[:i] + sequence[j] + sequence[i+1:j] + sequence[i] + sequence[j+1:]
                if candidate not in errors:
                    if max_extra is not None and len(errors) - len(initial) >= max_extra:
                        return errors
                    neighbors[candidate] = distance(describe(candidate), target, scaler)
                    errors[candidate] = neighbors[candidate]
        frontier = frontier_of(neighbors)
        if not frontier:
            break
    return errors


def rank_likelihood_ties(errors, template, probabilities):
    """按模型对数概率对近似同分候选排序。"""
    positions = [i for i, residue in enumerate(template) if residue == "X"]
    weights = [dict(zip(AMINO_ACIDS, (math.log(max(p, 1e-30)) for p in row), strict=True))
               for row in probabilities]

    def score(sequence):
        likelihood = math.fsum(w[sequence[i]] for i, w in zip(positions, weights, strict=True))
        return round(errors[sequence], 10), -likelihood

    return sorted(errors, key=score)[:32]


@torch.inference_mode()
def score_shortlist(scorer, candidates, template, device):
    ids = torch.tensor([[TOKEN_TO_ID[aa] for aa in seq] for seq in candidates], device=device)
    mask = torch.tensor([aa == "X" for aa in template], device=device)
    scores = scorer(ids, mask.expand(len(candidates), -1)).tolist()
    return dict(zip(candidates, scores, strict=True))


@torch.inference_mode()
def context_scores(model, candidates, template, condition, device):
    """固定候选其余位点，逐位计算条件得分。"""
    positions = torch.tensor([i for i, aa in enumerate(template) if aa == "X"], device=device)
    ids = torch.tensor([[TOKEN_TO_ID[aa] for aa in seq] for seq in candidates], device=device)
    values = torch.tensor(condition, dtype=torch.float32, device=device).unsqueeze(0)
    count = len(positions)
    batch = ids.repeat_interleave(count, dim=0)
    columns = positions.repeat(len(ids))
    row_index = torch.arange(len(batch), device=device)
    target_ids = batch[row_index, columns]
    batch[row_index, columns] = MASK_ID
    log_probs = []
    for offset in range(0, len(batch), 256):
        block = batch[offset:offset + 256]
        index = torch.arange(len(block), device=device)
        where = slice(offset, offset + len(block))
        logits = model(block, condition=values.expand(len(block), -1))
        log_probs.append(logits[index, columns[where]].log_softmax(-1)[index, target_ids[where]])
    totals = torch.cat(log_probs).reshape(len(ids), count).sum(-1).tolist()
    return dict(zip(candidates, totals, strict=True))


def record_rerank(record, scores, candidates, errors, original, prefix):
    ranked = sorted(candidates, key=lambda seq: -scores[seq])
    tied = sorted(candidates, key=lambda seq: (round(errors[seq], 10), -scores[seq]))
    record.update({
        f"{prefix}_top1": int(ranked[0] == original),
        f"{prefix}_tie_top1": int(tied[0] == original),
        f"{prefix}_rank": ranked.index(original) + 1 if original in ranked else 0,
        f"{prefix}_tie_rank": tied.index(original) + 1 if original in tied else 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--min-masked", type=int, default=9)
    parser.add_argument("--breadth", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--mask-seed", type=int, help="resample positions at the reference mask count")
    parser.add_argument("--strategy-templates", type=Path,
                        help="reuse templates from evaluate_mask_strategies.py")
    parser.add_argument("--mask-strategy", choices=("random", "contiguous", "protected"))
    parser.add_argument("--likelihood-ties", action="store_true",
                        help="also test model likelihood for descriptor errors tied at 1e-10 precision")
    parser.add_argument("--sequence-scorer", type=Path,
                        help="rerank the fixed final 32 candidates using a whole-sequence scorer")
    parser.add_argument("--candidate-context", action="store_true",
                        help="rerank fixed candidates by one-residue-at-a-time conditional likelihood")
    parser.add_argument("--guide-swaps", action="store_true",
                        help="reserve half the swap frontier for highly scored descriptor-close candidates")
    parser.add_argument("--random-frontier-control", action="store_true",
                        help="compare with randomly selected descriptor-close starting points")
    args = parser.parse_args()
    if args.width < 32 or min(args.min_masked, args.breadth, args.rounds) < 1:
        parser.error("width must be at least 32 and other integer arguments must be positive")
    if args.guide_swaps and not args.sequence_scorer:
        parser.error("--guide-swaps requires --sequence-scorer")
    if args.random_frontier_control and not args.guide_swaps:
        parser.error("--random-frontier-control requires --guide-swaps")
    if bool(args.strategy_templates) != bool(args.mask_strategy):
        parser.error("--strategy-templates and --mask-strategy must be supplied together")
    if args.strategy_templates and args.mask_seed is not None:
        parser.error("recorded strategy templates cannot be resampled with --mask-seed")
    val_path, scaler_path = (args.data_dir / name for name in ("val_scaled.csv", "scaler.json"))
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    rows = read_table(val_path, "val", scaler)
    refs = read_templates(args.reference)
    strategy_templates = {}
    if args.strategy_templates:
        with args.strategy_templates.open(encoding="utf-8-sig", newline="") as file:
            strategy_templates = {row["peptide_id"]: row["template"] for row in csv.DictReader(file)
                                  if row["strategy"] == args.mask_strategy}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["run_config"]
    if (config.get("extra_descriptors") != "global"
            or any(config["source_sha256"][p.name] != sha256(p) for p in (val_path, scaler_path))):
        raise ValueError("Use the matching 13-dimensional mass/Boman checkpoint")
    models = load_models([f"model={args.checkpoint}"], device)
    fit = config["extra_scaler"]
    scorer = None
    if args.sequence_scorer:
        state = torch.load(args.sequence_scorer, map_location="cpu", weights_only=True)
        if state["config"]["source_sha256"] != {
            path.name: sha256(path) for path in (scaler_path, args.data_dir / "train_scaled.csv")
        }:
            raise ValueError("Sequence scorer and evaluation data differ")
        scorer = SequenceScorer().to(device)
        scorer.load_state_dict(state["model_state"])
        scorer.eval()
    base, swapped = [], []
    records = []
    ineligible = 0
    for row in rows:
        pid, original = row["peptide_id"], row["sequence"]
        saved = refs[pid]
        if saved["sequence"] != original:
            raise ValueError(f"Wrong reference template for {pid}")
        template = saved["template"]
        count = template.count("X")
        if count < args.min_masked:
            continue
        if args.strategy_templates:
            if pid not in strategy_templates:
                ineligible += 1
                continue
            template = strategy_templates[pid]
            if (len(template) != len(original) or template.count("X") != count
                    or any(x != "X" and x != a for x, a in zip(template, original))):
                raise ValueError(f"Recorded strategy template mismatch for {pid}")
        elif args.mask_seed is not None:
            positions = set(random.Random(f"{args.mask_seed}:{pid}").sample(range(len(original)), count))
            template = "".join("X" if i in positions else aa for i, aa in enumerate(original))
        target = row["raw_descriptors"]
        global_target = extra_features(original, "global")
        extras = [(v-m)/s for v,m,s in zip(global_target,fit["mean"],fit["scale"],strict=True)]
        probs = predict(models, template, target, scaler, device, extras)
        pool = constrained_beam(template, probs, target, args.width, global_target=global_target,
                                joint=True)
        begin = perf_counter()
        initial = {seq: distance(describe(seq), target, scaler) for seq in pool}
        first = sorted(initial, key=initial.__getitem__)[:32]
        errors = swap_scores(initial, template, target, scaler, args.breadth, args.rounds)
        expanded = sorted(errors, key=errors.__getitem__)[:32]
        new = len(errors) - len(initial)
        first1, first32 = int(first[0] == original), int(original in first)
        last1, last32 = int(expanded[0] == original), int(original in expanded)
        base.append(dict(peptide_id=pid, cluster_id=row["cluster_id"], top1=first1, hit32=first32))
        swapped.append(dict(peptide_id=pid, cluster_id=row["cluster_id"], top1=last1, hit32=last32))
        records.append(dict(peptide_id=pid, original=original, template=template, masked=count,
                            base_top1=first1, base_hit32=first32, swapped_top1=last1,
                            swapped_hit32=last32, extra_candidates=new, prediction=expanded[0],
                            rank_and_swap_seconds=perf_counter()-begin))
        if args.likelihood_ties:
            ranked = rank_likelihood_ties(errors, template, probs)
            records[-1].update(tie_top1=int(ranked[0] == original), tie_hit32=int(original in ranked),
                               tie_prediction=ranked[0], original_in_pool=int(original in errors))
        if scorer is not None:
            scores = score_shortlist(scorer, expanded, template, device)
            record_rerank(records[-1], scores, expanded, errors, original, "scorer")
        if args.candidate_context:
            scores = context_scores(models[0][1], expanded, template,
                                    [*standardize(target, scaler), *extras], device)
            record_rerank(records[-1], scores, expanded, errors, original, "context")
        if scorer is not None or args.candidate_context:
            records[-1]["descriptor_rank"] = expanded.index(original) + 1 if last32 else 0
        if args.guide_swaps:
            def preference(remainder, slots):
                scores = score_shortlist(scorer, remainder, template, device)
                return sorted(remainder, key=lambda seq: -scores[seq])[:slots]

            methods = [("guided", preference)]
            if args.random_frontier_control:
                rng = random.Random(f"frontier:{args.mask_seed}:{pid}")
                methods.append(("random_frontier", rng.sample))
            for name, choose in methods:
                def select(candidates, breadth):
                    shortlist = sorted(candidates, key=candidates.__getitem__)[:2 * breadth]
                    if len(shortlist) <= breadth:
                        return shortlist
                    kept = (breadth + 1) // 2
                    return shortlist[:kept] + choose(shortlist[kept:], breadth - kept)

                start = perf_counter()
                searched = swap_scores(initial, template, target, scaler, args.breadth, args.rounds,
                                       select=select, max_extra=new)
                ranked = sorted(searched, key=searched.__getitem__)[:32]
                records[-1].update({f"{name}_top1": int(ranked[0] == original),
                                    f"{name}_hit32": int(original in ranked),
                                    f"{name}_extra": len(searched) - len(initial),
                                    f"{name}_seconds": perf_counter() - start})
    if not records:
        raise ValueError("No eligible validation templates")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "per_template.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = dict(split="val", cases=len(records), width=args.width, output_budget=32,
                   breadth=args.breadth, rounds=args.rounds, min_masked=args.min_masked,
                   mask_seed=args.mask_seed,
                   inputs={str(path): sha256(path) for path in
                           (val_path, scaler_path, args.reference, args.checkpoint)},
                   base={k:sum(r[k] for r in base) for k in ("top1","hit32")},
                   swapped={k:sum(r[k] for r in swapped) for k in ("top1","hit32")},
                   top1_diff_ci95=cluster_interval(base,swapped),
                   extra_candidates_mean=sum(r["extra_candidates"] for r in records)/len(records),
                   rank_and_swap_seconds_mean=sum(r["rank_and_swap_seconds"] for r in records)/len(records))
    if args.likelihood_ties:
        summary["likelihood_ties"] = {
            key: sum(r[key] for r in records) for key in ("tie_top1", "tie_hit32", "original_in_pool")
        }
    if scorer is not None:
        summary["inputs"][str(args.sequence_scorer)] = sha256(args.sequence_scorer)
    if args.strategy_templates:
        summary["inputs"][str(args.strategy_templates)] = sha256(args.strategy_templates)
        summary["mask_strategy"] = args.mask_strategy
        summary["ineligible_strategy_templates"] = ineligible
    for prefix, enabled in (("scorer", scorer is not None), ("context", args.candidate_context)):
        if enabled:
            summary[f"{prefix}_rerank"] = {
                key: sum(r[key] for r in records) for key in (f"{prefix}_top1", f"{prefix}_tie_top1")
            }
            summary[f"{prefix}_rerank"]["top1_ties_vs_descriptor_ci95"] = cluster_interval(
                swapped, [dict(r, top1=r[f"{prefix}_tie_top1"]) for r in records])
    for name, enabled in (("guided", args.guide_swaps),
                          ("random_frontier", args.random_frontier_control)):
        if enabled:
            summary[f"{name}_swaps"] = {
                f"{name}_{key}": sum(r[f"{name}_{key}"] for r in records)
                for key in ("top1", "hit32")
            }
            summary[f"{name}_swaps"]["extra_mean"] = sum(r[f"{name}_extra"] for r in records) / len(records)
            summary[f"{name}_swaps"]["seconds_mean"] = sum(r[f"{name}_seconds"] for r in records) / len(records)
    report = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(report+"\n",encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
