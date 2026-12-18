"""固定主干改造的性质区间评价。"""

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from runtime import DATA_DIR, load_models, predict, read_table, sha256, torch
from amp_generation.data import PROTECTED
from amp_generation.descriptors import describe as describe_condition, condition_scaler
from amp_generation.descriptors import AMINO_ACIDS, describe_base as describe
from amp_generation.generate import draw_sequences


def levenshtein_bits(left, right):
    """通过位向量递推计算单位代价编辑距离。"""
    if not left:
        return len(right)
    patterns = {aa: 0 for aa in set(left)}
    for i, aa in enumerate(left):
        patterns[aa] |= 1 << i
    positive, negative = ~0, 0
    score = len(left)
    high = 1 << (len(left) - 1)
    for aa in right:
        equal = patterns.get(aa, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & high) - bool(minus & high)
        plus = (plus << 1) | 1
        minus <<= 1
        positive = minus | ~(vertical | plus)
        negative = plus & vertical
    return score


class NearestTraining:
    def __init__(self, rows):
        self.rows = rows
        self.sequences = [r["sequence"] for r in rows]
        self.lengths = np.array(list(map(len, self.sequences)))
        self.counts = np.array([[s.count(a) for a in AMINO_ACIDS] for s in self.sequences])
        self.cache = {}

    def nearest(self, sequence):
        if sequence in self.cache:
            return self.cache[sequence]
        lengths = np.maximum(len(sequence), self.lengths)
        composition = np.array([sequence.count(a) for a in AMINO_ACIDS])
        difference = np.abs(self.counts - composition).sum(axis=1)
        lower = np.maximum(abs(self.lengths - len(sequence)), (difference + 1) // 2)
        upper = 1 - lower / lengths
        best, index = -1.0, 0
        for i in np.argsort(-upper, kind="stable"):
            if upper[i] <= best:
                break
            value = 1 - levenshtein_bits(sequence, self.sequences[i]) / lengths[i]
            if value > best:
                best, index = float(value), int(i)
        result = self.rows[index]["peptide_id"], best
        self.cache[sequence] = result
        return result


def in_goal(raw, lead):
    return (lead["net_charge"] + 1 <= raw["net_charge"] <= lead["net_charge"] + 3
            and abs(raw["gravy_kd"] - lead["gravy_kd"]) <= 0.5)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    if args.limit < 1 or args.out.exists():
        raise ValueError("Positive limit and a fresh output directory are required")
    paths = {name: args.data_dir / name for name in ("train_scaled.csv", "val_scaled.csv", "scaler.json")}
    evaluation_path = args.data_dir / f"{args.split}_scaled.csv"
    manifest_path = args.data_dir / "split_manifest.csv"
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = dict(split=args.split, limit=args.limit, seed=20261121, mask_seed="mask:{peptide_id}",
                    mask_ratio=0.3, budget=32, protected_residues="".join(sorted(PROTECTED)),
                    goal="charge increase between 1 and 3; absolute GRAVY change <=0.5; sequence changed",
                    conditioning="charge +1.5 and K fraction +1.5/length; remaining descriptors from lead",
                    methods=["random_uniform", "random_train_frequency", "original_condition", "target_center"],
                    primary="paired lead success difference: target_center minus random_train_frequency",
                    secondary="unique goal hits per lead; nearest training sequence for one selected hit",
                    tuning="Frozen validation protocol; no test-based parameter selection",
                    inputs={str(path): sha256(path) for path in
                            (*paths.values(), evaluation_path, manifest_path, args.checkpoint)},
                    script_sha256=sha256(Path(__file__)))
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    scaler = json.loads(paths["scaler.json"].read_text(encoding="utf-8"))
    validation = read_table(evaluation_path, args.split, scaler)
    training = read_table(paths["train_scaled.csv"], "train", scaler)
    with manifest_path.open(encoding="utf-8-sig") as file:
        manifest = list(csv.DictReader(file))
    expected = {r["peptide_id"]: r["sequence"] for r in manifest if r["split"] == args.split}
    assert {r["peptide_id"]: r["sequence"] for r in validation} == expected
    assert set(expected.values()).isdisjoint(r["sequence"] for r in training) if args.split == "test" else True
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["run_config"]
    for name, path in paths.items():
        if sha256(path) != config["source_sha256"][name]:
            raise ValueError(f"Checkpoint data mismatch: {name}")
    assert sha256(manifest_path) == config["source_sha256"]["split_manifest.csv"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models([f"model={args.checkpoint}"], device)
    frequencies = Counter("".join(row["sequence"] for row in training))
    original_sequences = {row["sequence"] for row in training}
    selected = random.Random(20261121).sample(validation, min(args.limit, len(validation)))
    candidates, cases, shortlist = [], [], []
    model_scaler = condition_scaler(scaler, config)
    nearest = NearestTraining(training)

    for number, row in enumerate(selected, 1):
        sequence, pid = row["sequence"], row["peptide_id"]
        editable = [i for i,a in enumerate(sequence) if a not in PROTECTED]
        count = max(1, round(0.3 * len(sequence)))
        if len(editable) < count:
            cases.append(dict(peptide_id=pid, method="unavailable", eligible=0,
                              reason="insufficient editable positions", unique=0, unique_hits=0,
                              has_hit=0, witness="", template="", backbone_rate=1.0))
            continue
        positions = sorted(random.Random(f"mask:{pid}").sample(editable, count))
        mask = set(positions)
        template = "".join("X" if i in mask else aa for i,aa in enumerate(sequence))
        lead = describe_condition(sequence)

        target = dict(lead, net_charge=lead["net_charge"] + 1.5,
                      lysine_fraction=lead["lysine_fraction"] + 1.5 / len(sequence))
        conditions = {}
        for name, condition in (("original_condition", lead), ("target_center", target)):
            probs = predict(models, template, condition, model_scaler, device)
            conditions[name] = [seq for _,_,seq in draw_sequences(template, probs, 31, f"draw:{pid}")]
        for name, weights in (("random_uniform", [1] * 20),
                              ("random_train_frequency", [frequencies[a] for a in AMINO_ACIDS])):
            rng = random.Random(f"draw:{pid}")
            pool = []
            for _ in range(32):
                edited = list(sequence)
                for i in positions:
                    edited[i] = rng.choices(AMINO_ACIDS, weights=weights)[0]
                pool.append("".join(edited))
            conditions[name] = pool


        witness = ""
        for i in positions:
            for aa in AMINO_ACIDS:
                reference = sequence[:i] + aa + sequence[i+1:]
                if in_goal(describe(reference), lead):
                    witness = reference
                    break
            if witness:
                break

        for name, pool in conditions.items():
            records = []
            for draw, seq in enumerate(pool):
                raw = describe(seq)
                preserved = all(i in mask or a == b for i,(a,b) in enumerate(zip(sequence,seq)))
                if len(seq) != len(sequence) or not preserved:
                    raise RuntimeError("A candidate altered the backbone")
                changed = sum(a != b for a,b in zip(seq,sequence))
                passed = changed > 0 and in_goal(raw, lead)
                rec = dict(peptide_id=pid, method=name, draw=draw, sequence=seq, lead=sequence,
                           template=template, edited_positions=";".join(str(i+1) for i in positions),
                           changes=changed, backbone_preserved=preserved, goal_hit=passed,
                           training_exact_match=seq in original_sequences,
                           charge_min=lead["net_charge"]+1, charge_max=lead["net_charge"]+3,
                           gravy_min=lead["gravy_kd"]-0.5, gravy_max=lead["gravy_kd"]+0.5,
                           nearest_training_id="", nearest_training_similarity="",
                           nearest_evaluated=False, predicted_activity="", predicted_hemolysis="",
                           predicted_toxicity="", predictor_status="not_available", **raw)
                records.append(rec)
            hits = {r["sequence"] for r in records if r["goal_hit"]}
            cases.append(dict(peptide_id=pid, method=name, eligible=1, reason="",
                              unique=len(set(pool)), unique_hits=len(hits), has_hit=int(bool(hits)),
                              witness=witness, template=template, backbone_rate=1.0))
            ranked = sorted((r for r in records if r["goal_hit"]),
                            key=lambda r:(abs(r["net_charge"]-(lead["net_charge"]+1.5)),
                                          abs(r["gravy_kd"]-lead["gravy_kd"]), r["changes"]))
            if ranked:
                chosen = ranked[0]
                neighbor_id, similarity = nearest.nearest(chosen["sequence"])
                for rec in records:
                    if rec["sequence"] == chosen["sequence"]:
                        rec.update(nearest_training_id=neighbor_id,
                                   nearest_training_similarity=similarity, nearest_evaluated=True)
                shortlist.append(dict(chosen))
            candidates.extend(records)
        if number % 25 == 0:
            print(f"Completed {number}/{len(selected)} leads", flush=True)

    write_csv(args.out / "candidates.csv", candidates)
    write_csv(args.out / "per_lead.csv", cases)
    if shortlist:
        write_csv(args.out / "shortlist.csv", shortlist)
    summary = dict(split=args.split, selected=len(selected), budget=32, seed=20261121,
                   protected_residues="".join(sorted(PROTECTED)), device=str(device),
                   goal="charge increase between 1 and 3; absolute GRAVY change <=0.5",
                   conditioning="target center changes net charge +1.5 and K fraction +1.5/length; other fields use lead",
                   limitations=["The target center may be internally inconsistent or outside training support.",
                                "One-site witness is sufficient, not a complete feasibility test.",
                                "Nearest neighbor evaluated only for the first selected hit per successful lead and method.",
                                "No activity, hemolysis or toxicity predictor was used."],
                   inputs=protocol["inputs"],
                   methods={})
    for name in ("random_uniform","random_train_frequency","original_condition","target_center"):
        group = [r for r in cases if r["method"] == name]
        hits = [r for r in candidates if r["method"]==name and r["goal_hit"]]
        summary["methods"][name] = dict(
            leads=len(group), successful=sum(r["has_hit"] for r in group),
            mean_unique_hits=sum(r["unique_hits"] for r in group)/len(group),
            mean_unique=sum(r["unique"] for r in group)/len(group),
            witness_leads=sum(bool(r["witness"]) for r in group),
            candidate_goal_fraction=len(hits)/(32*len(group)),
            shortlisted=len([r for r in shortlist if r["method"]==name]))
    summary["unavailable"] = sum(not r["eligible"] for r in cases)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
