"""保持冻结留出成员并扩充训练集。"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from common import read_csv

import numpy as np

from common import ROOT, edit_distance, write_csv as save_csv

sys.path.insert(0, str(ROOT / "src"))
from amp_generation.descriptors import AMINO_ACIDS, CONFIG_SHA256, BASE_FEATURES as FEATURES, describe_base as describe, standardize_base as standardize
from amp_generation.paths import DATA_DIR, LEGACY_SPLIT_DIR

RAW = ROOT / "data/raw/dbaasp/details"
BASE = LEGACY_SPLIT_DIR  # 保留 v1 留出成员作为扩充来源。
AUDIT = ROOT / "data/processed/dbaasp_audit/sequence_candidates.csv"
NAMES = ("train", "val", "test")
EXCLUDED_STRUCTURE = ("monomers", "nTerminus", "NTerminus", "cTerminus", "CTerminus",
                      "interchainBonds", "coordinationBonds", "unusualAminoAcids")


def structure_tier(detail):
    sequence = detail["sequence"]
    if ((detail.get("complexity") or {}).get("name") != "Monomer"
            or not 8 <= len(sequence) <= 50 or set(sequence) - set(AMINO_ACIDS)
            or detail.get("sequenceLength") != len(sequence)
            or any(detail.get(field) for field in EXCLUDED_STRUCTURE)):
        return "other_exclusion"
    bonds = detail.get("intrachainBonds") or []
    if not bonds:
        return "linear"
    used = set()
    for bond in bonds:
        positions = (bond.get("position1"), bond.get("position2"))
        if ((bond.get("type") or {}).get("name") != "DSB"
                or len(set(positions)) != 2
                or any(not isinstance(i, int) or not 1 <= i <= len(sequence)
                       or sequence[i - 1] != "C" or i in used for i in positions)):
            return "other_intrachain"
        used.update(positions)
    return "disulfide_only"


def assay_fields(detail):
    groups = {group["name"] for group in detail.get("targetGroups") or []}
    return dict(database_gram_negative_tag="Gram-" in groups,
                target_groups=";".join(sorted(groups)),
                target_assays=len(detail.get("targetActivities") or []),
                hemolytic_cytotoxic_assays=len(detail.get("hemoliticCytotoxicActivities") or []),
                synthesis_type=(detail.get("synthesisType") or {}).get("name", ""))


def scan_details(raw_dir=RAW):
    inventory = []
    digest = hashlib.sha256()
    for path in sorted(Path(raw_dir).glob("peptide_*.json")):
        payload = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(payload).digest())
        detail = json.loads(payload)
        if path.stem != f"peptide_{detail['id']}":
            raise ValueError(f"Detail filename and ID disagree: {path}")
        inventory.append(dict(peptide_id=str(detail["id"]), sequence=detail["sequence"],
                              length=len(detail["sequence"]), structure_tier=structure_tier(detail),
                              source_file=path.name, **assay_fields(detail)))
    return inventory, digest.hexdigest()


class SimilarityIndex:
    def __init__(self, sequences, threshold):
        self.sequences = sequences
        self.threshold = threshold
        self.lengths = np.array(list(map(len, sequences)))
        self.counts = np.array([self.composition(seq) for seq in sequences], dtype=np.int16)

    @staticmethod
    def composition(sequence):
        return [sequence.count(aa) for aa in AMINO_ACIDS]

    def neighbors(self, sequence, start=0):
        longest = np.maximum(self.lengths[start:], len(sequence))
        allowed = longest * (self.threshold.denominator - self.threshold.numerator) // self.threshold.denominator
        diff = np.abs(self.counts[start:] - self.composition(sequence)).sum(axis=1)
        possible = (np.abs(self.lengths[start:] - len(sequence)) <= allowed) & (diff <= 2 * allowed)
        for offset in np.flatnonzero(possible):
            index = start + int(offset)
            if edit_distance(sequence, self.sequences[index]) <= allowed[offset]:
                yield index


def cluster_training(rows, threshold, prefix="v2_train_cluster"):
    sequences = [row["sequence"] for row in rows]
    index = SimilarityIndex(sequences, threshold)
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, seq in enumerate(sequences):
        for j in index.neighbors(seq, start=i + 1):
            parents[find(j)] = find(i)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    for group in groups.values():
        cluster = min(int(row["peptide_id"]) for row in group)
        for row in group:
            row["cluster_id"] = f"{prefix}_{cluster}"


def build(out):
    tables = {name: read_csv(BASE / f"{name}.csv") for name in NAMES}
    old_rows = [row for name in NAMES for row in tables[name]]
    existing = {row["sequence"]: row for row in old_rows}
    threshold = Fraction("4/5")  # 固定重构相似度阈值。
    holdout = tables["val"] + tables["test"]
    heldout_index = SimilarityIndex([row["sequence"] for row in holdout], threshold)
    inventory, detail_digest = scan_details()
    by_id = {row["peptide_id"]: row for row in inventory}
    for row in old_rows:
        raw = by_id[row["peptide_id"]]
        if raw["structure_tier"] != "linear" or raw["sequence"] != row["sequence"]:
            raise ValueError(f"Existing sequence failed detail validation: {row['peptide_id']}")

    statuses = Counter()
    seen = set(existing)
    for row in sorted(inventory, key=lambda r: int(r["peptide_id"])):
        seq = row["sequence"]
        status = row["structure_tier"]
        row["holdout_neighbor_id"] = ""
        if status == "linear":
            if seq in existing:
                status = "existing_" + existing[seq]["split"]
            elif seq in seen:
                status = "duplicate_sequence"
            elif (neighbor := next(heldout_index.neighbors(seq), None)) is not None:
                status = "excluded_holdout_neighbor"
                row["holdout_neighbor_id"] = holdout[neighbor]["peptide_id"]
            else:
                status = "added_train"
                tables["train"].append(dict(
                    peptide_id=row["peptide_id"], sequence=seq, **describe(seq),
                    evidence_status="gram_tag_present_unadjudicated" if row["database_gram_negative_tag"]
                    else "gram_tag_absent_unadjudicated",
                    activity_positive_label="not_assigned",
                    reconstruction_inclusion="expanded_sequence_reconstruction",
                    split="train", descriptor_config_sha256=CONFIG_SHA256, cluster_id=""))
                seen.add(seq)
        row["decision"] = status
        statuses[status] += 1

    cluster_training(tables["train"], threshold)
    matrix = np.array([[float(row[f]) for f in FEATURES] for row in tables["train"]])
    std = matrix.std(axis=0)
    scaler = dict(features=FEATURES, fitted_on="train", training_rows=len(matrix),
                  mean=matrix.mean(axis=0).tolist(), std=std.tolist(),
                  scale=np.where(std == 0, 1, std).tolist(), variance_ddof=0,
                  descriptor_config_sha256=CONFIG_SHA256)
    manifest = []
    for name, rows in tables.items():
        save_csv(out / f"{name}.csv", rows, list(rows[0]))
        scaled = [dict(row, **dict(zip(FEATURES, standardize(row, scaler)))) for row in rows]
        save_csv(out / f"{name}_scaled.csv", scaled, list(scaled[0]))
        manifest.extend({field: row[field] for field in ("peptide_id", "sequence", "cluster_id", "split")}
                        for row in rows)
    save_csv(out / "split_manifest.csv", manifest, list(manifest[0]))
    save_csv(out / "detail_audit.csv", inventory, list(inventory[0]))
    (out / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")

    listing = read_csv(AUDIT)
    uninspected = [r for r in listing if r["sequence_candidate"] == "True" and r["id"] not in by_id]
    summary = dict(input_rows=len(manifest), detail_records=len(inventory), detail_snapshot_sha256=detail_digest,
                   threshold=str(threshold), similarity_definition="1 - Levenshtein distance / max(lengths)",
                   split_counts={k: len(v) for k, v in tables.items()},
                   structure_counts=dict(Counter(r["structure_tier"] for r in inventory)),
                   decisions=dict(statuses), added_train_gram_tagged=sum(
                       r["decision"] == "added_train" and r["database_gram_negative_tag"] for r in inventory),
                   uninspected_list_candidates=len(uninspected),
                   uninspected_list_candidates_terminal_modified=sum(
                       r["has_terminal_modification"] == "True" for r in uninspected),
                   holdout_membership="preserved from dbaasp_split_v1",
                   scaler_fitted_on="train",
                   source_manifest_sha256=hashlib.sha256((BASE / "split_manifest.csv").read_bytes()).hexdigest())
    report = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    build(args.out)
