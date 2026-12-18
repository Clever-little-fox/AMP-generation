"""读取冻结实验模板。"""
import csv


def read_templates(reference):
    with reference.open(encoding="utf-8-sig", newline="") as file:
        return {row["peptide_id"]: row for row in csv.DictReader(file)
                if row["run"] == "base_rank_base"}
