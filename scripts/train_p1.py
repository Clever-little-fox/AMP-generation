"""条件重构模型训练与验证。"""
import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
import torch.nn.functional as F
from amp_generation.data import (AMINO_ACIDS, DATA_DIR, IGNORE_INDEX, TOKEN_TO_ID,
                                 PeptideDataset, make_loader)
from amp_generation.descriptors import FEATURES, EXTRA_FEATURES, describe, standardize, merge_scalers
from p1_common import BEST_MODEL_CONFIG, build_any_model
from runtime import sha256

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = correct = total = recovery = valid_rows = rows = top3 = 0
    residue_support = Counter()
    residue_correct = Counter()
    for batch in loader:
        inputs = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        target = batch["target_ids"].to(device)
        mask = batch["mask"].to(device)
        condition = batch["condition"].to(device)
        count = int(mask.sum())
        if count == 0:
            continue
        logits = model(inputs, batch["lengths"], condition)
        loss = F.cross_entropy(logits[labels != IGNORE_INDEX],
                               labels[labels != IGNORE_INDEX])
        loss_sum += float(loss) * count
        prediction = logits.argmax(-1)
        correct += int(((prediction == target) & mask).sum())
        valid = mask.any(dim=1)
        recovery += int((((prediction == target) | ~mask).all(dim=1) & valid).sum())
        valid_rows += int(valid.sum())
        rows += len(inputs)
        selected = mask
        top3 += int((logits[selected].topk(3, dim=-1).indices ==
                     target[selected][:, None]).any(dim=-1).sum())
        for index in target[selected].tolist():
            residue_support[AMINO_ACIDS[index - 2]] += 1
        for true, pred in zip(target[selected].tolist(), prediction[selected].tolist()):
            if true == pred:
                residue_correct[AMINO_ACIDS[true - 2]] += 1
        total += count
    if total == 0:
        raise RuntimeError("没有可评估的遮盖位置")
    macro = [residue_correct[aa] / residue_support[aa]
             for aa in residue_support if residue_support[aa] >= 20]
    return {
        "loss": loss_sum / total,
        "masked_token_accuracy": correct / total,
        "sequence_recovery": recovery / valid_rows,
        "top3_accuracy": top3 / total,
        "macro_residue_accuracy": sum(macro) / len(macro) if macro else None,
        "masked_tokens": total,
        "valid_rows": valid_rows,
        "rows": rows,
    }

class ConditionDataset(PeptideDataset):
    def set_scaler(self, scaler):
        self.condition_scaler = scaler

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample['condition'] = torch.tensor(standardize(describe(sample['sequence']), self.condition_scaler),
                                          dtype=torch.float32)
        return sample

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output must be a new directory")
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("epochs, patience and batch-size must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Invalid optimizer parameters")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = ConditionDataset("train", "random", args.seed, args.data_dir)
    val_data = ConditionDataset("val", "random", args.seed, args.data_dir)
    if train_data.features != val_data.features:
        raise ValueError("Training/validation feature mismatch")
    raw = torch.tensor([[describe(r["sequence"])[f] for f in EXTRA_FEATURES] for r in train_data.rows], dtype=torch.float64)
    mean, std = raw.mean(0), raw.std(0, unbiased=False)
    scale = torch.where(std > 0, std, torch.ones_like(std))
    base_scaler = json.loads((args.data_dir / 'scaler.json').read_text(encoding='utf-8'))
    scaler = merge_scalers(base_scaler, dict(mean=mean.tolist(), scale=scale.tolist(), fitted_on='train'))
    for dataset in (train_data, val_data):
        dataset.set_scaler(scaler)
    train_loader = make_loader(train_data, args.batch_size)
    val_loader = make_loader(val_data, args.batch_size)
    model_config = dict(BEST_MODEL_CONFIG)
    model = build_any_model(model_config).to(device)
    config = dict(data_dir=str(args.data_dir), out=str(args.out), seed=args.seed,
                  epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                  lr=args.lr, weight_decay=args.weight_decay, arch="transformer",
                  strategy="random", class_weight="none", extra_descriptors="global",
                  model_config=model_config, features=list(FEATURES),
                  training_rows=len(train_data), validation_rows=len(val_data),
                  condition_scaler=scaler,
                  source_sha256={name: sha256(args.data_dir / name) for name in
                                 ("train_scaled.csv", "val_scaled.csv", "scaler.json", "split_manifest.csv")},
                  code_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                               ("train_p1.py", "p1_transformer.py", "p1_common.py")},
                  device=str(device), torch_version=str(torch.__version__),
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  checkpoint_selection="minimum validation masked-token cross entropy")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best, stale = float("inf"), 0
    with (args.out / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = None
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            train_data.epoch = epoch
            model.train()
            for batch in train_loader:
                inputs = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                condition = batch["condition"].to(device)
                logits = model(inputs, batch["lengths"], condition)
                loss = F.cross_entropy(logits[labels != IGNORE_INDEX], labels[labels != IGNORE_INDEX])
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            train = evaluate(model, train_loader, device)
            val = evaluate(model, val_loader, device)
            scheduler.step()
            row = dict(epoch=epoch, seconds=time.perf_counter()-start, train_loss=train["loss"],
                       val_loss=val["loss"], val_token_accuracy=val["masked_token_accuracy"],
                       val_sequence_recovery=val["sequence_recovery"])
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)
            if val["loss"] < best:
                best, stale = val["loss"], 0
                torch.save(dict(model_state=model.state_dict(), model_config=model_config,
                                token_to_id=TOKEN_TO_ID, epoch=epoch, validation_metrics=val,
                                run_config=config), args.out / "best.pt")
            else:
                stale += 1
                if stale >= args.patience:
                    break


if __name__ == "__main__":
    main()
