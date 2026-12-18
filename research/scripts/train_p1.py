"""条件重构模型训练与验证。"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / 'research/scripts'))
sys.path.insert(0, str(ROOT / 'research/modules'))

import torch
import torch.nn.functional as F

from amp_generation.data import (AMINO_ACIDS, DATA_DIR, IGNORE_INDEX, MASK_ID, PeptideDataset,
                  ROOT as DATA_ROOT, STRATEGIES, TRAIN_MASK_STRATEGIES, TOKEN_TO_ID, VOCAB_SIZE,
                  collate_batch, make_loader)
from baseline_models import ConditionalGRU
from p1_common import build_any_model
from descriptor_features import FEATURE_GROUPS, extra_features


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def class_weights(train_rows, mode):
    if mode == "none":
        return None
    counts = Counter("".join(row["sequence"] for row in train_rows))
    values = torch.tensor([counts[a] for a in AMINO_ACIDS],
                          dtype=torch.float).clamp_min(1.0)
    if mode == "inv_sqrt":
        weights = values.rsqrt()
    elif mode == "inv":
        weights = 1.0 / values
    else:
        raise ValueError(f"未知类别权重模式：{mode}")
    weights = weights / weights.mean()
    tensor = torch.zeros(VOCAB_SIZE, dtype=torch.float)
    tensor[2:] = weights
    return tensor


def swap_rank_loss(logits, labels):
    """学习真实排列与两位交换排列之间的排序。"""
    masked = labels.ne(IGNORE_INDEX)

    targets = labels.masked_fill(~masked, 2)
    scores = logits.gather(-1, targets.unsqueeze(1).expand(-1, targets.size(1), -1))
    correct = scores.diagonal(dim1=1, dim2=2)
    margin = (correct.unsqueeze(1) + correct.unsqueeze(2)) - (scores + scores.transpose(1, 2))
    pairs = masked.unsqueeze(1) & masked.unsqueeze(2) & targets.unsqueeze(1).ne(targets.unsqueeze(2))
    pairs = pairs.triu(diagonal=1)

    return (F.softplus(-margin) * pairs).sum() / pairs.sum().clamp_min(1)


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


def model_config(args):
    if args.arch == "transformer":
        return {
            "model_type": "transformer", "condition_size": 11,
            "vocab_size": VOCAB_SIZE, "d_model": args.d_model,
            "nhead": args.nhead, "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward, "dropout": args.dropout,
            "max_len": 64,
        }
    return {
        "condition_size": 11, "embedding_dim": 32, "hidden_dim": 64,
        "condition_dim": 16, "dropout": args.dropout,
    }


class ExtraConditionDataset(PeptideDataset):
    def add_conditions(self, group, mean, scale):
        raw = torch.tensor([extra_features(row["sequence"], group) for row in self.rows],
                           dtype=torch.float64)
        self.extra_conditions = ((raw - mean) / scale).float()

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["condition"] = torch.cat((sample["condition"], self.extra_conditions[index]))
        return sample


LONG_SELECTION_SEEDS = (101, 102)


def long_validation_loader(dataset, batch_size):
    samples = []
    for i, row in enumerate(dataset.rows):
        length = len(row["sequence"])
        count = round(0.3 * length)
        if count < 9:
            continue
        sample = dataset[i]
        for seed in LONG_SELECTION_SEEDS:
            positions = random.Random(f"{seed}:{row['peptide_id']}").sample(range(length), count)
            mask = torch.zeros(length, dtype=torch.bool)
            mask[positions] = True
            target = sample["target_ids"]
            samples.append(dict(sample, mask=mask, strategy="long_selection",
                                input_ids=target.masked_fill(mask, MASK_ID),
                                labels=target.masked_fill(~mask, IGNORE_INDEX)))
    if not samples:
        raise ValueError("No validation peptides with at least nine masked positions")
    return torch.utils.data.DataLoader(samples, batch_size=batch_size, collate_fn=collate_batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("transformer", "gru"), required=True)
    parser.add_argument("--class-weight", choices=("none", "inv_sqrt", "inv"),
                        default="none")
    parser.add_argument("--strategy", choices=STRATEGIES, default="random")
    parser.add_argument("--train-strategy", choices=TRAIN_MASK_STRATEGIES,
                        help="override training masks while retaining --strategy for validation")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--extra-descriptors", choices=FEATURE_GROUPS)
    parser.add_argument("--select-long-mask", action="store_true",
                        help="select best checkpoint by token loss on two fixed long-mask templates per peptide")
    parser.add_argument("--swap-loss-weight", type=float, default=0.0,
                        help="weight of the same-composition swap ranking loss")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.limit < 0:
        parser.error("epochs/batch-size/patience 须为正，limit 不能为负")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr 须为有限正数")
    if not math.isfinite(args.swap_loss_weight) or args.swap_loss_weight < 0:
        parser.error("swap-loss-weight must be finite and nonnegative")
    if args.dropout is None:
        args.dropout = 0.15 if args.arch == "transformer" else 0.1
    if not 0 <= args.dropout < 1:
        parser.error("dropout 须在 [0,1) 内")
    if args.d_model % args.nhead:
        parser.error("d-model 必须能被 nhead 整除")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_type = ExtraConditionDataset if args.extra_descriptors else PeptideDataset
    train_data = dataset_type("train", args.train_strategy or args.strategy, args.seed, args.data_dir)
    val_data = dataset_type("val", args.strategy, args.seed, args.data_dir)
    if train_data.features != val_data.features:
        raise ValueError("训练集与验证集描述符顺序不一致")
    if args.limit:
        train_data.rows = random.Random(args.seed).sample(
            train_data.rows, min(args.limit, len(train_data.rows)))
    extra_scaler = None
    features = list(train_data.features)
    if args.extra_descriptors:
        raw = torch.tensor([extra_features(row["sequence"], args.extra_descriptors)
                            for row in train_data.rows], dtype=torch.float64)
        mean, std = raw.mean(dim=0), raw.std(dim=0, unbiased=False)
        scale = torch.where(std > 0, std, torch.ones_like(std))
        for data in (train_data, val_data):
            data.add_conditions(args.extra_descriptors, mean, scale)
        extra_scaler = dict(mean=mean.tolist(), scale=scale.tolist(), fitted_on="train")
        features.extend(FEATURE_GROUPS[args.extra_descriptors])
    train_loader = make_loader(train_data, args.batch_size)
    val_loader = make_loader(val_data, args.batch_size)
    long_loader = long_validation_loader(val_data, args.batch_size) if args.select_long_mask else None

    config = model_config(args)
    config["condition_size"] = len(features)
    model = build_any_model(config).to(device)
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["model_config"] != config or checkpoint["token_to_id"] != TOKEN_TO_ID:
            raise ValueError("Initialization checkpoint architecture or vocabulary differs")
        model.load_state_dict(checkpoint["model_state"], strict=True)
    weights = class_weights(train_data.rows, args.class_weight)
    if weights is not None:
        weights = weights.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.out or ROOT / f"experiments/outputs/p1_{args.arch}_{args.class_weight}_{stamp}"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("输出目录非空，请另选 --out")
    output.mkdir(parents=True, exist_ok=True)
    run_config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "out": str(output), "model_config": config,
        "features": features,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "device": str(device), "torch_version": str(torch.__version__),
        "training_rows": len(train_data), "validation_rows": len(val_data),
        "source_sha256": {name: sha256(args.data_dir / name) for name in
                          ("train_scaled.csv", "val_scaled.csv", "scaler.json",
                           "split_manifest.csv")},
        "code_sha256": {name: sha256(Path(__file__).with_name(name) if Path(__file__).with_name(name).exists() else ROOT / "scripts" / name)
                        for name in ("train_p1.py", "p1_transformer.py",
                                     "p1_common.py")},
        "train_mask_rule": "sha256(seed:epoch:peptide_id:strategy)",
        "loss": ("weighted cross entropy" if args.class_weight != "none"
                 else "cross entropy"),
        "class_weight": args.class_weight,
        "init_checkpoint_sha256": sha256(args.init_checkpoint) if args.init_checkpoint else None,
        "extra_scaler": extra_scaler,
    }
    if long_loader is not None:
        run_config["checkpoint_selection"] = {
            "metric": "long_mask_token_cross_entropy", "mask_fraction": 0.30,
            "min_masked": 9, "mask_seeds": LONG_SELECTION_SEEDS, "templates": len(long_loader.dataset),
        }
    if args.swap_loss_weight:
        run_config["loss"] += " + weighted same-composition swap ranking"
    (output / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"arch={args.arch}, class_weight={args.class_weight}, "
          f"params={run_config['parameter_count']}, device={device}", flush=True)
    print(f"output={output}", flush=True)

    best_loss, stale = float("inf"), 0
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = None
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            train_data.epoch = epoch
            model.train()
            swap_losses = []
            for batch in train_loader:
                inputs = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                condition = batch["condition"].to(device)
                logits = model(inputs, batch["lengths"], condition)
                loss = F.cross_entropy(logits[labels != IGNORE_INDEX],
                                       labels[labels != IGNORE_INDEX],
                                       weight=weights)
                if args.swap_loss_weight:
                    swap_loss = swap_rank_loss(logits, labels)
                    loss = loss + args.swap_loss_weight * swap_loss
                    swap_losses.append(swap_loss.detach())
                if not torch.isfinite(loss):
                    raise RuntimeError("出现非有限损失")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            train = evaluate(model, train_loader, device)
            val = evaluate(model, val_loader, device)
            long_val = evaluate(model, long_loader, device) if long_loader is not None else None
            selection_loss = long_val["loss"] if long_val is not None else val["loss"]
            scheduler.step()
            row = {
                "epoch": epoch, "seconds": round(time.perf_counter() - start, 2),
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train["loss"],
                "train_token_accuracy": train["masked_token_accuracy"],
                "train_top3_accuracy": train["top3_accuracy"],
                "train_macro_residue_accuracy": train["macro_residue_accuracy"],
                "val_loss": val["loss"],
                "val_token_accuracy": val["masked_token_accuracy"],
                "val_sequence_recovery": val["sequence_recovery"],
                "val_top3_accuracy": val["top3_accuracy"],
                "val_macro_residue_accuracy": val["macro_residue_accuracy"],
            }
            if long_val is not None:
                row.update(long_val_loss=selection_loss,
                           long_val_token_accuracy=long_val["masked_token_accuracy"],
                           long_val_sequence_recovery=long_val["sequence_recovery"])
            if swap_losses:
                row["train_swap_rank_loss"] = torch.stack(swap_losses).mean().item()
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(f"epoch={epoch:03d} train_loss={train['loss']:.4f} "
                  f"train_acc={train['masked_token_accuracy']:.4f} "
                  f"val_loss={val['loss']:.4f} "
                  f"val_acc={val['masked_token_accuracy']:.4f} "
                  f"val_rec={val['sequence_recovery']:.4f} "
                  f"val_macro={val['macro_residue_accuracy']:.4f}"
                  + (f" long_val_loss={selection_loss:.4f}" if long_val is not None else ""), flush=True)
            if selection_loss < best_loss:
                best_loss, stale = selection_loss, 0
                torch.save({
                    "model_state": model.state_dict(),
                    "model_config": config,
                    "token_to_id": TOKEN_TO_ID,
                    "epoch": epoch,
                    "validation_metrics": val,
                    "long_validation_metrics": long_val,
                    "run_config": run_config,
                }, output / "best.pt")
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"早停：{args.patience} 轮无改善", flush=True)
                    break
    print(f"完成，最佳验证损失={best_loss:.4f}；测试集未参与", flush=True)


if __name__ == "__main__":
    main()
