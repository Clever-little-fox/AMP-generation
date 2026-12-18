"""基线训练与条件消融。"""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from amp_generation.data import (CONDITIONS, DATA_DIR, IGNORE_INDEX, ROOT, STRATEGIES,
                  TOKEN_TO_ID, PeptideDataset, condition_indices, make_loader)
from baseline_models import build_model, expected_moment_loss


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_reference(path, config):
    if path is None:
        return {}
    previous = json.loads((path / "config.json").read_text(encoding="utf-8-sig"))
    if config["moment_weight"] != previous.get("moment_weight", 0):
        raise ValueError("损失权重不同，请勿将优化实验当作旧实验的数值复现")
    if config.get("model", "gru") == "cvae":
        for key in ("beta", "kl_warmup"):
            if config[key] != previous.get(key):
                raise ValueError(f"CVAE的{key}与旧实验不同")
    keys = ("condition", "strategy", "seed", "batch_size", "lr", "patience", "limit",
            "model_config", "features", "source_sha256", "initial_model_sha256",
            "parameter_count", "training_rows", "validation_rows", "train_mask_rule")
    for key in keys:
        if config[key] != previous[key]:
            raise ValueError(f"与旧实验的{key}不一致，无法核验复现")
    with (path / "metrics.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("旧实验metrics.csv为空")
    return {int(row["epoch"]): row for row in rows}


def fit_moment_scale(data, data_dir):
    """仅由训练集计算mu²的总体标准差，用于辅助损失的量纲归一。"""
    from amp_generation.descriptors import CONFIG_SHA256

    scaler = json.loads((data_dir / "scaler.json").read_text(encoding="utf-8-sig"))
    if scaler["descriptor_config_sha256"] != CONFIG_SHA256:
        raise ValueError("疏水矩定义与训练数据不一致")
    i = data.features.index("hydrophobic_moment")
    values = [(float(r["hydrophobic_moment"]) * scaler["scale"][i] + scaler["mean"][i]) ** 2
              for r in data.rows]
    scale = statistics.pstdev(values)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("训练集mu²的标准差必须为有限正数")
    return scale


def run_epoch(model, loader, device, zero_columns=(), optimizer=None,
              *, moment_weight=0.0, moment_scale=None, beta=1.0, eval_seed=42):
    training = optimizer is not None
    model.train(training)
    cvae = getattr(model, "is_cvae", False)
    if cvae and moment_weight:
        raise ValueError("CVAE不能使用独立位置采样的疏水矩损失")
    kl_vector = torch.zeros(model.latent_dim, dtype=torch.float64) if cvae else None
    eval_rng = torch.Generator(device="cpu").manual_seed(eval_seed) if cvae and not training else None
    loss_sum = correct = tokens = recovered = valid_rows = seen = 0
    moment_sum = posterior_correct = latent_tv_sum = 0.0
    fingerprint = hashlib.sha256()
    for batch in loader:
        # 将输入顺序和mask写入摘要；两组共有轮次应有相同摘要。
        payload = [batch["peptide_id"], batch["input_ids"].tolist()]
        fingerprint.update(json.dumps(payload, separators=(",", ":")).encode())
        inputs = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        target = batch["target_ids"].to(device)
        mask = batch["mask"].to(device)
        condition = batch["condition"].to(device)
        if zero_columns:
            condition = condition.clone()
            condition[:, zero_columns] = 0.0
        seen += len(inputs)
        count = int(mask.sum().item())
        if count == 0:
            continue
        valid = mask.any(dim=1)
        valid_count = int(valid.sum().item())
        with torch.set_grad_enabled(training):
            if cvae:
                eps = torch.randn(len(inputs), model.latent_dim, generator=eval_rng) if eval_rng is not None else None
                logits, kl = model(inputs, batch["lengths"], condition, target, eps)
            else:
                logits = model(inputs, batch["lengths"], condition)
            loss = F.cross_entropy(logits[labels != IGNORE_INDEX], labels[labels != IGNORE_INDEX])
            moment_loss = None
            objective = loss * count / valid_count + beta * kl[valid].sum(-1).mean() if cvae else loss
            if moment_weight:
                moment_loss = expected_moment_loss(
                    logits, inputs, target, mask, batch["lengths"], moment_scale)[valid].mean()
                objective = loss + moment_weight * moment_loss
            if not torch.isfinite(objective):
                raise RuntimeError("出现非有限损失")
            if training:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        prediction = logits.detach().argmax(dim=-1)
        if cvae:
            posterior_correct += int(((prediction == target) & mask).sum().item())
            kl_vector += kl.detach()[valid].sum(0).cpu().double()
            if not training:
                prediction = model.greedy(inputs, batch["lengths"], condition)
                latent_tv_sum += float(model.latent_teacher_tv(inputs, batch["lengths"], condition, target)[mask].sum().item())
        correct += int(((prediction == target) & mask).sum().item())
        recovered += int((((prediction == target) | ~mask).all(dim=1) & valid).sum().item())
        valid_rows += valid_count
        tokens += count
        loss_sum += loss.item() * count
        if moment_loss is not None:
            moment_sum += moment_loss.item() * int(valid.sum().item())
    if tokens == 0:
        raise RuntimeError("没有可预测位置，请检查mask覆盖情况")
    metrics = {
        "loss": loss_sum / tokens, "masked_token_accuracy": correct / tokens,
        "sequence_recovery": recovered / valid_rows, "mask_coverage": valid_rows / seen,
        "masked_tokens": tokens, "valid_rows": valid_rows,
        "input_mask_sha256": fingerprint.hexdigest(),
        "moment_loss": moment_sum / valid_rows if moment_weight else None,
        "total_loss": loss_sum / tokens + moment_weight * moment_sum / valid_rows,
    }
    if cvae:
        kl_mean = kl_vector / valid_rows
        metrics.update(
            reconstruction_loss=loss_sum / tokens, reconstruction_nll_per_sequence=loss_sum / valid_rows,
            kl=kl_mean.sum().item(), kl_dims_above_0p01=int((kl_mean > .01).sum().item()),
            kl_per_dim=json.dumps(kl_mean.tolist()), posterior_masked_token_accuracy=posterior_correct / tokens,
            prior_latent_teacher_tv=latent_tv_sum / tokens if not training else None,
            loss=loss_sum / valid_rows + beta * kl_mean.sum().item(),
            total_loss=loss_sum / valid_rows + beta * kl_mean.sum().item(),
        )
    return metrics


def kl_weight(epoch, maximum, warmup):
    return maximum * min(1.0, epoch / max(1, warmup))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("gru", "cvae"), default="gru")
    parser.add_argument("--condition", choices=CONDITIONS, default="real")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--strategy", choices=STRATEGIES, default="random")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--moment-weight", type=float, default=0.0)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--beta", type=float, default=1.0, help="CVAE最大KL权重，验证始终使用此值")
    parser.add_argument("--kl-warmup", type=int, default=10)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.limit < 0:
        parser.error("epochs/batch-size/patience须为正，limit不能为负")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr须为有限正数")
    if not math.isfinite(args.moment_weight) or args.moment_weight < 0:
        parser.error("moment-weight须为有限非负数")
    if args.moment_weight and args.condition != "real":
        parser.error("本轮辅助损失对照仅用于完整真实条件")
    if args.latent_dim < 1 or args.kl_warmup < 0 or not math.isfinite(args.beta) or args.beta < 0:
        parser.error("latent-dim须为正；beta有限非负；kl-warmup非负")
    if args.model == "cvae" and args.moment_weight:
        parser.error("独立位置采样的疏水矩辅助损失不适用于自回归CVAE，本轮请保持moment-weight=0")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data = PeptideDataset("train", args.strategy, args.seed, args.data_dir)
    val_data = PeptideDataset("val", args.strategy, args.seed, args.data_dir)
    if train_data.features != val_data.features:
        raise ValueError("训练与验证的描述符顺序不一致")
    zero_columns = condition_indices(train_data.features, args.condition)
    moment_scale = fit_moment_scale(train_data, args.data_dir) if args.moment_weight else None
    if args.limit:
        train_data.rows = random.Random(args.seed).sample(
            train_data.rows, min(args.limit, len(train_data)))
    train_loader = make_loader(train_data, args.batch_size)
    val_loader = make_loader(val_data, args.batch_size)
    model_config = dict(condition_size=11, embedding_dim=32, hidden_dim=64,
                        condition_dim=16, dropout=0.1)
    if args.model == "cvae":
        model_config.update(model_type="cvae", latent_dim=args.latent_dim)
    model = build_model(model_config).to(device)
    initial_hash = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        initial_hash.update(name.encode())
        initial_hash.update(bytes(tensor.detach().cpu().contiguous()
                                  .view(torch.uint8).flatten().tolist()))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = f"_mw{args.moment_weight:g}" if args.moment_weight else ""
    prefix = "amp_cvae" if args.model == "cvae" else "amp"
    output = args.out or ROOT / f"data/outputs/{prefix}_{args.condition}{tag}_seed{args.seed}_{stamp}"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("输出目录非空，请另选--out")
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        out=str(output), model_config=model_config, features=train_data.features,
        dropped_features=[train_data.features[i] for i in zero_columns],
        kept_features=[f for i, f in enumerate(train_data.features) if i not in zero_columns],
        parameter_count=sum(p.numel() for p in model.parameters()),
        initial_model_sha256=initial_hash.hexdigest(), device=str(device),
        training_rows=len(train_data), validation_rows=len(val_data),
        torch_version=str(torch.__version__),
        moment_squared_scale=moment_scale,
        auxiliary_loss="E[(mu_generated²-mu_target²)²] / std_train(mu²)²; independent sampling T=1" if args.moment_weight else None,
        loss_units="nats per valid sequence (masked reconstruction sum + beta*KL)" if args.model == "cvae" else "cross entropy per masked residue",
        checkpoint_selection="minimum fixed-beta posterior validation objective (NLL per sequence + beta*KL)" if args.model == "cvae" else "minimum validation cross entropy",
        train_accuracy_mode="posterior teacher forcing" if args.model == "cvae" else "masked classification",
        validation_accuracy_mode="free autoregressive rollout with conditional prior mean; no original tokens as history" if args.model == "cvae" else "masked classification",
        validation_posterior_sampling="one fixed standard-normal draw per row/batch order; eval_seed=seed" if args.model == "cvae" else None,
        train_mask_rule="sha256(seed:epoch:peptide_id:strategy)",
        source_sha256={name: sha256(args.data_dir / name) for name in
                       ("train_scaled.csv", "val_scaled.csv", "scaler.json", "split_manifest.csv")},
        code_sha256={name: sha256(ROOT / "src/amp_generation" / name) if name in ("data.py", "descriptors.py") else sha256(Path(__file__).with_name("train_baseline.py" if name == "train.py" else "baseline_models.py"))
                     for name in ("data.py", "model.py", "train.py") +
                     (("descriptors.py",) if args.moment_weight else ())},
    )
    reference = read_reference(args.reference, config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"condition={args.condition}, device={device}, output={output}")
    print(f"保留条件：{config['kept_features']}")
    if args.moment_weight:
        print(f"辅助损失权重={args.moment_weight}，std_train(mu²)={moment_scale:.6f}；仍按验证交叉熵选best.pt")

    best_loss, stale = float("inf"), 0
    compared, loss_differences, acc_differences = [], [], []
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = None
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            train_data.epoch = epoch
            beta = kl_weight(epoch, args.beta, args.kl_warmup)
            train = run_epoch(model, train_loader, device, zero_columns, optimizer,
                              moment_weight=args.moment_weight, moment_scale=moment_scale, beta=beta)
            val = run_epoch(model, val_loader, device, zero_columns,
                            moment_weight=args.moment_weight, moment_scale=moment_scale, beta=args.beta, eval_seed=args.seed)
            row = {"epoch": epoch, "seconds": round(time.perf_counter() - start, 2)}
            if args.model == "cvae":
                row.update(train_beta=beta, val_beta=args.beta)
            row.update({f"train_{k}": v for k, v in train.items()})
            row.update({f"val_{k}": v for k, v in val.items()})
            if epoch in reference:
                old = reference[epoch]
                for key in ("train_input_mask_sha256", "val_input_mask_sha256"):
                    if row[key] != old[key]:
                        raise RuntimeError(f"第{epoch}轮的{key}与旧实验不一致")
                compared.append(epoch)
                loss_differences.append(abs(val["loss"] - float(old["val_loss"])))
                acc_differences.append(abs(val["masked_token_accuracy"] - float(old["val_masked_token_accuracy"])))
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(f"epoch={epoch:02d} train_loss={train['loss']:.4f} "
                  f"val_loss={val['loss']:.4f} val_acc={val['masked_token_accuracy']:.2%}")
            if args.model == "cvae":
                print(f"  beta={beta:.2f} val_recon_CE={val['reconstruction_loss']:.4f} "
                      f"val_KL={val['kl']:.4f} prior_latent_TV={val['prior_latent_teacher_tv']:.4f}")
            if val["loss"] < best_loss:
                best_loss, stale = val["loss"], 0
                torch.save({"model_state": model.state_dict(), "model_config": model_config,
                            "token_to_id": TOKEN_TO_ID, "epoch": epoch,
                            "validation_metrics": val, "run_config": config}, output / "best.pt")
            else:
                stale = 0 if args.model == "cvae" and epoch < args.kl_warmup else stale + 1
                if stale >= args.patience:
                    break
    if reference:
        report = {
            "reference": str(args.reference.resolve()),
            "config_and_initial_weights_match": True,
            "compared_epochs": compared, "reference_epochs": len(reference),
            "all_reference_epochs_compared": set(compared) == set(reference),
            "input_masks_match_in_compared_epochs": True,
            "max_abs_val_loss_difference": max(loss_differences, default=0.0),
            "max_abs_val_accuracy_difference": max(acc_differences, default=0.0),
            "metrics_match_within_1e_5": bool(compared) and
                max(loss_differences + acc_differences) <= 1e-5,
        }
        (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"核验共有{len(compared)}轮；指标误差≤1e-5：{report['metrics_match_within_1e_5']}")
    print(f"完成，最佳验证损失={best_loss:.4f}；测试集未参与")


if __name__ == "__main__":
    main()
