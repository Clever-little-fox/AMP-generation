"""训练原序列与组成保持扰动的排序模型。"""

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

from runtime import DATA_DIR, read_table, sha256, torch
from amp_generation.data import PAD_ID, TOKEN_TO_ID, VOCAB_SIZE
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class SequenceScorer(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, hidden, padding_idx=PAD_ID)
        self.mask_embedding = nn.Embedding(2, hidden)
        self.layers = nn.ModuleList(nn.Conv1d(hidden, hidden, 5, padding=2) for _ in range(3))
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, ids, masked):
        valid = ids.ne(PAD_ID)
        hidden = (self.embedding(ids) + self.mask_embedding(masked.long())).transpose(1, 2)
        valid = valid.unsqueeze(1)
        hidden = hidden * valid
        for conv in self.layers:
            hidden = (hidden + F.gelu(conv(hidden))) * valid
        selected = masked.unsqueeze(1) & valid
        global_mean = hidden.sum(-1) / valid.sum(-1).clamp_min(1)
        changed_mean = (hidden * selected).sum(-1) / selected.sum(-1).clamp_min(1)
        return self.head(torch.cat((global_mean, changed_mean), dim=1)).squeeze(-1)


class SwapTrainingData:
    def __init__(self, sequences, seed):
        self.sequences = sequences
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        rng = random.Random(f"{self.seed}:{self.epoch}:{index}")

        count = max(2, min(len(sequence) - 1, round(len(sequence) * rng.uniform(0.26, 0.40))))
        positions = rng.sample(range(len(sequence)), count)
        native = [TOKEN_TO_ID[a] for a in sequence]
        pairs = [(i, j) for i, j in combinations(positions, 2) if native[i] != native[j]]
        if not pairs:
            return None
        wrong = native.copy()
        i, j = rng.choice(pairs)
        wrong[i], wrong[j] = wrong[j], wrong[i]
        if rng.random() < 0.5:
            disjoint = [(a, b) for a, b in pairs if a not in (i, j) and b not in (i, j)]
            if disjoint:
                a, b = rng.choice(disjoint)
                wrong[a], wrong[b] = wrong[b], wrong[a]
        mask = torch.zeros(len(sequence), dtype=torch.bool)
        mask[positions] = True
        return torch.tensor(native), torch.tensor(wrong), mask


def collate(items):
    valid = [item for item in items if item is not None]
    if not valid:
        return None
    return [pad_sequence(column, batch_first=True) for column in zip(*valid, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler_path = args.data_dir / "scaler.json"
    train_path = args.data_dir / "train_scaled.csv"
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    rows = read_table(train_path, "train", scaler)
    data = SwapTrainingData([row["sequence"] for row in rows], args.seed)
    loader = torch.utils.data.DataLoader(data, batch_size=128, shuffle=True, collate_fn=collate,
                                         generator=torch.Generator().manual_seed(args.seed))
    model = SequenceScorer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    history = []
    for epoch in range(1, args.epochs + 1):
        data.epoch = epoch
        model.train()
        total = correct = loss_sum = 0
        for batch in loader:
            if batch is None:
                continue
            native, wrong, mask = [tensor.to(device) for tensor in batch]
            margin = model(native, mask) - model(wrong, mask)
            loss = F.softplus(-margin).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite sequence ranking loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = len(native)
            total += count
            correct += int((margin.detach() > 0).sum())
            loss_sum += float(loss.detach()) * count
        row = dict(epoch=epoch, pairs=total, pair_accuracy=correct / total, loss=loss_sum / total)
        history.append(row)
        print(row, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(seed=args.seed, epochs=args.epochs, device=str(device), training_rows=len(rows),
                  source_sha256={path.name: sha256(path) for path in (scaler_path, train_path)},
                  history=history)
    torch.save({"model_state": model.state_dict(), "config": config}, args.out / "scorer.pt")
    (args.out / "training.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
