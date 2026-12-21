"""Supervised behavior cloning of the DQN with optional Q-value distillation."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .env import ROOT, load_config
from .model import build_student


def load_split(directory, name):
    with np.load(directory / f"{name}.npz", allow_pickle=False) as data:
        return TensorDataset(torch.from_numpy(data["x"]), torch.from_numpy(data["y"]), torch.from_numpy(data["q"]))


def run_epoch(model, loader, device, optimizer=None, kd_weight=0.0, temperature=2.0):
    model.train(optimizer is not None)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, q in loader:
            x, y, q = x.to(device), y.to(device), q.to(device)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if kd_weight:
                kd = nn.functional.kl_div(nn.functional.log_softmax(logits / temperature, dim=1), nn.functional.softmax(q / temperature, dim=1), reduction="batchmean") * temperature**2
                loss = (1 - kd_weight) * loss + kd_weight * kd
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def main():
    cfg = load_config("student.yaml")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "student")
    p.add_argument("--epochs", type=int, default=cfg["epochs"])
    p.add_argument("--batch-size", type=int, default=cfg["batch_size"])
    p.add_argument("--lr", type=float, default=cfg["learning_rate"])
    p.add_argument("--seed", type=int, default=cfg["seed"])
    p.add_argument("--hidden-sizes", type=int, nargs="+", default=cfg["hidden_sizes"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--kd-weight", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=2.0)
    args = p.parse_args()
    if not 0 <= args.kd_weight <= 1 or args.temperature <= 0 or args.epochs < 1 or args.batch_size < 1:
        p.error("Invalid distillation, epoch or batch settings.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = build_student(args.hidden_sizes).to(device)
    print(f"Student: {sum(p.numel() for p in model.parameters()):,} parameters on {device}", flush=True)
    train = DataLoader(load_split(args.data, "train"), batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(load_split(args.data, "val"), batch_size=args.batch_size)
    test = DataLoader(load_split(args.data, "test"), batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg["weight_decay"])
    args.output.mkdir(parents=True, exist_ok=True)
    best = (-1.0, float("-inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train, device, optimizer, args.kd_weight, args.temperature)
        val_loss, val_acc = run_epoch(model, val, device)
        print(f"Epoch {epoch:03d} | train loss {train_loss:.4f} acc {train_acc:.2%} | val loss {val_loss:.4f} acc {val_acc:.2%}", flush=True)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc, val_loss=val_loss, val_accuracy=val_acc))
        score = (val_acc, -val_loss)
        if score > best:
            best = score
            torch.save(dict(hidden_sizes=args.hidden_sizes, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, epoch=epoch, val_accuracy=val_acc, seed=args.seed), args.output / "best.pt")
    model.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True)["state_dict"])
    test_loss, test_acc = run_epoch(model, test, device)
    print(f"Held-out teacher imitation: {test_acc:.2%} (loss {test_loss:.4f})", flush=True)
    (args.output / "training_metrics.json").write_text(json.dumps(dict(best_val_accuracy=best[0], test_accuracy=test_acc, history=history), indent=2) + "\n")


if __name__ == "__main__":
    main()
