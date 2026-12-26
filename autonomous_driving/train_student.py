"""Clean or PGD-adversarial behavior cloning of the frozen DQN teacher."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .env import ROOT, load_config
from .model import build_student
from .device import describe_device, resolve_device
from .pgd import pgd_attack


def load_split(directory, name):
    with np.load(directory / f"{name}.npz", allow_pickle=False) as data:
        return TensorDataset(torch.from_numpy(data["x"]), torch.from_numpy(data["y"]), torch.from_numpy(data["q"]))


def run_epoch(model, loader, device, optimizer=None, kd_weight=0.0, temperature=2.0):
    model.train(optimizer is not None)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, q in loader:
            x, y, q = (t.to(device, non_blocking=True) for t in (x, y, q))
            logits = model(x)
            loss = imitation_loss(logits, y, q, kd_weight, temperature)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def imitation_loss(logits, y, q, kd_weight=0.0, temperature=2.0):
    loss = nn.functional.cross_entropy(logits, y)
    if kd_weight:
        kd = nn.functional.kl_div(
            nn.functional.log_softmax(logits / temperature, dim=1),
            nn.functional.softmax(q / temperature, dim=1), reduction="batchmean",
        ) * temperature**2
        loss = (1 - kd_weight) * loss + kd_weight * kd
    return loss


def run_pgd_epoch(model, loader, device, attack, optimizer=None,
                  adv_weight=0.5, kd_weight=0.0, temperature=2.0):
    """Report clean and attacked agreement; optimize their weighted losses."""
    training = optimizer is not None
    model.train(training)
    totals = dict(loss=0.0, clean_loss=0.0, pgd_loss=0.0, clean_accuracy=0, pgd_accuracy=0)
    count = 0
    for x, y, q in loader:
        x, y, q = (t.to(device, non_blocking=True) for t in (x, y, q))
        if training:
            optimizer.zero_grad(set_to_none=True)
        adv = pgd_attack(model, x, y, **attack)
        with torch.set_grad_enabled(training):
            clean_logits, adv_logits = model(x), model(adv)
            clean_loss = imitation_loss(clean_logits, y, q, kd_weight, temperature)
            adv_loss = imitation_loss(adv_logits, y, q, kd_weight, temperature)
            loss = (1 - adv_weight) * clean_loss + adv_weight * adv_loss
            if training:
                loss.backward()
                optimizer.step()
        batch = len(y)
        totals["loss"] += loss.item() * batch
        totals["clean_loss"] += clean_loss.item() * batch
        totals["pgd_loss"] += adv_loss.item() * batch
        totals["clean_accuracy"] += (clean_logits.argmax(1) == y).sum().item()
        totals["pgd_accuracy"] += (adv_logits.argmax(1) == y).sum().item()
        count += batch
    return {key: value / count for key, value in totals.items()}


def evaluate_pgd(model, loader, device, attack, seed):
    # Fixed validation starts make epoch comparisons repeatable. Restore the
    # training RNG so validation cannot change later training examples/attacks.
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        return run_pgd_epoch(model, loader, device, attack)


def main():
    cfg = load_config("student.yaml")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path,
                   help="Defaults to checkpoints/student_pgd for --pgd, otherwise checkpoints/student.")
    p.add_argument("--epochs", type=int, default=cfg["epochs"])
    p.add_argument("--batch-size", type=int, default=cfg["batch_size"])
    p.add_argument("--lr", type=float, default=cfg["learning_rate"])
    p.add_argument("--seed", type=int, default=cfg["seed"])
    p.add_argument("--hidden-sizes", type=int, nargs="+", default=cfg["hidden_sizes"])
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N; explicit CUDA never falls back.")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--kd-weight", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--init-from", type=Path, help="Optional clean/student checkpoint for fine-tuning (new optimizer).")
    p.add_argument("--pgd", action="store_true", help="Enable adversarial training on the 16 neighbour features.")
    p.add_argument("--pgd-epsilon", type=float, nargs=4, default=[0.01] * 4, metavar=("X", "Y", "VX", "VY"))
    p.add_argument("--pgd-step-size", type=float, nargs=4, default=[0.0025] * 4, metavar=("X", "Y", "VX", "VY"))
    p.add_argument("--pgd-steps", type=int, default=10)
    p.add_argument("--pgd-restarts", type=int, default=1)
    p.add_argument("--pgd-eval-steps", type=int, default=20)
    p.add_argument("--pgd-eval-restarts", type=int, default=1)
    p.add_argument("--adv-weight", type=float, default=0.5, help="Loss weight on adversarial examples (0 < weight <= 1).")
    args = p.parse_args()
    if not 0 <= args.kd_weight <= 1 or args.temperature <= 0 or args.epochs < 1 or args.batch_size < 1:
        p.error("Invalid distillation, epoch or batch settings.")
    if args.threads < 1 or args.lr <= 0 or not np.isfinite(args.lr) or any(w < 1 for w in args.hidden_sizes):
        p.error("Threads, learning rate and hidden widths must be positive.")
    if not np.isfinite(args.temperature):
        p.error("Temperature must be finite.")
    if args.pgd:
        if any(v < 0 or not np.isfinite(v) for v in args.pgd_epsilon + args.pgd_step_size):
            p.error("PGD epsilon and step sizes must be finite and nonnegative.")
        if not any(args.pgd_epsilon) or any(e > 0 and a <= 0 for e, a in zip(args.pgd_epsilon, args.pgd_step_size)):
            p.error("Enable at least one perturbation feature and use positive steps for enabled features.")
        if min(args.pgd_steps, args.pgd_restarts, args.pgd_eval_steps, args.pgd_eval_restarts) < 1:
            p.error("PGD iteration/restart counts must be positive.")
        if not 0 < args.adv_weight <= 1:
            p.error("--adv-weight must be in (0, 1].")
    args.output = args.output or ROOT / "checkpoints" / ("student_pgd" if args.pgd else "student")
    if args.pgd and (args.output.resolve() == (ROOT / "checkpoints" / "student").resolve()
                     or (args.init_from and args.output.resolve() == args.init_from.resolve().parent)):
        p.error("Use a separate --output directory for PGD to preserve the clean/source checkpoint.")
    try:
        device = resolve_device(args.device)
    except (ValueError, RuntimeError) as error:
        p.error(str(error))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = build_student(args.hidden_sizes).to(device)
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location=device, weights_only=True)
        if list(checkpoint["hidden_sizes"]) != args.hidden_sizes:
            p.error("--hidden-sizes must match --init-from checkpoint.")
        model.load_state_dict(checkpoint["state_dict"])
        print(f"Initialized from {args.init_from}; optimizer starts fresh.", flush=True)
    print(describe_device(device), flush=True)
    print(f"Student: {sum(p.numel() for p in model.parameters()):,} parameters on {device}", flush=True)
    loader_args = dict(batch_size=args.batch_size, pin_memory=device.type == "cuda")
    train = DataLoader(load_split(args.data, "train"), **loader_args, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(load_split(args.data, "val"), **loader_args)
    test = DataLoader(load_split(args.data, "test"), **loader_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg["weight_decay"])
    args.output.mkdir(parents=True, exist_ok=True)
    best = (-1.0, float("-inf"))
    history = []
    attack = dict(epsilon=args.pgd_epsilon, step_size=args.pgd_step_size, steps=args.pgd_steps, restarts=args.pgd_restarts)
    eval_attack = dict(attack, steps=args.pgd_eval_steps, restarts=args.pgd_eval_restarts)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(resolved_device=str(device), torch_version=str(torch.__version__), cuda_build=torch.version.cuda,
                  environment=load_config("env.yaml"),
                  perturbation="neighbours_only; fixed ego/presence/padding/order" if args.pgd else "none",
                  selection="validation PGD accuracy then PGD CE loss" if args.pgd else "validation clean accuracy then CE loss")
    seed_ranges = args.data / "seed_ranges.json"
    if seed_ranges.exists():
        config["dataset_seed_ranges"] = json.loads(seed_ranges.read_text())
    (args.output / "training_config.json").write_text(json.dumps(config, indent=2) + "\n")
    if args.pgd:
        print(f"PGD neighbours only | epsilon={args.pgd_epsilon} | step={args.pgd_step_size} | "
              f"train {args.pgd_steps} steps x {args.pgd_restarts} restarts | "
              f"eval {args.pgd_eval_steps} steps x {args.pgd_eval_restarts} restarts | "
              f"adversarial loss weight={args.adv_weight}", flush=True)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        if args.pgd:
            train_metrics = run_pgd_epoch(model, train, device, attack, optimizer, args.adv_weight, args.kd_weight, args.temperature)
            val_metrics = evaluate_pgd(model, val, device, eval_attack, args.seed + 10000)
            val_acc = val_metrics["clean_accuracy"]
            score = (val_metrics["pgd_accuracy"], -val_metrics["pgd_loss"])
            record = dict(epoch=epoch, train=train_metrics, val=val_metrics)
            print(f"Epoch {epoch:03d} | train loss {train_metrics['loss']:.4f} "
                  f"clean {train_metrics['clean_accuracy']:.2%} PGD {train_metrics['pgd_accuracy']:.2%} | "
                  f"val clean {val_acc:.2%} PGD {val_metrics['pgd_accuracy']:.2%} "
                  f"PGD loss {val_metrics['pgd_loss']:.4f}", flush=True)
        else:
            train_loss, train_acc = run_epoch(model, train, device, optimizer, args.kd_weight, args.temperature)
            val_loss, val_acc = run_epoch(model, val, device)
            print(f"Epoch {epoch:03d} | train loss {train_loss:.4f} acc {train_acc:.2%} | val loss {val_loss:.4f} acc {val_acc:.2%}", flush=True)
            record = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc, val_loss=val_loss, val_accuracy=val_acc)
            score = (val_acc, -val_loss)
        record["seconds"] = time.perf_counter() - started
        history.append(record)
        print(f"  {record['seconds']:.1f}s | output: {args.output}", flush=True)
        if score > best:
            best = score
            saved = dict(hidden_sizes=args.hidden_sizes, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                         epoch=epoch, val_accuracy=val_acc, seed=args.seed, training_config=config)
            if args.pgd:
                saved["val_pgd_accuracy"] = val_metrics["pgd_accuracy"]
            torch.save(saved, args.output / "best.pt")
        # Preserve completed epoch metrics even if a long run is interrupted.
        (args.output / "training_metrics.json").write_text(json.dumps(dict(config=config, history=history), indent=2) + "\n")
    model.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True)["state_dict"])
    if args.pgd:
        test_metrics = evaluate_pgd(model, test, device, eval_attack, args.seed + 20000)
        print(f"Held-out teacher imitation | clean {test_metrics['clean_accuracy']:.2%} | "
              f"PGD {test_metrics['pgd_accuracy']:.2%}", flush=True)
        result = dict(best_val_pgd_accuracy=best[0], test=test_metrics, config=config, history=history)
    else:
        test_loss, test_acc = run_epoch(model, test, device)
        print(f"Held-out teacher imitation: {test_acc:.2%} (loss {test_loss:.4f})", flush=True)
        result = dict(best_val_accuracy=best[0], test_accuracy=test_acc, config=config, history=history)
    (args.output / "training_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
