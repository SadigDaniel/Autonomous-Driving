"""Collect clean observations, greedy teacher labels and Q-values by episode."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import ROOT, flatten, make_env
from .teacher import load_teacher, teacher_decision


def make_splits(train_episodes, val_episodes, test_episodes):
    """Keep the original seed starts where possible, moving later splits as needed."""
    counts = {"train": train_episodes, "val": val_episodes, "test": test_episodes}
    for name, count in counts.items():
        if count <= 0:
            raise ValueError(f"--{name}-episodes must be positive")
    train_start = 1000
    val_start = max(10000, train_start + train_episodes)
    test_start = max(100000, val_start + val_episodes)
    return [
        ("train", train_start, train_episodes),
        ("val", val_start, val_episodes),
        ("test", test_start, test_episodes),
    ]


def collect(env, teacher, seed_start, episodes):
    x, y, q, seeds = [], [], [], []
    for seed in range(seed_start, seed_start + episodes):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action, values = teacher_decision(teacher, obs)
            x.append(flatten(obs))
            y.append(action)
            q.append(values)
            seeds.append(seed)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    return dict(x=np.stack(x), y=np.asarray(y, dtype=np.int64), q=np.stack(q), episode_seed=np.asarray(seeds, dtype=np.int64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-episodes", type=int, default=1000)
    parser.add_argument("--val-episodes", type=int, default=150)
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the seed ranges without collecting data or loading the teacher.")
    args = parser.parse_args()
    try:
        splits = make_splits(args.train_episodes, args.val_episodes, args.test_episodes)
    except ValueError as error:
        parser.error(str(error))
    seed_ranges = {}
    for name, start, count in splits:
        seed_ranges[name] = dict(seed_start=start, seed_end=start + count - 1, episodes=count)
        print(f"{name}: {count} episodes, seeds {start}..{start + count - 1}", flush=True)
    test_start = seed_ranges["test"]["seed_start"]
    print(
        "Matched closed-loop evaluation: python -m autonomous_driving.evaluate "
        f"--agent both --episodes {args.test_episodes} --seed-start {test_start}",
        flush=True,
    )
    if args.dry_run:
        return
    torch.set_num_threads(1)
    teacher = load_teacher()
    env = make_env()
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "seed_ranges.json").write_text(json.dumps(seed_ranges, indent=2) + "\n")
        for name, start, count in splits:
            data = collect(env, teacher, start, count)
            out = args.output / f"{name}.npz"
            np.savez_compressed(out, **data)
            print(f"{name}: {len(data['y'])} decisions from {count} episodes -> {out}", flush=True)
            print("  action counts:", np.bincount(data["y"], minlength=5).tolist(), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
