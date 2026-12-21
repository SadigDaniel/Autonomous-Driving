"""Collect clean observations, greedy teacher labels and Q-values by episode."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .env import ROOT, flatten, make_env
from .teacher import load_teacher, teacher_decision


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
    args = parser.parse_args()
    # Non-overlapping seed intervals for train, validation and the published evaluation range.
    splits = [("train", 1000, args.train_episodes, 10000), ("val", 10000, args.val_episodes, 100000), ("test", 100000, args.test_episodes, None)]
    for name, start, count, end in splits:
        if count <= 0 or (end is not None and start + count > end):
            parser.error(f"Invalid {name} episode count; seed intervals must remain disjoint.")
    torch.set_num_threads(1)
    teacher = load_teacher()
    env = make_env()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for name, start, count, _ in splits:
            data = collect(env, teacher, start, count)
            out = args.output / f"{name}.npz"
            np.savez_compressed(out, **data)
            print(f"{name}: {len(data['y'])} decisions from {count} episodes -> {out}", flush=True)
            print("  action counts:", np.bincount(data["y"], minlength=5).tolist(), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
