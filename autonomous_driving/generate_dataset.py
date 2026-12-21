"""Collect clean observations, greedy teacher labels and Q-values by episode."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .env import ROOT, flatten, make_env
from .progress import DatasetProgress, duration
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


def collect(env, teacher, seed_start, episodes, progress=None):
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
            if progress is not None:
                progress.step()
        if progress is not None:
            progress.episode_done()
    return dict(x=np.stack(x), y=np.asarray(y, dtype=np.int64), q=np.stack(q), episode_seed=np.asarray(seeds, dtype=np.int64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-episodes", type=int, default=1000)
    parser.add_argument("--val-episodes", type=int, default=150)
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--log-every", type=int, default=25,
                        help="Report progress every N completed episodes (default: 25).")
    parser.add_argument("--log-seconds", type=float, default=10.0,
                        help="Also report after this many seconds, checked each simulation step (default: 10).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the seed ranges without collecting data or loading the teacher.")
    args = parser.parse_args()
    if args.log_every < 1 or not math.isfinite(args.log_seconds) or args.log_seconds <= 0:
        parser.error("--log-every and --log-seconds must be positive and finite")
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
    print("Loading the frozen DQN teacher...", flush=True)
    teacher = load_teacher()
    print("Initializing HighwayEnv...", flush=True)
    env = make_env()
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "seed_ranges.json").write_text(json.dumps(seed_ranges, indent=2) + "\n")
        progress = DatasetProgress(sum(count for _, _, count in splits), args.log_every, args.log_seconds)
        for name, start, count in splits:
            progress.start_split(name, count)
            data = collect(env, teacher, start, count, progress=progress)
            out = args.output / f"{name}.npz"
            print(f"Saving {name}: {len(data['y']):,} decisions -> {out} ...", flush=True)
            save_started = time.monotonic()
            np.savez_compressed(out, **data)
            print(f"Saved {name} in {duration(time.monotonic() - save_started)}", flush=True)
            print(f"{name}: {len(data['y'])} decisions from {count} episodes -> {out}", flush=True)
            print("  action counts:", np.bincount(data["y"], minlength=5).tolist(), flush=True)
        print(f"Dataset generation complete. Total elapsed: {duration(time.monotonic() - progress.started)}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
