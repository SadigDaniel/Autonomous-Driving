"""Matched closed-loop evaluation of the teacher and/or student agent."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .env import ROOT, flatten, make_env
from .model import load_student
from .teacher import load_teacher, teacher_decision


def evaluate(policy, seeds, render=False):
    env = make_env(render_mode="human" if render else None)
    records = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            speeds = []
            done = False
            crashed = False
            while not done:
                action = policy(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total += float(reward)
                speeds.append(float(info["speed"]))
                crashed |= bool(info["crashed"])
            records.append(dict(seed=seed, crashed=int(crashed), reward=total, avg_speed=float(np.mean(speeds)), steps=len(speeds)))
    finally:
        env.close()
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", choices=["teacher", "student", "both"], default="both")
    p.add_argument("--student", type=Path, default=ROOT / "checkpoints" / "student" / "best.pt")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--render", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / "results")
    args = p.parse_args()
    if args.episodes <= 0:
        p.error("--episodes must be positive")
    torch.set_num_threads(1)
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    policies = {}
    if args.agent in ("teacher", "both"):
        teacher = load_teacher()
        policies["teacher"] = lambda obs: teacher_decision(teacher, obs)[0]
    if args.agent in ("student", "both"):
        student = load_student(args.student)
        @torch.inference_mode()
        def student_policy(obs):
            return int(student(torch.from_numpy(flatten(obs))[None]).argmax(1).item())
        policies["student"] = student_policy
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, policy in policies.items():
        records = evaluate(policy, seeds, args.render)
        summary[name] = dict(episodes=len(records), crash_rate=float(np.mean([r["crashed"] for r in records])), mean_reward=float(np.mean([r["reward"] for r in records])), avg_speed=float(np.mean([r["avg_speed"] for r in records])))
        print(name, json.dumps(summary[name]), flush=True)
        with (args.output / f"{name}_episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    (args.output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
