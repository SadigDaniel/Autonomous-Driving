"""Matched closed-loop evaluation of the teacher and/or student agent."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from .env import ROOT, flatten, make_env
from .model import load_student
from .device import describe_device, resolve_device


def evaluate(policy, seeds, render=False, video_dir=None, video_prefix="agent"):
    recording = video_dir is not None
    if recording and os.environ.get("SDL_VIDEODRIVER") == "dummy":
        raise RuntimeError(
            "HighwayEnv disables drawing with SDL_VIDEODRIVER=dummy. "
            "Unset it or use SDL_VIDEODRIVER=offscreen to record videos."
        )
    env = make_env(render_mode="rgb_array" if recording else ("human" if render else None))
    records = []
    try:
        if recording:
            from gymnasium.wrappers import RecordVideo

            # RGB-array mode can record without a display, or show a window
            # too if --render was requested. Only viewer settings change.
            env.unwrapped.configure({"offscreen_rendering": not render})
            env = RecordVideo(
                env,
                video_folder=str(video_dir),
                episode_trigger=lambda episode: True,
                name_prefix=video_prefix,
            )
            # Capture every internal physics frame, not just policy decisions.
            env.unwrapped.set_record_video_wrapper(env)
            # HighwayEnv's default video playback is accelerated; use the
            # simulation frequency to preserve simulated real-time playback.
            env.frames_per_sec = env.unwrapped.config["simulation_frequency"]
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
    p.add_argument("--render", action="store_true", help="Show a live simulation window.")
    p.add_argument("--record", "--save-video", action="store_true",
                   help="Save an MP4 video of every evaluated episode.")
    p.add_argument("--video-dir", type=Path,
                   help="Video output directory (implies --record; default: <output>/videos).")
    p.add_argument("--output", type=Path, default=ROOT / "results")
    p.add_argument("--device", default="auto", help="Student inference: auto, cpu, cuda, or cuda:N.")
    args = p.parse_args()
    if args.episodes <= 0:
        p.error("--episodes must be positive")
    torch.set_num_threads(1)
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    policies = {}
    if args.agent in ("teacher", "both"):
        from .teacher import load_teacher, teacher_decision

        teacher = load_teacher()
        policies["teacher"] = lambda obs: teacher_decision(teacher, obs)[0]
    if args.agent in ("student", "both"):
        try:
            device = resolve_device(args.device)
        except (ValueError, RuntimeError) as error:
            p.error(str(error))
        print(describe_device(device), flush=True)
        student = load_student(args.student, device=device)
        @torch.inference_mode()
        def student_policy(obs):
            x = torch.from_numpy(flatten(obs))[None].to(device)
            return int(student(x).argmax(1).item())
        policies["student"] = student_policy
    args.output.mkdir(parents=True, exist_ok=True)
    video_root = (args.video_dir or args.output / "videos") if args.record or args.video_dir else None
    summary = {}
    for name, policy in policies.items():
        video_dir = video_root / name if video_root is not None else None
        records = evaluate(
            policy, seeds, args.render, video_dir,
            video_prefix=f"{name}-seedstart-{args.seed_start}",
        )
        if video_dir is not None:
            print(f"{name} MP4 recordings saved in {video_dir.resolve()}", flush=True)
        summary[name] = dict(episodes=len(records), crash_rate=float(np.mean([r["crashed"] for r in records])), mean_reward=float(np.mean([r["reward"] for r in records])), avg_speed=float(np.mean([r["avg_speed"] for r in records])))
        print(name, json.dumps(summary[name]), flush=True)
        with (args.output / f"{name}_episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    (args.output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
