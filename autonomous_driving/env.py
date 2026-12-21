from pathlib import Path

import gymnasium as gym
import highway_env  # registers environments
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
INPUT_SIZE = 25
OBS_SHAPE = (5, 5)
ACTION_NAMES = ("LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER")


def load_config(name):
    with (ROOT / "configs" / name).open() as handle:
        return yaml.safe_load(handle)


def make_env(render_mode=None):
    spec = load_config("env.yaml")
    env = gym.make(spec["id"], config=spec["config"], render_mode=render_mode)
    if env.observation_space.shape != OBS_SHAPE or env.action_space.n != len(ACTION_NAMES):
        env.close()
        raise ValueError("Observation or action space does not match the teacher.")
    if tuple(env.unwrapped.action_type.actions[i] for i in range(len(ACTION_NAMES))) != ACTION_NAMES:
        env.close()
        raise ValueError("Action mapping differs from the teacher.")
    return env


def flatten(obs):
    obs = np.asarray(obs, dtype=np.float32)
    if obs.shape != OBS_SHAPE:
        raise ValueError(f"Expected {OBS_SHAPE}, got {obs.shape}")
    return obs.reshape(INPUT_SIZE)
