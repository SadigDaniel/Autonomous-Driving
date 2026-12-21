"""Frozen, published 3M-step DQN teacher."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN

from .env import ROOT, OBS_SHAPE, ACTION_NAMES

TEACHER_PATH = ROOT / "checkpoints" / "teacher" / "dqn_seed0.zip"
TEACHER_SHA256 = "190e993bdae69c288b6ca5a005607562fb1cc0fb8c86b3d3a62295686d82818e"


def load_teacher(path=TEACHER_PATH, device="cpu"):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != TEACHER_SHA256:
        raise ValueError("Teacher checkpoint does not match the pinned upstream file.")
    teacher = DQN.load(path, device=device)
    if teacher.observation_space.shape != OBS_SHAPE or teacher.action_space.n != len(ACTION_NAMES):
        raise ValueError("Unexpected teacher input/output shape.")
    teacher.policy.set_training_mode(False)
    teacher.policy.requires_grad_(False)
    return teacher


@torch.inference_mode()
def teacher_decision(teacher, obs):
    tensor, _ = teacher.policy.obs_to_tensor(obs)
    q = teacher.policy.q_net(tensor).cpu().numpy()[0].astype(np.float32)
    return int(q.argmax()), q
