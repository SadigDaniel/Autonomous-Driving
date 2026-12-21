"""Plain affine/ReLU network; raw action logits are verification outputs."""
import torch
from torch import nn

from .env import INPUT_SIZE, ACTION_NAMES, load_config


def build_student(hidden_sizes=None):
    widths = [INPUT_SIZE, *(hidden_sizes or load_config("student.yaml")["hidden_sizes"]), len(ACTION_NAMES)]
    layers = []
    for i, (width_in, width_out) in enumerate(zip(widths[:-1], widths[1:])):
        layers.append(nn.Linear(width_in, width_out))
        if i < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def load_student(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_student(checkpoint["hidden_sizes"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
