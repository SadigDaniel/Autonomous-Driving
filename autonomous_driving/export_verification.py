"""Export ONNX and teacher-label robustness properties for neural verifiers."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .env import ROOT, INPUT_SIZE, ACTION_NAMES
from .model import load_student


def bounds(x, eps):
    # Kinematic rows have five entries; don't perturb presence or empty rows.
    obs = x.reshape(5, 5)
    radii = np.broadcast_to(np.asarray([0.0, *eps], dtype=np.float32), obs.shape).copy()
    radii[obs[:, 0] == 0] = 0
    # Clip only the normalized continuous features, not presence indicators.
    lower = np.maximum(obs - radii, -1.0)
    upper = np.minimum(obs + radii, 1.0)
    return lower.flatten(), upper.flatten()


def vnnlib(lo, hi, label):
    lines = [f"(declare-const X_{i} Real)" for i in range(INPUT_SIZE)]
    lines += [f"(declare-const Y_{j} Real)" for j in range(len(ACTION_NAMES))]
    def real(v):
        s = format(float(abs(v)), ".16f").rstrip("0").rstrip(".") or "0"
        return f"(- {s})" if v < 0 else s
    for i, (lower, upper) in enumerate(zip(lo, hi)):
        lines += [f"(assert (>= X_{i} {real(lower)}))", f"(assert (<= X_{i} {real(upper)}))"]
    lines.append("(assert (or " + " ".join(f"(>= Y_{j} Y_{label})" for j in range(len(ACTION_NAMES)) if j != label) + "))")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student", type=Path, default=ROOT / "checkpoints" / "student" / "best.pt")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "test.npz")
    p.add_argument("--output", type=Path, default=ROOT / "verification" / "instances")
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--epsilon", type=float, nargs=4, metavar=("X", "Y", "VX", "VY"), default=[0.01] * 4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.num_samples <= 0 or any(e < 0 or not np.isfinite(e) for e in args.epsilon):
        p.error("Sample count must be positive and epsilon finite/nonnegative")
    model = load_student(args.student)
    with np.load(args.data, allow_pickle=False) as data:
        indices = np.random.default_rng(args.seed).choice(len(data["y"]), min(args.num_samples, len(data["y"])), replace=False)
        x, labels = data["x"][indices], data["y"][indices]
    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / "student.onnx"
    torch.onnx.export(model, torch.zeros(1, INPUT_SIZE), str(onnx_path), input_names=["observation"], output_names=["scores"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(onnx_path))
    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(torch.from_numpy(x)).numpy()
    actual = np.concatenate([ort_session.run(None, {"observation": row[None]})[0] for row in x])
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    if not np.array_equal(actual.argmax(1), expected.argmax(1)):
        raise ValueError("ONNX action decisions differ from PyTorch")
    lowers, uppers = [], []
    for i, (obs, label) in enumerate(zip(x, labels)):
        lo, hi = bounds(obs, args.epsilon)
        if np.any(lo > obs) or np.any(hi < obs):
            raise ValueError("Nominal observation outside bounds; check normalization")
        lowers.append(lo)
        uppers.append(hi)
        (args.output / f"sample_{i:05d}.vnnlib").write_text(vnnlib(lo, hi, int(label)))
    np.savez_compressed(args.output / "socp_inputs.npz", x=x, lower=np.stack(lowers), upper=np.stack(uppers), y=labels, dataset_indices=indices)
    print(f"Exported and checked ONNX + {len(x)} teacher-label properties in {args.output}")


if __name__ == "__main__":
    main()
