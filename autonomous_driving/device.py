"""Explicit device selection and useful CUDA diagnostics for student runs."""
import torch


def resolve_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use --device auto, cpu, cuda, or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                f"CUDA requested but unavailable: PyTorch {torch.__version__}, "
                f"CUDA build={torch.version.cuda}. Install a CUDA-enabled PyTorch "
                "build compatible with your NVIDIA driver in this Python environment. "
                "See README.md for the RTX 2060 / driver 545.84 setup."
            )
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} does not exist")
        device = torch.device("cuda", index)
        try:
            torch.empty(1, device=device)  # Fail before loading the dataset on a broken CUDA install.
        except RuntimeError as error:
            raise ValueError(f"CUDA initialization failed: {error}") from error
    return device


def describe_device(device):
    details = f"PyTorch {torch.__version__} | CUDA build: {torch.version.cuda} | device: {device}"
    if device.type == "cuda":
        details += f" | {torch.cuda.get_device_name(device)}"
    else:
        details += " | pass --device cuda to require GPU execution"
    return details
