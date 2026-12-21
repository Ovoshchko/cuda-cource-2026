"""PyTorch copy of the Lab 5 network and readers of the CIFAR-100 and checkpoint files.

Used by check.py (float64 comparisons) and torch_train.py (reference training). The module
order matches ParamTensors() in src/kernels/cnn.cu, so state_dict() order is the flat
parameter layout of the checkpoint.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

# (in, out, kernel, pool) of conv1..conv5
CONV = [
    (3, 64, 3, True),
    (64, 192, 5, True),
    (192, 384, 3, False),
    (384, 256, 3, False),
    (256, 256, 3, True),
]
RECORD = 3074
IMAGE = 3072
CKPT_HEADER = 8 + 4 + 24


class AlexNetStyle(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for i, (cin, cout, k, _) in enumerate(CONV, start=1):
            setattr(self, f"conv{i}", nn.Conv2d(cin, cout, k, padding=k // 2))
        self.fc1 = nn.Linear(4096, 512)
        self.ln = nn.LayerNorm(512, eps=1e-5)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 100)

    def forward(
        self, x: torch.Tensor, keep: dict | None = None, masks: dict | None = None
    ) -> torch.Tensor:
        """keep collects activations. masks (0/1 tensors) replace the sign test of each ReLU
        ("conv1".."conv5", "relu1", "fc2") and the max choice of each pool ("pool1", ...)."""

        def relu(z: torch.Tensor, name: str) -> torch.Tensor:
            return torch.relu(z) if masks is None else z * masks[name]

        for i, (_, _, _, pool) in enumerate(CONV, start=1):
            x = relu(getattr(self, f"conv{i}")(x), f"conv{i}")
            if keep is not None and i == 1:
                keep["conv1"] = x
            if pool and masks is not None and f"pool{i}" in masks:
                x = nn.functional.avg_pool2d(x * masks[f"pool{i}"], 2) * 4
            elif pool:
                x = nn.functional.max_pool2d(x, 2)
        x = x.flatten(1)
        fc1 = self.fc1(x)
        norm = self.ln(fc1)
        if keep is not None:
            keep.update(flat=x, fc1=fc1, norm=norm)
        x = relu(self.fc2(relu(norm, "relu1")), "fc2")
        return self.fc3(x)


def load_flat(model: nn.Module, flat: np.ndarray) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(np.asarray(flat[offset : offset + n])).reshape(p.shape))
            offset += n
    assert offset == flat.size, (offset, flat.size)


def flat_params(model: nn.Module) -> np.ndarray:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu().numpy()


def flat_grads(model: nn.Module) -> np.ndarray:
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()]).cpu().numpy()


def read_cifar(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """uint8 images (N, 3, 32, 32) and fine labels (N,)."""
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, RECORD)
    return raw[:, 2:].reshape(-1, 3, 32, 32), raw[:, 1].astype(np.int64)


def write_cifar(path: Path, images: np.ndarray, labels: np.ndarray) -> None:
    records = np.zeros((len(labels), RECORD), dtype=np.uint8)
    records[:, 0] = labels % 20
    records[:, 1] = labels
    records[:, 2:] = images.reshape(len(labels), IMAGE)
    records.tofile(path)


def read_checkpoint(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel mean and std (0..255 units) and the flat parameters."""
    raw = Path(path).read_bytes()
    assert raw[:8] == b"LAB5CNN1"
    stats = np.frombuffer(raw[12:CKPT_HEADER], dtype=np.float32)
    return stats[:3], stats[3:], np.frombuffer(raw[CKPT_HEADER:], dtype=np.float32)


def normalize(images: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (images.astype(np.float32) - mean[None, :, None, None]) / std[None, :, None, None]
