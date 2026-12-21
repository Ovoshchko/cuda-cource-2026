"""Splits the official CIFAR-100 train.bin into a training part and a validation part.

    python3 tests/split_cifar.py <cifar-100-binary/train.bin> <out_dir> [--val 5000] [--seed 2026]

A fixed NumPy permutation picks the validation images; both files keep the original records
(coarse and fine labels, pixels) in their original order. The official test.bin stays
untouched for the final evaluation.
"""

import argparse
from pathlib import Path

import numpy as np

RECORD = 3074


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--val", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    records = np.fromfile(args.train, dtype=np.uint8).reshape(-1, RECORD)
    labels = records[:, 1]
    order = np.random.default_rng(args.seed).permutation(len(labels))
    val, train = np.sort(order[: args.val]), np.sort(order[args.val :])
    assert not set(val) & set(train)
    args.out.mkdir(parents=True, exist_ok=True)
    records[train].tofile(args.out / "train_split.bin")
    records[val].tofile(args.out / "val.bin")
    counts = np.bincount(labels[val], minlength=100)
    print(f"train={len(train)} val={len(val)} val per class {counts.min()}..{counts.max()}")


if __name__ == "__main__":
    main()
