"""Synthetic sets in the CIFAR-100 binary format, like the short GPU check of the grader.

Every class gets a random 4x4 RGB template, upscaled to 32x32; a sample is its class template
plus Gaussian pixel noise, shifted by up to `--shift` pixels. Labels are drawn uniformly from
the first `--classes` classes.

    python3 tests/make_synth.py --out results/synth [--train 2000] [--test 1000] [--seed 2026]
"""

import argparse
from pathlib import Path

import numpy as np

SIDE = 32
TEMPLATE = 4


def make_set(templates: np.ndarray, count: int, noise: float, shift: int, rng) -> bytes:
    classes = templates.shape[0]
    labels = rng.integers(0, classes, count)
    images = templates[labels].astype(np.float32)
    images += rng.normal(0.0, noise, images.shape)
    for i in range(count):
        dy, dx = rng.integers(-shift, shift + 1, 2)
        images[i] = np.roll(images[i], (dy, dx), axis=(1, 2))
    pixels = np.clip(images, 0, 255).astype(np.uint8).reshape(count, -1)
    records = np.zeros((count, 2 + pixels.shape[1]), dtype=np.uint8)
    records[:, 0] = labels % 20
    records[:, 1] = labels
    records[:, 2:] = pixels
    return records.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--classes", type=int, default=100)
    parser.add_argument("--noise", type=float, default=40.0)
    parser.add_argument("--shift", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    small = rng.uniform(0, 255, (args.classes, 3, TEMPLATE, TEMPLATE))
    templates = small.repeat(SIDE // TEMPLATE, axis=2).repeat(SIDE // TEMPLATE, axis=3)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.bin").write_bytes(
        make_set(templates, args.train, args.noise, args.shift, rng)
    )
    (args.out / "test.bin").write_bytes(make_set(templates, args.test, args.noise, args.shift, rng))
    print(f"wrote {args.out}: train={args.train} test={args.test} classes={args.classes}")


if __name__ == "__main__":
    main()
