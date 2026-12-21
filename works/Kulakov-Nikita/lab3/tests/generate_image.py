import argparse

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0:
        raise SystemExit("width and height must be positive")

    rng = np.random.default_rng(args.seed)
    x = np.linspace(0.0, 255.0, args.width, dtype=np.float32)
    y = np.linspace(0.0, 255.0, args.height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    noise = rng.integers(0, 32, size=(args.height, args.width), dtype=np.uint8)

    red = np.clip(xx + noise, 0, 255).astype(np.uint8)
    green = np.clip(yy + noise, 0, 255).astype(np.uint8)
    blue = ((xx // 32 + yy // 32) % 2 * 255).astype(np.uint8)
    image = np.stack([red, green, blue], axis=2)

    Image.fromarray(image).save(args.output)


if __name__ == "__main__":
    main()
