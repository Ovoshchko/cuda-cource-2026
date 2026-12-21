import argparse
import re
import subprocess
import tempfile
from pathlib import Path


def get_time(output, label):
    match = re.search(rf"^{re.escape(label)}: ([0-9.]+) ms$", output, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"Cannot find timing for {label}")
    return float(match.group(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", help="Path to build/submission")
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument(
        "--size",
        action="append",
        metavar="WIDTHxHEIGHT",
        help="Image size; repeat for multiple sizes",
    )
    args = parser.parse_args()

    binary = str(Path(args.binary).resolve())
    generator = Path(__file__).with_name("generate_image.py")
    sizes = ((96, 64), (640, 480), (1920, 1080))
    if args.size:
        try:
            sizes = tuple(tuple(map(int, size.lower().split("x"))) for size in args.size)
            if any(len(size) != 2 or min(size) <= 0 for size in sizes):
                raise ValueError
        except ValueError:
            parser.error("--size must be WIDTHxHEIGHT with positive dimensions")
    blocks = (8, 16, 32)

    if args.repeat < 1:
        raise SystemExit("repeat must be positive")

    print("width,height,block,mode,kernel_ms,h2d_ms,d2h_ms")

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)

        for width, height in sizes:
            input_path = directory / f"input-{width}x{height}.png"
            subprocess.run(
                [
                    "python3",
                    str(generator),
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--seed",
                    "42",
                    "--output",
                    str(input_path),
                ],
                check=True,
            )

            for block in blocks:
                output_path = directory / f"output-{width}x{height}-{block}.png"
                result = subprocess.run(
                    [
                        binary,
                        "--input",
                        str(input_path),
                        "--output",
                        str(output_path),
                        "--mode",
                        "global",
                        "--block",
                        str(block),
                        "--repeat",
                        str(args.repeat),
                    ],
                    capture_output=True,
                    text=True,
                )
                if result.returncode != 0:
                    raise RuntimeError(result.stderr or result.stdout)

                labels = {
                    "global": "Global kernel",
                    "shared": "Shared kernel",
                    "shared_opt": "Shared optimized kernel",
                }
                h2d_ms = get_time(result.stdout, "H2D grayscale")
                d2h_ms = get_time(result.stdout, "D2H selected output")

                for mode, label in labels.items():
                    kernel_ms = get_time(result.stdout, label)
                    print(
                        f"{width},{height},{block},{mode},{kernel_ms:.4f},{h2d_ms:.4f},{d2h_ms:.4f}"
                    )


if __name__ == "__main__":
    main()
