import argparse
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import correlate

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)


def make_images(directory):
    images = {
        "small-2x2": np.array([[0, 255], [255, 0]], dtype=np.uint8),
        "small-1x7": np.arange(7, dtype=np.uint8).reshape(1, 7),
        "small-7x1": np.arange(7, dtype=np.uint8).reshape(7, 1),
        "constant": np.full((19, 13), 100, dtype=np.uint8),
    }

    vertical = np.zeros((17, 31), dtype=np.uint8)
    vertical[:, 15:] = 255
    images["vertical-step"] = vertical

    horizontal = np.zeros((23, 15), dtype=np.uint8)
    horizontal[11:, :] = 255
    images["horizontal-step"] = horizontal

    rng = np.random.default_rng(42)
    images["random-29x37"] = rng.integers(0, 256, size=(29, 37), dtype=np.uint8)

    # Exercise packed-word alignment, every possible tail length and tile seams.
    for width, height in (
        (3, 3),
        (4, 9),
        (5, 7),
        (127, 9),
        (128, 33),
        (129, 35),
        (130, 17),
        (131, 3),
        (257, 65),
    ):
        images[f"packed-{width}x{height}"] = rng.integers(
            0, 256, size=(height, width), dtype=np.uint8
        )

    paths = {}
    for name, pixels in images.items():
        path = directory / f"{name}.png"
        Image.fromarray(pixels).save(path)
        paths[name] = path

    return paths


def grayscale_reference(input_path):
    rgb = np.asarray(Image.open(input_path).convert("RGB"), dtype=np.uint32)
    gray = (299 * rgb[:, :, 0] + 587 * rgb[:, :, 1] + 114 * rgb[:, :, 2] + 500) // 1000
    return gray.astype(np.uint8)


def reference(gray):
    source = gray.astype(np.float32)
    gx = correlate(source, SOBEL_X, mode="constant", cval=0.0)
    gy = correlate(source, SOBEL_Y, mode="constant", cval=0.0)
    magnitude = np.sqrt(gx * gx + gy * gy)
    result = np.floor(np.clip(magnitude, 0.0, 255.0) + 0.5).astype(np.uint8)

    result[0, :] = 0
    result[-1, :] = 0
    result[:, 0] = 0
    result[:, -1] = 0

    if result.shape[0] < 3 or result.shape[1] < 3:
        result.fill(0)

    return result


def assert_gray8_png(path):
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"{path}: output is not a PNG file")

    offset = 8
    bit_depth = None
    color_type = None
    has_transparency = False
    while offset + 12 <= len(data):
        chunk_length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_end = offset + 12 + chunk_length
        if chunk_end > len(data):
            raise RuntimeError(f"{path}: truncated PNG chunk")
        if chunk_type == b"IHDR":
            if chunk_length != 13:
                raise RuntimeError(f"{path}: invalid IHDR chunk")
            bit_depth = data[offset + 16]
            color_type = data[offset + 17]
        elif chunk_type == b"tRNS":
            has_transparency = True
        elif chunk_type == b"IEND":
            break
        offset = chunk_end

    if bit_depth != 8 or color_type != 0 or has_transparency:
        raise RuntimeError(
            f"{path}: expected 8-bit grayscale PNG without transparency; "
            f"got bit_depth={bit_depth}, color_type={color_type}, "
            f"tRNS={has_transparency}"
        )

    with Image.open(path) as image:
        if image.mode != "L":
            raise RuntimeError(f"{path}: expected Pillow mode L, got {image.mode}")


def run(binary, input_path, output_path, mode, block, gray_path=None):
    command = [
        binary,
        "--input",
        str(input_path),
        "--output",
        str(output_path),
    ]
    if mode is not None:
        command.extend(["--mode", mode])
    command.extend(["--block", str(block), "--repeat", "2"])

    if gray_path is not None:
        command.extend(["--gray-output", str(gray_path)])

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)

    assert_gray8_png(output_path)
    if gray_path is not None:
        assert_gray8_png(gray_path)
    return np.array(Image.open(output_path).convert("L"), dtype=np.uint8)


def compare(result, expected, name, mode, block):
    if result.shape != expected.shape:
        raise RuntimeError(
            f"{name}, mode={mode}, block={block}: "
            f"wrong shape {result.shape}, expected {expected.shape}"
        )

    errors = np.abs(result.astype(np.int16) - expected.astype(np.int16))
    mismatch_count = int(np.count_nonzero(errors))
    max_error = int(errors.max()) if errors.size else 0

    print(
        f"{name}, mode={mode}, block={block}: "
        f"max_error={max_error}, mismatched_pixels={mismatch_count}"
    )

    if mismatch_count != 0:
        raise RuntimeError(f"{name}: {mode} result differs from SciPy reference")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", help="Path to build/submission")
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        paths = make_images(directory)
        example = Path(__file__).resolve().parents[1] / "data" / "example.png"
        paths["color-example"] = example

        for name, input_path in paths.items():
            for block in (8, 16, 32):
                gray_path = directory / "gray.png"
                results = {}

                for mode in ("global", "shared", "shared_opt"):
                    output_path = directory / f"{mode}.png"
                    gray_output = gray_path if mode == "global" else None
                    results[mode] = run(binary, input_path, output_path, mode, block, gray_output)

                cli_output = directory / "cli.png"
                cli_result = run(binary, input_path, cli_output, None, block)

                gray = np.array(Image.open(gray_path).convert("L"), dtype=np.uint8)
                expected_gray = grayscale_reference(input_path)
                expected = reference(gray)

                compare(gray, expected_gray, name, "grayscale", block)
                for mode, result in results.items():
                    compare(result, expected, name, mode, block)
                    if mode != "global":
                        compare(result, results["global"], name, f"{mode}/global", block)
                compare(cli_result, expected, name, "cli", block)

    print("All Sobel tests passed.")


if __name__ == "__main__":
    main()
