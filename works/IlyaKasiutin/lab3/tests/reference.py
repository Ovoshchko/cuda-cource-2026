"""Эталон оператора Собеля на SciPy и сверка с submission."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import correlate2d

GX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.int32)
GY = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.int32)
BLOCKS = ("8x8", "16x16", "32x8", "32x16", "32x32")
MODES = ("global", "shared", "rows")
ROOT = Path(__file__).resolve().parents[1]


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.ascontiguousarray(image, dtype=np.uint8)
    red = image[..., 0].astype(np.int32)
    green = image[..., 1].astype(np.int32)
    blue = image[..., 2].astype(np.int32)
    gray = (299 * red + 587 * green + 114 * blue + 500) // 1000
    return np.ascontiguousarray(gray, dtype=np.uint8)


def sobel(gray: np.ndarray) -> np.ndarray:
    """Две корреляции SciPy, модуль и нулевая рамка."""
    height, width = gray.shape
    if height < 3 or width < 3:
        return np.zeros((height, width), np.uint8)
    src = gray.astype(np.int32)
    gx = correlate2d(src, GX, mode="same", boundary="fill", fillvalue=0)
    gy = correlate2d(src, GY, mode="same", boundary="fill", fillvalue=0)
    gx = gx.astype(np.int64)
    gy = gy.astype(np.int64)
    magnitude = np.floor(np.sqrt(gx * gx + gy * gy) + 0.5)
    out = np.clip(magnitude, 0, 255).astype(np.uint8)
    out[0, :] = 0
    out[-1, :] = 0
    out[:, 0] = 0
    out[:, -1] = 0
    return out


def lcg_gray(width: int, height: int) -> np.ndarray:
    """Тот же генератор, что --synthetic: state = state * 1664525 + 1013904223, seed 42."""
    state = np.uint32(42)
    flat = np.empty(width * height, np.uint8)
    step = np.uint32(1664525)
    inc = np.uint32(1013904223)
    for index in range(flat.size):
        state = np.uint32(state * step + inc)
        flat[index] = np.uint8(state >> np.uint32(24))
    return flat.reshape(height, width)


def save_image(path: Path, image: np.ndarray) -> None:
    Image.fromarray(image).save(path)


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as handle:
        return np.array(handle)


def run_filter(
    binary: Path, src: Path, dst: Path, mode: str, block: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(binary),
            "--input",
            str(src),
            "--output",
            str(dst),
            "--mode",
            mode,
            "--block",
            block,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def border_mask(shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if shape[0] == 0 or shape[1] == 0:
        return mask
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True
    return mask


class Report:
    def __init__(self) -> None:
        self.failed = 0
        self.passed = 0

    def add(self, ok: bool) -> None:
        if ok:
            self.passed += 1
        else:
            self.failed += 1

    def check(self, name: str, got: np.ndarray, ref: np.ndarray) -> None:
        diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
        max_abs = int(diff.max()) if diff.size else 0
        mismatches = int(np.count_nonzero(diff))
        over5 = int(np.count_nonzero(diff > 5))
        border = border_mask(ref.shape)
        border_bad = int(np.count_nonzero((diff != 0) & border))
        border_nonzero = int(np.count_nonzero(got[border])) if got.size else 0
        ok = max_abs == 0 and border_bad == 0 and border_nonzero == 0
        print(
            f"{name} tolerance=0 max_abs={max_abs} mismatches={mismatches} "
            f"over5={over5} border_mismatch={border_bad} "
            f"border_nonzero={border_nonzero}"
        )
        self.add(ok)


def check_image(
    report: Report,
    binary: Path,
    folder: Path,
    name: str,
    image: np.ndarray,
    modes: tuple[str, ...] = MODES,
    blocks: tuple[str, ...] = BLOCKS,
) -> None:
    src = folder / f"{name}.png"
    save_image(src, image)
    ref = sobel(to_gray(image))
    for mode in modes:
        for block in blocks:
            dst = folder / f"{name}-{mode}-{block}.png"
            proc = run_filter(binary, src, dst, mode, block)
            if proc.returncode != 0:
                print(f"{name} {mode} {block} exit={proc.returncode} {proc.stderr.strip()}")
                report.add(False)
                continue
            got = load_image(dst)
            report.check(f"{name} {mode} {block}", got, ref)


def check_synthetic(report: Report, binary: Path, folder: Path, width: int, height: int) -> None:
    ref = sobel(lcg_gray(width, height))
    for mode in MODES:
        dst = folder / f"syn-{width}x{height}-{mode}.png"
        proc = subprocess.run(
            [
                str(binary),
                "--synthetic",
                str(width),
                str(height),
                "--output",
                str(dst),
                "--mode",
                mode,
                "--block",
                "32x8",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"synthetic {width}x{height} {mode} exit={proc.returncode}")
            report.add(False)
            continue
        report.check(f"synthetic {width}x{height} {mode} 32x8", load_image(dst), ref)


def expect_code(report: Report, binary: Path, args: list[str], code: int) -> None:
    proc = subprocess.run([str(binary), *args], check=False, capture_output=True, text=True)
    ok = proc.returncode == code
    label = " ".join(args) if args else "(нет аргументов)"
    print(f"cli [{label}] exit={proc.returncode} expected={code}")
    report.add(ok)


def hand_cases(report: Report, binary: Path, folder: Path) -> None:
    sample = np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], np.uint8)
    sample_ref = sobel(sample)
    if sample_ref[1, 1] != 40 or np.any(sample_ref[0]) or np.any(sample_ref[:, 0]):
        print("scipy: пример задания не дал 40 в центре")
        report.add(False)
    else:
        print("scipy sample center=40 border=0")
        report.add(True)

    lecture = np.array(
        [[20, 20, 20, 50, 25], [20, 20, 20, 50, 50], [20, 20, 20, 50, 75]],
        np.uint8,
    )
    lecture_ref = sobel(lecture)
    if list(lecture_ref[1, 1:4]) != [0, 120, 130]:
        print("scipy: разбор лекции", lecture_ref[1])
        report.add(False)
    else:
        print("scipy lecture row=0,120,130")
        report.add(True)

    clamp = np.array([[0, 0, 255], [0, 0, 255], [0, 0, 255]], np.uint8)
    if sobel(clamp)[1, 1] != 255:
        print("scipy: скачок 0/255 не обрезался до 255")
        report.add(False)
    else:
        print("scipy clamp center=255")
        report.add(True)

    rounded = np.zeros((3, 3), np.uint8)
    rounded[0, 0] = 2
    if sobel(rounded)[1, 1] != 3:
        print("scipy: floor(sqrt(8)+0.5) не равно 3")
        report.add(False)
    else:
        print("scipy round center=3")
        report.add(True)

    check_image(report, binary, folder, "sample", sample)
    check_image(report, binary, folder, "lecture", lecture)
    check_image(report, binary, folder, "clamp", clamp)
    check_image(report, binary, folder, "round", rounded)
    constant = np.full((5, 7), 40, np.uint8)
    check_image(report, binary, folder, "constant-gray", constant)
    check_image(report, binary, folder, "constant-rgb", np.dstack([constant] * 3))
    check_image(report, binary, folder, "h1", np.zeros((1, 8), np.uint8), blocks=("16x16",))
    check_image(report, binary, folder, "w1", np.arange(8, dtype=np.uint8).reshape(8, 1))
    check_image(report, binary, folder, "h2", np.full((2, 5), 9, np.uint8), blocks=("8x8",))
    check_image(report, binary, folder, "w2", np.full((5, 2), 9, np.uint8), blocks=("32x16",))


def random_cases(report: Report, binary: Path, folder: Path) -> None:
    rng = np.random.default_rng(2026)
    shapes = [(17, 33), (35, 193), (65, 127), (13, 100), (3, 32), (32, 3)]
    for height, width in shapes:
        image = rng.integers(0, 256, (height, width), dtype=np.uint8)
        check_image(report, binary, folder, f"rand-{height}x{width}", image)
    rgb = rng.integers(0, 256, (19, 41, 3), dtype=np.uint8)
    check_image(report, binary, folder, "rand-rgb", rgb)
    gray = rng.integers(0, 256, (15, 18), dtype=np.uint8)
    check_image(report, binary, folder, "paired-gray", gray, blocks=("16x16", "32x8"))
    check_image(
        report,
        binary,
        folder,
        "paired-rgb",
        np.dstack([gray, gray, gray]),
        blocks=("16x16", "32x8"),
    )


def reject_cases(report: Report, binary: Path, folder: Path) -> None:
    expect_code(report, binary, ["--help"], 0)
    expect_code(report, binary, [], 2)
    expect_code(report, binary, ["--input", "missing.png", "--output", "out.png"], 2)
    expect_code(
        report,
        binary,
        ["--input", str(ROOT / "img" / "image.png"), "--output", "out.png", "--mode", "nope"],
        2,
    )
    expect_code(
        report,
        binary,
        ["--input", str(ROOT / "img" / "image.png"), "--output", "out.png", "--block", "7x7"],
        2,
    )
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., 3] = 255
    rgba_path = folder / "rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(rgba_path)
    expect_code(report, binary, ["--input", str(rgba_path), "--output", str(folder / "bad.png")], 2)
    palette = Image.fromarray(np.arange(16, dtype=np.uint8).reshape(4, 4), mode="L").convert("P")
    palette_path = folder / "palette.png"
    palette.save(palette_path)
    expect_code(
        report,
        binary,
        ["--input", str(palette_path), "--output", str(folder / "bad.png")],
        2,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Сверка Собеля с SciPy")
    parser.add_argument("--bin", type=Path, default=ROOT / "build" / "submission")
    parser.add_argument("--photo", type=Path, default=ROOT / "img" / "image.png")
    parser.add_argument("--skip-photo", action="store_true")
    args = parser.parse_args()
    report = Report()
    with tempfile.TemporaryDirectory(prefix="lab3-") as tmp:
        folder = Path(tmp)
        hand_cases(report, args.bin, folder)
        random_cases(report, args.bin, folder)
        check_synthetic(report, args.bin, folder, 17, 33)
        check_synthetic(report, args.bin, folder, 35, 193)
        check_synthetic(report, args.bin, folder, 64, 64)
        reject_cases(report, args.bin, folder)
        if not args.skip_photo:
            photo = load_image(args.photo)
            check_image(report, args.bin, folder, "photo", photo)
    print(f"passed={report.passed} failed={report.failed} tolerance=0 grader_tolerance=5")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
