import subprocess
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "submission"
SEED = 2026


def run(input_path, output_path, *options, expected_code=0):
    result = subprocess.run(
        [BINARY, "--input", input_path, "--output", output_path, *options],
        text=True,
        capture_output=True,
    )
    if result.returncode != expected_code:
        raise RuntimeError(
            f"Expected code {expected_code}, got {result.returncode}: "
            f"{result.args}\n{result.stderr}"
        )


def read_output(path, rows, cols):
    tokens = path.read_text().split()
    if tokens[:2] != [str(rows), str(cols)] or len(tokens) != 2 + rows * cols:
        raise ValueError(f"Incorrect output shape or header in {path}")
    result = np.array(tokens[2:], dtype=np.float32).reshape(rows, cols)
    if not np.isfinite(result).all():
        raise ValueError("CUDA output contains a non-finite value")
    return result.astype(np.float64)


def write_input(path, a, b):
    m, k = a.shape
    n = b.shape[1]
    with path.open("w") as file:
        file.write(f"{m} {k} {n}\n")
        np.savetxt(file, a, fmt="%.9g")
        np.savetxt(file, b, fmt="%.9g")


def reference_and_bound(a, b, exact):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    reference = a64 @ b64
    if exact:
        return reference, np.zeros_like(reference)
    q = 2 * a.shape[1]
    u32, u64 = 2.0**-24, 2.0**-53
    gamma32 = q * u32 / (1 - q * u32)
    gamma64 = q * u64 / (1 - q * u64)
    magnitude = np.abs(a64) @ np.abs(b64)
    # Bound the FP64 computation of S and the error in the FP64 reference.
    magnitude_upper = np.nextafter(magnitude / (1 - gamma64), np.inf)
    return reference, np.nextafter((gamma32 + gamma64) * magnitude_upper, np.inf)


def check_example(output):
    source = ROOT / "data" / "example.txt"
    expected = (ROOT / "data" / "example-expected.txt").read_text()
    for label, options in (("naive", ("--mode", "naive")), ("tiled (default)", ())):
        run(source, output, *options)
        if output.read_text() != expected:
            raise ValueError(f"Example output differs in {label}")
        print(f"| 2x3x2, пример | {label} | 16 | 0 | точное |")


def check_case(work, output, shape, exact, rng):
    m, k, n = shape
    if exact:
        a = rng.integers(-4, 5, size=(m, k)).astype(np.float32)
        b = rng.integers(-4, 5, size=(k, n)).astype(np.float32)
    else:
        a = rng.uniform(-1, 1, size=(m, k)).astype(np.float32)
        b = rng.uniform(-1, 1, size=(k, n)).astype(np.float32)
    path = work / f"input-{m}x{k}x{n}.txt"
    write_input(path, a, b)
    reference, bound = reference_and_bound(a, b, exact)
    for mode, tile in product(("naive", "tiled"), (8, 16, 32)):
        run(path, output, "--mode", mode, "--tile", str(tile))
        error = np.abs(read_output(output, m, n) - reference)
        if np.any(error > bound):
            row, col = np.unravel_index(np.argmax(error > bound), error.shape)
            raise ValueError(
                f"{shape}, {mode}, tile {tile}, C[{row},{col}]: "
                f"error {error[row, col]} > {bound[row, col]}"
            )
        policy = "точное" if exact else "в допуске"
        print(f"| {m}x{k}x{n} | {mode} | {tile} | {error.max():.9g} | {policy} |")


def check_errors(work, output):
    bad = work / "bad.txt"
    for contents in (
        "0 1 1\n",
        "-1 1 1\n",
        "1 1 1\n2\n",
        "1 1 1\n2 3 4\n",
        "1 1 1\nNaN 2\n",
        "1 1 1\ninf 2\n",
    ):
        bad.write_text(contents)
        run(bad, output, expected_code=2)
    example = ROOT / "data" / "example.txt"
    run(example, output, "--mode", "bad", expected_code=2)
    run(example, output, "--tile", "12", expected_code=2)
    run(example, work / "missing-dir" / "output.txt", expected_code=1)
    subprocess.run([BINARY, "--help"], check=True, capture_output=True)
    print("\nНекорректный ввод и опции: код 2. Недоступный вывод: код 1. --help: код 0.")


def main():
    work = ROOT / "build" / "checks"
    work.mkdir(parents=True, exist_ok=True)
    output = work / "output.txt"
    print(f"NumPy {np.__version__}, seed={SEED}\n")
    print("| MxKxN | Режим | Блок | Максимальная абсолютная ошибка | Итог |")
    print("| --- | --- | --- | --- | --- |")
    check_example(output)
    rng = np.random.default_rng(SEED)
    check_case(work, output, (1, 1, 1), True, rng)
    check_case(work, output, (32, 32, 32), True, rng)
    check_case(work, output, (64, 64, 64), False, rng)
    check_case(work, output, (127, 65, 257), False, rng)
    check_errors(work, output)


if __name__ == "__main__":
    main()
