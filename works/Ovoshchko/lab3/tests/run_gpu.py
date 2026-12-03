#!/usr/bin/env python3
"""Build and run Lab 3 checks, timings, and Nsight Compute profiles."""

import argparse
import csv
import fcntl
import re
import shlex
import shutil
import subprocess
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
KERNELS = {
    "global": "SobelGlobalKernel",
    "shared": "SobelSharedKernel",
    "packed-shuffle": "SobelPackedShuffleKernel",
}
CHECK_SIZES = ("127x17", "128x17", "129x17", "641x479")
BLOCKS = ("8x8", "16x16", "32x8")
PROFILE_BLOCKS = ("8x8", "32x8")
SECTIONS = (
    "SpeedOfLight",
    "ComputeWorkloadAnalysis",
    "InstructionStats",
    "LaunchStats",
    "Occupancy",
    "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Tables",
    "SchedulerStats",
    "WarpStateStats",
    "SourceCounters",
)
TIMING_ROW = re.compile(r"\s+(\S+) \| (\d+x\d+) \| (\d+\.\d+) ms")
PNG_ROW = re.compile(r"PNG (.+) (\d+x\d+)")


def capture(path, command, *, append=False):
    args = [str(arg) for arg in command]
    with path.open("a" if append else "w", encoding="utf-8") as log:
        print(f"$ {shlex.join(args)}", file=log, flush=True)
        try:
            status = subprocess.run(
                args, cwd=LAB, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        except OSError as error:
            print(error, file=log)
            status = 127
        print(f"Exit: {status}", file=log)
    return status


def step(report, steps, label, file, command):
    status = capture(report / file, command)
    steps.append((label, "PASS" if status == 0 else f"FAIL ({status})", file))
    return status == 0


def clear_previous_reports(report):
    files = ["configure.log", "build.log", "environment.log", "summary.md", "timings.csv"]
    for mode in KERNELS:
        files.extend(
            (f"check-{mode}.log", f"png-{mode}.log", f"check-png-{mode}.log",
             f"timing-{mode}.log", f"edges-{mode}.png")
        )
        for block in PROFILE_BLOCKS:
            for prefix in (f"profile-{mode}-{block}", f"profile-{mode}-1920x1080-{block}"):
                files.extend((f"{prefix}.log", f"{prefix}.ncu-rep"))
    for name in files:
        (report / name).unlink(missing_ok=True)


def read_timings(path, mode):
    timings = {}
    image = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := PNG_ROW.fullmatch(line):
            image = (match[1], match[2])
        elif image and (match := TIMING_ROW.fullmatch(line)) and match[1] == mode:
            timings[(mode, *image, match[2])] = float(match[3])
    return timings


def collect_mode(report, steps, build, mode, ncu, input_png, benchmark_images):
    benchmark = build / "benchmark"
    output_png = report / f"edges-{mode}.png"
    mode_args = (benchmark, "--mode", mode)
    check_blocks = (*BLOCKS, "7x8", "33x3", "64x4") if mode == "packed-shuffle" else BLOCKS
    check_sizes = (*CHECK_SIZES, "30x17", "31x17", "61x18") if mode == "packed-shuffle" else CHECK_SIZES
    block_args = tuple(arg for block in check_blocks for arg in ("--block", block))
    png_args = tuple(arg for path in benchmark_images for arg in ("--input", path))

    checked = step(
        report, steps, f"{mode}: synthetic and data PNG checks", f"check-{mode}.log",
        (*mode_args, "--check", *block_args, *check_sizes, *png_args),
    )
    rendered = step(
        report, steps, f"{mode}: PNG run", f"png-{mode}.log",
        (build / "submission", "--mode", mode, "--input", input_png, "--output", output_png),
    )
    photo = rendered and step(
        report, steps, f"{mode}: PNG check", f"check-png-{mode}.log",
        (benchmark, "--check-output", input_png, output_png),
    )
    if not (checked and photo):
        steps.append((f"{mode}: timings and profiles", "SKIP (correctness)", ""))
        return {}

    timing_log = f"timing-{mode}.log"
    timings = {}
    if step(report, steps, f"{mode}: timings", timing_log, (*mode_args, *png_args)):
        timings = read_timings(report / timing_log, mode)
        expected = {(path.name, block) for path in benchmark_images for block in BLOCKS}
        actual = {(image, block) for _, image, _, block in timings}
        if actual != expected or len(timings) != len(expected):
            steps.append((f"{mode}: timing rows", "FAIL (incomplete)", timing_log))
            timings = {}
    if not ncu:
        steps.append((f"{mode}: Nsight Compute", "FAIL (ncu unavailable)", "environment.log"))
        return timings

    sections = [flag for section in SECTIONS for flag in ("--section", section)]
    for block in PROFILE_BLOCKS:
        prefix = report / f"profile-{mode}-{block}"
        profile = prefix.with_suffix(".ncu-rep")
        command = (
            ncu, "--kernel-name-base", "function", "--kernel-name", KERNELS[mode],
            "--launch-skip", "5", "--launch-count", "1", "--import-source", "yes",
            *sections, "--page", "details", "--print-details", "all", "--export", profile,
            *mode_args, "--block", block, "--input", input_png,
        )
        log = prefix.with_suffix(".log").name
        if step(report, steps, f"{mode}: profile {block}", log, command):
            if not profile.is_file() or profile.stat().st_size == 0:
                steps.append((f"{mode}: profile file {block}", "FAIL (missing .ncu-rep)", log))
    return timings


def write_summary(report, steps, timings, baseline):
    columns = (
        "mode", "image", "resolution", "block", "kernel_ms", "speedup_vs_global",
        "speedup_vs_baseline",
    )
    lines = ["# Lab 3 GPU report", "", "| Step | Result | Log |", "| --- | --- | --- |"]
    for label, status, log in steps:
        link = f"[{log}]({log})" if log else "—"
        lines.append(f"| {label} | {status} | {link} |")

    lines += [
        "", "## Artifacts", "", "- [Environment](environment.log)", "- [Timings CSV](timings.csv)",
    ]
    for pattern in ("edges-*.png", "*.ncu-rep"):
        lines += [f"- [{path.name}]({path.name})" for path in sorted(report.glob(pattern))]
    lines += [
        "", "## Timings", "",
        "Timings use CUDA events for the Sobel kernel. Each ratio compares",
        "the same image and block. The baseline ratio uses the same mode.", "",
        "| Mode | Image | Resolution | Block | Kernel, ms | vs. global | vs. baseline |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    with (report / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for (mode, image, shape, block), elapsed in timings.items():
            global_time = timings.get(("global", image, shape, block))
            before = baseline.get((mode, image, shape, block))
            vs_global = (
                f"{global_time / elapsed:.3f}"
                if global_time is not None and elapsed > 0 else ""
            )
            vs_before = f"{before / elapsed:.3f}" if before is not None and elapsed > 0 else ""
            row = (mode, image, shape, block, f"{elapsed:.5f}", vs_global, vs_before)
            writer.writerow(row)
            lines.append("| " + " | ".join(cell or "—" for cell in row) + " |")
    (report / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gpu(build, args, parser):
    baseline = {}
    if args.baseline:
        try:
            with (args.baseline / "timings.csv").open(newline="", encoding="utf-8") as stream:
                baseline = {
                    (row["mode"], row["image"], row["resolution"], row["block"]): float(
                        row["kernel_ms"]
                    )
                    for row in csv.DictReader(stream)
                }
        except KeyError:
            parser.error("Baseline must be a PNG run with the current timings.csv columns")
        except (OSError, ValueError) as error:
            parser.error(f"Cannot read baseline timings: {error}")
        if not baseline:
            parser.error("Baseline has no timing rows")

    benchmark_images = sorted(path for path in (LAB / "data").glob("*.png") if path.is_file())
    if not benchmark_images:
        parser.error("No PNG files in data/")

    report = build / "reports"
    report.mkdir(exist_ok=True)
    clear_previous_reports(report)
    print(f"Reports: {report}", flush=True)

    ncu = shutil.which("ncu")
    with (report / "environment.log").open("w", encoding="utf-8") as stream:
        print(f"CUDA architecture: {args.arch}", file=stream)
        print(f"Integration and profile PNG: {args.input}", file=stream)
        for path in benchmark_images:
            print(f"Benchmark PNG: {path}", file=stream)
        if args.baseline:
            print(f"Baseline: {args.baseline.resolve()}", file=stream)
    for command in (
        ("nvidia-smi",), ("nvcc", "--version"), ("ncu", "--version"),
        ("cmake", "--version"), ("c++", "--version"),
        ("git", "rev-parse", "HEAD"), ("git", "status", "--short", "--", "."),
    ):
        capture(report / "environment.log", command, append=True)

    steps = []
    timings = {}
    if step(
        report, steps, "Configure", "configure.log",
        ("cmake", "-S", LAB, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}"),
    ) and step(
        report, steps, "Build", "build.log",
        ("cmake", "--build", build, "--target", "submission", "benchmark", "--parallel"),
    ):
        for mode in dict.fromkeys(args.mode or KERNELS):
            timings.update(
                collect_mode(report, steps, build, mode, ncu, args.input, benchmark_images)
            )

    write_summary(report, steps, timings, baseline)
    print(f"Summary: {report / 'summary.md'}")
    return int(any(status.startswith("FAIL") for _, status, _ in steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="75", help="CMake CUDA architecture (default: 75)")
    parser.add_argument("--mode", action="append", choices=KERNELS, help="repeat to select modes")
    parser.add_argument("--baseline", type=Path, help="saved report directory with timings.csv")
    parser.add_argument(
        "--input", type=Path, default=LAB / "data" / "imba_ava_rgb.png",
        help="PNG for integration and profiling (default: data/imba_ava_rgb.png)",
    )
    args = parser.parse_args()
    args.input = args.input.expanduser().resolve()
    if not args.input.is_file():
        parser.error(f"Input PNG not found: {args.input}")
    build = LAB / "build"
    build.mkdir(exist_ok=True)
    with (build / ".gpu-report.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another Lab 3 GPU run is in progress.\n")
        return run_gpu(build, args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
