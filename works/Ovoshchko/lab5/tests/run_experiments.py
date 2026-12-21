"""Run from the lab root on a CUDA host. All outputs go to build/experiments."""

import argparse
import csv
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from compare_timings import read_timings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "experiments"
PYTHON = sys.executable
GPU = ROOT / "build-gpu"
BASELINE = ROOT / "build-baseline"


def run(*command, log=None):
    command = list(map(str, command))
    print("+", *command, flush=True)
    if log is None:
        subprocess.run(command, check=True)
        return
    with (
        log.open("w") as output,
        subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process,
    ):
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def build(directory, reuse):
    run(
        "cmake",
        "-S",
        ".",
        "-B",
        directory,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=ON",
        f"-DLAB5_REUSE_WORKSPACE={reuse}",
    )
    run("cmake", "--build", directory, "--parallel", "4")
    run(
        "ctest",
        "--test-dir",
        directory,
        "--output-on-failure",
        log=OUT / f"{directory.name}-ctest.log",
    )
    run(
        PYTHON, "tests/check_ops.py", directory / "ops_check", log=OUT / f"{directory.name}-ops.log"
    )
    run(
        PYTHON,
        "tests/compare_model.py",
        directory / "model_check",
        "tests/reference.py",
        log=OUT / f"{directory.name}-model.log",
    )


def train_command(directory, data, checkpoint, epochs, batch=32, staging="pinned", lr=0.01):
    return [
        directory / "submission",
        "--mode",
        "train",
        "--input",
        data,
        "--output",
        checkpoint,
        "--epochs",
        epochs,
        "--batch-size",
        batch,
        "--seed",
        42,
        "--learning-rate",
        lr,
        "--staging",
        staging,
    ]


def sample_memory(command, log):
    # A container's PID namespace can differ from the host PID reported by NVML.
    def processes():
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        result = {}
        for row in csv.reader(output.splitlines(), skipinitialspace=True):
            if len(row) == 3 and row[1].isdigit() and row[2].isdigit():
                result[(row[0], int(row[1]))] = int(row[2])
        return result

    before = processes()
    peaks = {}
    with (
        log.open("w") as output,
        subprocess.Popen(
            list(map(str, command)), stdout=output, stderr=subprocess.STDOUT
        ) as process,
    ):
        while process.poll() is None:
            current = processes()
            for key in current.keys() - before.keys():
                peaks[key] = max(peaks.get(key, 0), current[key])
            try:
                process.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                continue
        if process.returncode:
            raise RuntimeError(f"Memory profiling failed. See {log}")
    matches = [key for key in peaks if key[1] == process.pid]
    if len(matches) == 1:
        key = matches[0]
        source = "pid"
    elif len(peaks) == 1:
        key = next(iter(peaks))
        source = "single_new_gpu_process"
    else:
        return "sampled_peak_mib=unknown reason=ambiguous_or_missing_process"
    return f"sampled_peak_mib={peaks[key]} gpu={key[0]} host_pid={key[1]} match={source}"


def timing_summary():
    stages = (
        "h2d_ms",
        "forward_ms",
        "loss_ms",
        "loss_backward_ms",
        "backward_ms",
        "update_ms",
        "d2h_ms",
        "prepare_cpu_ms",
    )
    variants = {"baseline": BASELINE, "optimized": GPU, "pageable": GPU}
    results = {}
    for name, directory in variants.items():
        path = OUT / f"{name}.log"
        # Epoch 1 warms up the libraries and the CUDA allocator.
        rows = [read_timings(path, "train", epoch)[1] for epoch in (2, 3, 4)]
        metrics = {
            key: statistics.median(float(row[key]) for row in rows)
            for key in rows[0]
            if key.endswith("_ms")
        }
        ops = (OUT / f"{directory.name}-ops.log").read_text().splitlines()
        line = next(line for line in ops if line.startswith("layernorm 32x512:"))
        metrics["layernorm_backward_ms"] = float(line.split("backward_ms=")[1])
        results[name] = metrics
    lines = []
    for name, metrics in results.items():
        slowest = max(stages, key=metrics.get)
        lines.append(f"{name} largest_stage={slowest} time_ms={metrics[slowest]:.6f}")
    for before, operation in (("baseline", "layernorm_backward_ms"), ("pageable", "h2d_ms")):
        for key in (operation, "backward_ms", "step_ms", "full_step_wall_ms"):
            old, new = results[before][key], results["optimized"][key]
            ratio = f"{old / new:.4f}" if new else "unavailable"
            lines.append(
                f"{before}->optimized {key} before={old:.6f} after={new:.6f} speedup={ratio}"
            )
    return lines


def quality_summary():
    lines = []
    for name in ("cuda", "pytorch"):
        train_log = OUT / f"{name}.log"
        test_log = OUT / "eval.log" if name == "cuda" else train_log
        selected = next(
            (
                int(line.split("=")[1])
                for line in train_log.read_text().splitlines()
                if line.startswith("checkpoint_epoch=")
            ),
            None,
        )
        for split in ("train", "validation", "test"):
            _, row = read_timings(
                test_log if split == "test" else train_log,
                split,
                selected if split == "validation" else None,
            )
            lines.append(
                f"{name} {split} epoch={row['epoch']} loss={row['loss']} accuracy={row['accuracy']}"
            )
            if split == "train":
                lines.append(f"{name} training_stream_ms={row['training_stream_ms']}")
    return lines


def profile(data, nsys):
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        subset = Path(temp) / "train.bin"
        checkpoint = Path(temp) / "profile.ckpt"
        with data.open("rb") as source:
            subset.write_bytes(source.read(4096 * 3074))
        for name, directory, staging in (
            ("baseline", BASELINE, "pinned"),
            ("optimized", GPU, "pinned"),
            ("pageable", GPU, "pageable"),
        ):
            run(
                *train_command(directory, subset, checkpoint, 4, staging=staging),
                log=OUT / f"{name}.log",
            )
        lines = timing_summary()
        if shutil.which("nvidia-smi"):
            for batch in (32, 64):
                command = train_command(GPU, subset, checkpoint, 2, batch=batch)
                memory = sample_memory(command, OUT / f"memory-{batch}.log")
                lines.append(f"batch_size={batch} {memory}")
        else:
            lines.append("sampled_peak_mib=unknown reason=nvidia-smi_unavailable")
        (OUT / "profile-summary.log").write_text("\n".join(lines) + "\n")
        print(*lines, sep="\n")
        if nsys:
            for name, directory in (("baseline", BASELINE), ("optimized", GPU)):
                run(
                    "nsys",
                    "profile",
                    "--trace=cuda,osrt",
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--cuda-memory-usage=true",
                    "--force-overwrite=true",
                    "-o",
                    OUT / name,
                    *train_command(directory, subset, checkpoint, 1),
                    log=OUT / f"{name}-nsys.log",
                )
                run(
                    "nsys",
                    "stats",
                    "--force-export=true",
                    "--report",
                    "cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum",
                    OUT / f"{name}.nsys-rep",
                    log=OUT / f"{name}-stats.log",
                )


def compare_optimizations(data):
    variants = {
        "control": [],
        "autotune": ["--autotune"],
        "gpu-preprocess": ["--gpu-preprocess"],
        "both": ["--autotune", "--gpu-preprocess"],
    }
    results = {}
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        command = train_command(GPU, data, Path(temp) / "model.ckpt", 4, batch=64, lr=0.005)
        command += ["--momentum", 0.9, "--weight-decay", 0.0005, "--augment"]
        for name, flags in variants.items():
            path = OUT / f"compare-{name}.log"
            run(*command, *flags, log=path)
            rows = [read_timings(path, "train", epoch)[1] for epoch in (2, 3, 4)]
            results[name] = statistics.median(float(row["full_step_wall_ms"]) for row in rows)
    for name, ms in results.items():
        print(f"{name} full_step_wall_ms={ms:.4f} speedup={results['control'] / ms:.3f}x")


def profile_pytorch(data, nsys):
    command = [
        PYTHON,
        "-u",
        "tests/train_reference.py",
        GPU / "model_check",
        data,
        OUT / "cuda.log",
        "--profile",
    ]
    run(*command, "events", log=OUT / "pytorch-profile.log")
    if nsys:
        run(
            "nsys",
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--force-overwrite=true",
            "-o",
            OUT / "pytorch",
            *command,
            "nsys",
            log=OUT / "pytorch-nsys.log",
        )
        run(
            "nsys",
            "stats",
            "--force-export=true",
            "--report",
            "cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum",
            OUT / "pytorch.nsys-rep",
            log=OUT / "pytorch-stats.log",
        )


def write_quality_summary():
    lines = quality_summary()
    (OUT / "quality-summary.log").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-optimizations", action="store_true")
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--gpu-preprocess", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument(
        "--profile-pytorch",
        action="store_true",
        help="Profile short training steps using the existing CUDA run settings",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Rebuild the quality summary from completed logs",
    )
    parser.add_argument("--data", type=Path, default=Path("data/cifar-100-binary"))
    parser.add_argument(
        "--quality-only",
        action="store_true",
        help="Run CUDA and PyTorch quality comparison with the existing GPU build",
    )
    parser.add_argument("--schedule", choices=("step", "cosine"), default="cosine")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--nsys", action="store_true", help="Also collect Nsight Systems traces")
    args = parser.parse_args()
    if args.summary_only:
        write_quality_summary()
        return
    data = args.data.resolve()
    os.chdir(ROOT)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.nsys and not shutil.which("nsys"):
        parser.error("nsys is missing, omit --nsys to use CUDA Events only")
    for name, count in (("train.bin", 50000), ("test.bin", 10000)):
        if not (data / name).is_file() or (data / name).stat().st_size != count * 3074:
            parser.error(f"Expected the complete CIFAR-100 binary file {data / name}")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.compare_optimizations:
        compare_optimizations(data / "train.bin")
        return
    if args.profile_pytorch:
        profile_pytorch(data, args.nsys)
        return
    if not args.quality_only:
        build(BASELINE, "OFF")
        build(GPU, "ON")
        run(
            PYTHON,
            "tests/check_cli.py",
            GPU / "submission",
            "--with-model",
            "--epochs",
            30,
            log=OUT / "overfit.log",
        )
        run(GPU / "scan_check", log=OUT / "scan.log")
        run(GPU / "model_check", "--benchmark", 32, 30, log=OUT / "benchmark.log")
        profile(data / "train.bin", args.nsys)
    command = train_command(
        GPU, data / "train.bin", OUT / "model.ckpt", args.epochs, batch=64, lr=0.005
    )
    command += ["--momentum", 0.9, "--weight-decay", 0.0005, "--augment"]
    if args.schedule == "cosine":
        command += ["--cosine-min-lr", 0.00005]
    elif args.epochs > 15:
        command += ["--lr-drop-after", 15, "--lr-after-drop", 0.0005]
    if args.autotune:
        command.append("--autotune")
    if args.gpu_preprocess:
        command.append("--gpu-preprocess")
    if args.prefetch:
        command.append("--prefetch")
    run(*command, log=OUT / "cuda.log")
    run(
        PYTHON,
        "-u",
        "tests/train_reference.py",
        GPU / "model_check",
        data,
        OUT / "cuda.log",
        log=OUT / "pytorch.log",
    )
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        evaluation = Path(temp)
        shutil.copyfile(OUT / "model.ckpt", evaluation / "model.ckpt")
        shutil.copyfile(data / "test.bin", evaluation / "test.bin")
        run(
            GPU / "submission",
            "--mode",
            "eval",
            "--batch-size",
            64,
            "--input",
            evaluation / "test.bin",
            "--output",
            OUT / "predictions.txt",
            "--errors-output",
            OUT / "errors.txt",
            *(["--gpu-preprocess"] if args.gpu_preprocess else []),
            log=OUT / "eval.log",
        )
    write_quality_summary()
    print(f"Results in {OUT}")


if __name__ == "__main__":
    main()
