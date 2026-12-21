#!/usr/bin/env python3
import argparse
import pathlib
import re


def read_timings(path, stage, epoch):
    lines = []
    settings = {}
    total = {}
    for line in path.read_text().splitlines():
        if line.startswith("seed="):
            fields = re.split(r"\s+(?=\w+=)", line.strip())
            settings = dict(field.split("=", 1) for field in fields)
            settings.pop("staging", None)
        if line.startswith("training_stream_ms="):
            total = dict([line.split("=", 1)])
        kind, _, fields = line.partition(" ")
        if kind != stage:
            continue
        values = dict(field.split("=", 1) for field in fields.split())
        if epoch is None or values.get("epoch") == str(epoch):
            lines.append(values)
    if not lines:
        raise ValueError(f"No {stage} timing found in {path}")
    if stage == "train" and epoch is None:
        lines[-1].update(total)
    return settings, lines[-1]


def print_comparison(before, after):
    for key in ("epoch", "samples", "n", "repeats"):
        if before.get(key) != after.get(key):
            raise ValueError(f"Incompatible measurements: {key}")
    keys = [key for key in before if key.endswith("_ms") and key in after]
    if not keys:
        raise ValueError("No matching timing fields")
    for key in keys:
        previous, current = float(before[key]), float(after[key])
        speedup = f"{previous / current:.3f}x" if current else "n/a"
        print(f"{key} {previous:.6f} -> {current:.6f} ({speedup})")
    for key in ("loss", "accuracy"):
        if key in before and key in after:
            print(f"{key} {before[key]} -> {after[key]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=pathlib.Path)
    parser.add_argument("after", type=pathlib.Path)
    parser.add_argument(
        "--stage", choices=("train", "validation", "test", "benchmark"), default="train"
    )
    parser.add_argument("--epoch", type=int)
    args = parser.parse_args()
    before_settings, before = read_timings(args.before, args.stage, args.epoch)
    after_settings, after = read_timings(args.after, args.stage, args.epoch)
    if before_settings != after_settings:
        raise ValueError("Training settings differ between measurements")
    print_comparison(before, after)


if __name__ == "__main__":
    main()
