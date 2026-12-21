#!/usr/bin/env python3
import argparse
import collections
import pathlib
import random
import struct
import subprocess
import tempfile


def invoke(binary, *arguments, code=0, timeout=180):
    result = subprocess.run(
        [binary, *map(str, arguments)], capture_output=True, text=True, timeout=timeout
    )
    if result.returncode != code:
        raise AssertionError(
            f"{arguments}: expected exit {code}, got {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result.stdout


def write_checkpoint(path):
    path.write_bytes(b"LAB5CKP1" + struct.pack("=If", 1, 0.0))


def check_bad_data(binary, directory):
    train = directory / "train.bin"
    output = directory / "out.ckpt"
    for invalid in (
        b"",
        bytes(3073),
        bytes([20, 0]) + bytes(3072),
        bytes([0, 100]) + bytes(3072),
    ):
        train.write_bytes(invalid)
        for mode in ("train", "eval"):
            invoke(binary, "--mode", mode, "--input", train, "--output", output, code=2)
    train.write_bytes(bytes(3074))
    invoke(binary, "--mode", "train", "--input", train, "--output", train, code=1)
    invoke(
        binary,
        "--mode",
        "train",
        "--input",
        train,
        "--output",
        output,
        "--validation-count",
        1,
        code=2,
    )
    assert not output.exists()


def check_eval_paths(binary, directory):
    source = directory / "test.bin"
    weights = directory / "model.ckpt"
    output = directory / "predictions.txt"
    alias = directory / "alias.txt"
    source.write_bytes(bytes(3074))
    args = ("--input", source, "--output")
    invoke(binary, *args, output, code=2)
    for invalid in (b"", b"invalid", b"LAB5CKP1" + struct.pack("=If", 1, float("nan"))):
        weights.write_bytes(invalid)
        invoke(binary, *args, output, code=2)
    write_checkpoint(weights)
    for protected in (source, weights):
        initial = protected.read_bytes()
        invoke(binary, *args, protected, code=1)
        alias.symlink_to(protected)
        invoke(binary, *args, alias, code=1)
        invoke(binary, *args, output, "--errors-output", alias, code=1)
        alias.unlink()
        alias.hardlink_to(protected)
        invoke(binary, *args, alias, code=1)
        alias.unlink()
        assert protected.read_bytes() == initial
    invoke(binary, *args, output, "--errors-output", output, code=1)
    invoke(binary, *args, output, "--epochs", 1, code=2)
    invoke(binary, *args, output, "--staging", "invalid", code=2)
    assert not output.exists()


def write_examples(path, per_class, seed):
    rng = random.Random(seed)
    labels = [label for label in range(3) for _ in range(per_class)]
    rng.shuffle(labels)
    with path.open("wb") as stream:
        for label in labels:
            stream.write(bytes([0, label]))
            stream.write(
                bytes(
                    rng.randrange(200, 256) if channel == label else rng.randrange(0, 56)
                    for channel in range(3)
                    for _ in range(1024)
                )
            )
    return labels


def check_predictions(binary, source, labels, output, *, explicit=False):
    errors_file = output.with_suffix(".errors")
    args = ("--mode", "eval") if explicit else ()
    print(
        invoke(
            binary, *args, "--input", source, "--output", output, "--errors-output", errors_file
        ),
        end="",
    )
    lines = output.read_text().splitlines()
    assert all(value.isascii() and value.isdecimal() and len(value) <= 2 for value in lines)
    predicted = [int(value) for value in lines]
    assert len(predicted) == len(labels) and all(0 <= value < 100 for value in predicted)
    errors = [i for i, (pred, truth) in enumerate(zip(predicted, labels)) if pred != truth]
    assert [int(value) for value in errors_file.read_text().splitlines()] == errors
    return predicted, len(errors)


def check_model(binary, directory, epochs):
    train = directory / "train.bin"
    test = directory / "test.bin"
    weights = directory / "model.ckpt"
    train_labels = write_examples(train, per_class=12, seed=42)
    test_labels = write_examples(test, per_class=5, seed=43)
    print(
        invoke(
            binary,
            "--mode",
            "train",
            "--input",
            train,
            "--output",
            weights,
            "--epochs",
            epochs,
            "--batch-size",
            8,
            "--validation-count",
            0,
        ),
        end="",
    )
    initial = weights.read_bytes()
    assert initial and len(initial) <= 128 * 1024 * 1024
    _, train_errors = check_predictions(
        binary, train, train_labels, directory / "train_predictions.txt"
    )
    assert train_errors <= 0.05 * len(train_labels), f"tiny overfit: {train_errors} errors"
    predictions, test_errors = check_predictions(
        binary, test, test_labels, directory / "test_predictions.txt"
    )
    explicit, _ = check_predictions(
        binary, test, test_labels, directory / "explicit_predictions.txt", explicit=True
    )
    assert predictions == explicit
    relabeled = directory / "relabeled.bin"
    records = bytearray(test.read_bytes())
    changed_labels = [(label + 1) % 3 for label in test_labels]
    records[1::3074] = bytes(changed_labels)
    relabeled.write_bytes(records)
    changed, _ = check_predictions(
        binary, relabeled, changed_labels, directory / "relabeled_predictions.txt"
    )
    assert changed == predictions, "Test labels changed the predicted classes"
    frequency = collections.Counter(train_labels)
    majority = min(frequency, key=lambda label: (-frequency[label], label))
    baseline_errors = sum(label != majority for label in test_labels)
    assert 5 * test_errors <= baseline_errors, f"synthetic holdout: {test_errors} errors"
    assert weights.read_bytes() == initial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("--with-model", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    binary = args.binary.resolve()
    invoke(binary, "--help")
    invoke(binary, "--mode", "unknown", "--input", "a", "--output", "b", code=2)
    with tempfile.TemporaryDirectory() as temp:
        directory = pathlib.Path(temp)
        check_bad_data(binary, directory)
        check_eval_paths(binary, directory)
        if args.with_model:
            check_model(binary, directory, args.epochs)
    print("CLI checks passed.")


if __name__ == "__main__":
    main()
