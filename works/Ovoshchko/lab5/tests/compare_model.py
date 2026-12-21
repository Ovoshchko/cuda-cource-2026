#!/usr/bin/env python3
import argparse
import importlib.util
import pathlib
import struct
import subprocess
import tempfile

from check_ops import read_cases


def load_reference(path):
    spec = importlib.util.spec_from_file_location("lab5_reference", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import reference from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_weights(torch, checkpoint):
    data = checkpoint.read_bytes()
    if data[:8] != b"LAB5CKP1" or len(data) < 12:
        raise ValueError("Invalid snapshot checkpoint")
    (count,) = struct.unpack_from("=I", data, 8)
    if len(data) != 12 + count * 4:
        raise ValueError("Invalid snapshot parameter count")
    return torch.frombuffer(bytearray(data[12:]), dtype=torch.float32)


def compare(torch, reference, case, weights):
    _, rows, classes = case["spec"]
    rows, classes = int(rows), int(classes)
    images = torch.tensor(case["input"]).reshape(rows, 3, 32, 32)
    labels = torch.tensor(case["labels"], dtype=torch.long)
    model = reference.build_model(weights).cpu().eval()
    reference_layers = dict(model.named_modules())
    captures = {}

    def save(name):
        def hook(_module, _inputs, output):
            captures[name] = output.detach()

        return hook

    probes = {key.removeprefix("activation.") for key in case if key.startswith("activation.")}
    if not probes or probes - set(reference.ACTIVATIONS):
        raise ValueError("Reference ACTIVATIONS must map all snapshot probes to module names")
    hooks = [
        reference_layers[reference.ACTIVATIONS[name]].register_forward_hook(save(name))
        for name in sorted(probes)
    ]
    try:
        with torch.no_grad():
            logits = model(images)
    finally:
        for hook in hooks:
            hook.remove()

    loss = torch.nn.functional.cross_entropy(logits, labels)
    torch.testing.assert_close(
        torch.tensor(case["logits"]).reshape(rows, classes), logits, rtol=2e-3, atol=2e-4
    )
    torch.testing.assert_close(torch.tensor(case["loss"][0]), loss, rtol=2e-3, atol=2e-4)
    for name in sorted(probes):
        shape = [int(value) for value in case[f"shape.{name}"]]
        actual = torch.tensor(case[f"activation.{name}"]).reshape(shape)
        torch.testing.assert_close(actual, captures[name], rtol=2e-3, atol=2e-4)
        print(f"{name}: matches")
    print("Model logits and loss match.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("reference", type=pathlib.Path)
    args = parser.parse_args()
    import torch

    with tempfile.TemporaryDirectory() as temp:
        weights_path = pathlib.Path(temp) / "model.ckpt"
        result = subprocess.run(
            [args.binary.resolve(), "--snapshot", weights_path],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        (case,) = list(read_cases(result.stdout))
        compare(torch, load_reference(args.reference), case, read_weights(torch, weights_path))


if __name__ == "__main__":
    main()
