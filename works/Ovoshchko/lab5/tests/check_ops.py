#!/usr/bin/env python3
import subprocess
import sys


def read_cases(text):
    case = None
    for line in text.splitlines():
        if not line.strip():
            continue
        key, *values = line.split()
        if key == "case":
            if case is not None:
                yield case
            case = {"spec": values}
        else:
            case[key] = [float(value) for value in values]
    if case is not None:
        yield case


def finite_difference(torch, objective, inputs, gradients):
    step = 1e-4
    for tensor, gradient in zip(inputs, gradients, strict=True):
        flat = tensor.flatten()
        for i in sorted({0, flat.numel() // 2, flat.numel() - 1}):
            old = flat[i].item()
            flat[i] = old + step
            plus = objective().item()
            flat[i] = old - step
            minus = objective().item()
            flat[i] = old
            expected = (plus - minus) / (2 * step)
            torch.testing.assert_close(
                gradient.flatten()[i].double(),
                torch.tensor(expected, dtype=torch.float64),
                rtol=2e-3,
                atol=3e-5,
            )


def check_layernorm(torch, case, rows, features, epsilon):
    functional = torch.nn.functional
    x = torch.tensor(case["input"]).reshape(rows, features).requires_grad_()
    gamma = torch.tensor(case["gamma"], requires_grad=True)
    beta = torch.tensor(case["beta"], requires_grad=True)
    dy = torch.tensor(case["dy"]).reshape_as(x)
    actual = functional.layer_norm(x, (features,), gamma, beta, epsilon)
    actual.backward(dy)
    torch.testing.assert_close(
        torch.tensor(case["output"]).reshape_as(actual), actual, rtol=2e-5, atol=3e-6
    )
    torch.testing.assert_close(torch.tensor(case["mean"]), x.detach().mean(dim=1))
    expected_inv = (x.detach().var(dim=1, unbiased=False) + epsilon).rsqrt()
    torch.testing.assert_close(
        torch.tensor(case["inverse_stddev"]), expected_inv, rtol=2e-5, atol=3e-6
    )
    gradients = []
    for key, reference in (("dx", x.grad), ("dgamma", gamma.grad), ("dbeta", beta.grad)):
        converted = torch.tensor(case[key]).reshape_as(reference)
        torch.testing.assert_close(converted, reference, rtol=2e-4, atol=3e-5)
        gradients.append(converted)
    if features <= 8:
        xd, gd, bd = (tensor.detach().double() for tensor in (x, gamma, beta))
        finite_difference(
            torch,
            lambda: (functional.layer_norm(xd, (features,), gd, bd, epsilon) * dy).sum(),
            (xd, gd, bd),
            gradients,
        )


def check_softmax(torch, case, rows, features):
    functional = torch.nn.functional
    logits = torch.tensor(case["logits"]).reshape(rows, features).requires_grad_()
    labels = torch.tensor(case["labels"], dtype=torch.long)
    loss = functional.cross_entropy(logits, labels)
    loss.backward()
    probabilities = torch.tensor(case["probabilities"]).reshape_as(logits)
    torch.testing.assert_close(probabilities, logits.detach().softmax(dim=1))
    torch.testing.assert_close(torch.tensor(case["loss"][0]), loss)
    dx = torch.tensor(case["dx"]).reshape_as(logits)
    torch.testing.assert_close(dx, logits.grad)
    if rows <= 3:
        xd = logits.detach().double()
        finite_difference(torch, lambda: functional.cross_entropy(xd, labels), (xd,), (dx,))


def main():
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        print("PyTorch is required for the CUDA operator reference checks.")
        return 77

    text = subprocess.run([sys.argv[1]], capture_output=True, text=True, check=True).stdout
    cases = list(read_cases(text))
    assert {case["spec"][0] for case in cases} == {"layernorm", "softmax"}
    for case in cases:
        name, rows, features, *extras = case["spec"]
        rows, features = int(rows), int(features)
        if name == "layernorm":
            check_layernorm(torch, case, rows, features, float(extras[0]))
        else:
            check_softmax(torch, case, rows, features)
        forward, backward = case["timing"]
        print(
            f"{name} {rows}x{features}: match, forward_ms={forward:.6f} backward_ms={backward:.6f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
