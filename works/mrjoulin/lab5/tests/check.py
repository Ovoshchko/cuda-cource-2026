"""End-to-end checks of Lab 5 against PyTorch, NumPy and Thrust references.

Run from the lab directory after building all targets:
    python3 tests/check.py [--build build]

Needs NumPy and PyTorch. Every check prints one line; the exit code is 1 if any check fails.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from reference import (
    CONV,
    AlexNetStyle,
    flat_grads,
    flat_params,
    load_flat,
    read_cifar,
    write_cifar,
)

LAB = Path(__file__).resolve().parent.parent
SEED = 2026
LR = 0.02
FAILURES = []


def report(name: str, ok: bool, details: str) -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {details}")
    if not ok:
        FAILURES.append(name)


def run(args, expect: int = 0) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if proc.returncode != expect:
        print(proc.stdout[-2000:], proc.stderr[-2000:], sep="\n")
    return proc


def smi(*query: str) -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout
    return [[v.strip() for v in line.split(",")] for line in out.strip().splitlines()]


def gpu_processes(uuid: str) -> dict:
    """Used memory (MiB) of every compute process on one GPU, by host PID."""
    rows = smi("--query-compute-apps=pid,used_memory,gpu_uuid")
    return {pid: int(mib) for pid, mib, gpu in rows if gpu == uuid and mib.isdigit()}


def measured(args) -> tuple[subprocess.CompletedProcess, int, float]:
    """Runs a command; returns (proc, peak MiB of the largest new process on our GPU, seconds).

    The GPUs are shared, so the growth of memory.used would also count other users; the
    container sees host PIDs only through nvidia-smi, hence "processes that were not there".
    """
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    uuid = next(u for i, u in smi("--query-gpu=index,uuid") if i == gpu)
    before = set(gpu_processes(uuid))
    peak = 0
    start = time.monotonic()
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen([str(a) for a in args], stdout=out, stderr=err, text=True)
        while proc.poll() is None:
            new = [mib for pid, mib in gpu_processes(uuid).items() if pid not in before]
            peak = max([peak, *new])
            time.sleep(0.1)
        wall = time.monotonic() - start
        out.seek(0)
        err.seek(0)
        done = subprocess.CompletedProcess(args, proc.returncode, out.read(), err.read())
    return done, peak, wall


def read_dump(path: Path) -> dict:
    raw = path.read_bytes()
    out, pos = {}, 0
    while pos < len(raw):
        name = raw[pos : pos + 32].rstrip(b"\0").decode()
        count = int(np.frombuffer(raw[pos + 32 : pos + 40], dtype=np.int64)[0])
        pos += 40
        out[name] = np.frombuffer(raw[pos : pos + 4 * count], dtype=np.float32).astype(np.float64)
        pos += 4 * count
    return out


def compare(name: str, ours: np.ndarray, ref, tol: float, relative: bool = False) -> None:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    err = float(np.max(np.abs(ours.reshape(-1) - ref))) if ref.size else 0.0
    if relative:
        scale = float(np.max(np.abs(ref))) or 1.0
        err /= scale
    kind = "max_rel_err" if relative else "max_abs_err"
    report(name, err <= tol, f"{kind}={err:.2e} (tol {tol:.0e})")


# ---------------------------------------------------------------------------
# Own operations: Scan, LayerNorm, softmax cross-entropy, gather
# ---------------------------------------------------------------------------


def check_scan(build: Path) -> None:
    proc = run([build / "scan_check"])
    lines = proc.stdout.strip().splitlines()
    report("scan and compaction vs Thrust", proc.returncode == 0, lines[-1] if lines else "")


def check_ops(build: Path, tmp: Path) -> None:
    path = tmp / "ops.bin"
    if run([build / "gradcheck", "ops", path, SEED]).returncode != 0:
        report("gradcheck ops", False, "tool failed")
        return
    d = read_dump(path)
    rows = d["ln_x"].size // d["ln_gamma"].size
    x = torch.tensor(d["ln_x"].reshape(rows, -1), requires_grad=True)
    ln = torch.nn.LayerNorm(x.shape[1], eps=1e-5).double()
    with torch.no_grad():
        ln.weight.copy_(torch.tensor(d["ln_gamma"]))
        ln.bias.copy_(torch.tensor(d["ln_beta"]))
    y = ln(x)
    y.backward(torch.tensor(d["ln_dy"].reshape(rows, -1)))
    compare("LayerNorm forward", d["ln_y"], y.detach().numpy(), 1e-5)
    compare("LayerNorm dx", d["ln_dx"], x.grad.numpy(), 1e-5)
    compare("LayerNorm dgamma", d["ln_dgamma"], ln.weight.grad.numpy(), 1e-5)
    compare("LayerNorm dbeta", d["ln_dbeta"], ln.bias.grad.numpy(), 1e-5)
    for part in ("dx", "dgamma", "dbeta"):
        compare(
            f"LayerNorm {part} vs finite differences", d[f"ln_fd_{part}"], d[f"ln_{part}"], 1e-3
        )

    classes = 100
    logits = torch.tensor(d["ce_logits"].reshape(-1, classes), requires_grad=True)
    labels = torch.tensor(d["ce_labels"], dtype=torch.int64)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    compare("softmax", d["ce_probs"], torch.softmax(logits, 1).detach().numpy(), 1e-5)
    compare("cross-entropy (row 0 shifted by +1000)", d["ce_loss"], [loss.item()], 1e-5)
    compare("cross-entropy dlogits", d["ce_dlogits"], logits.grad.numpy(), 1e-5)
    compare("dlogits vs finite differences", d["ce_fd_dlogits"], d["ce_dlogits"], 2e-3)


def check_gather(build: Path, tmp: Path) -> None:
    path = tmp / "gather.bin"
    if run([build / "gradcheck", "gather", path, SEED]).returncode != 0:
        report("gradcheck gather", False, "tool failed")
        return
    d = read_dump(path)
    images = d["images"].reshape(-1, 3, 32, 32).astype(np.float32)
    mean = np.array([129.3, 124.1, 112.4], dtype=np.float32)
    inv_std = (1.0 / np.array([68.2, 65.4, 70.4], dtype=np.float32)).astype(np.float32)
    norm = (images - mean[None, :, None, None]) * inv_std[None, :, None, None]
    expected = np.zeros_like(norm)
    for r, (sample, code) in enumerate(zip(d["order"].astype(int), d["aug"].astype(int))):
        img = norm[sample][:, :, ::-1] if code & 1 else norm[sample]
        dx, dy = ((code >> 1) & 15) - 4, ((code >> 5) & 15) - 4
        padded = np.pad(img, ((0, 0), (4, 4), (4, 4)))
        expected[r] = padded[:, 4 + dy : 36 + dy, 4 + dx : 36 + dx]
    compare("gather + flip + shift + normalize vs NumPy", d["x"], expected, 1e-6)
    same = np.array_equal(d["out_labels"], d["labels"][d["order"].astype(int)])
    report("gathered labels", same, "exact")


# ---------------------------------------------------------------------------
# Whole network against PyTorch float64
# ---------------------------------------------------------------------------


MASKED = ("conv1", "conv2", "conv3", "conv4", "conv5", "relu1", "fc2")


def check_net(build: Path, tmp: Path, n: int, algo: str = "auto", steps: int = 1) -> None:
    """Forward, loss, gradients and SGD steps against the same network in PyTorch float64.

    Our float32 pre-activations within ~1e-6 of 0 can land on the other side of the ReLU kink
    than float64 ones, and two nearly equal values in a pool window can swap places. Step 1 is
    therefore compared twice: with float64 decisions, and with the ReLU masks (y > 0) and pool
    choices of our own outputs, which removes that effect and nothing else.
    """
    path = tmp / f"net_{n}_{algo}.bin"
    if run([build / "gradcheck", "net", path, n, SEED, LR, algo]).returncode != 0:
        report(f"gradcheck net n={n}", False, "tool failed")
        return
    d = read_dump(path)
    x = torch.tensor(d["x"].reshape(n, 3, 32, 32))
    labels = torch.tensor(d["labels"], dtype=torch.int64)
    shapes = [(cout, side, side) for (_, cout, _, _), side in zip(CONV, (32, 16, 8, 8, 8))]
    shapes += [(512,), (256,)]

    def masks_of(step: int) -> dict:
        masks = {
            k: torch.tensor((d[f"step{step}_{k}"] > 0).astype(np.float64)).reshape(n, *shape)
            for k, shape in zip(MASKED, shapes)
        }
        for k, (_, cout, _, pool) in enumerate(CONV, start=1):
            if pool:
                y = d[f"step{step}_conv{k}"].reshape(n, *shapes[k - 1])
                masks[f"pool{k}"] = torch.tensor(pool_choice(y))
        return masks

    for masked in (False, True):
        model = AlexNetStyle().double()
        load_flat(model, d["params0"])
        opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
        for step in range(1, (1 if not masked else steps) + 1):
            tag = f"net n={n} {algo} step {step}" + (" (our masks)" if masked else "")
            keep = {}
            masks = masks_of(step)
            logits = model(x, keep, masks if masked else None)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            if not masked:
                compare_forward(tag, d, keep, logits)
                flips = sum(int(((keep_relu(model, x, k)) != masks[k]).sum()) for k in MASKED)
                print(f"    {tag}: {flips} ReLU decisions differ between float32 and float64")
                compare_grads(f"{tag} float64 signs", model, d["step1_grads"], 1.0)
                continue
            compare(f"{tag} loss", d[f"step{step}_loss"], [loss.item()], 1e-5)
            # Winograd (picked by the heuristics for n = 64) rounds more than implicit GEMM.
            tol = 2e-3 if algo == "auto" and n >= 32 else 1e-4
            compare_grads(tag, model, d[f"step{step}_grads"], tol)
            opt.step()
            compare(f"{tag} params after SGD", d[f"step{step}_params"], flat_params(model), 1e-5)


def pool_choice(y: np.ndarray) -> np.ndarray:
    """One-hot mask of the first maximum in every 2x2 window of our float32 output."""
    n, c, h, w = y.shape
    win = y.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(-1, 4)
    onehot = np.zeros_like(win)
    onehot[np.arange(len(win)), win.argmax(1)] = 1.0
    return onehot.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(y.shape)


def compare_forward(tag: str, d: dict, keep: dict, logits: torch.Tensor) -> None:
    for name in ("conv1", "flat", "fc1", "norm"):
        compare(f"{tag} {name}", d[f"step1_{name}"], keep[name].detach().numpy(), 1e-5, True)
    compare(f"{tag} logits", d["step1_logits"], logits.detach().numpy(), 1e-5, True)
    probs = torch.softmax(logits, 1).detach().numpy()
    compare(f"{tag} softmax", d["step1_probs"], probs, 1e-5)
    pred = logits.argmax(1).numpy()
    report(f"{tag} predictions", np.array_equal(d["step1_pred"], pred), "argmax equal")


def keep_relu(model: torch.nn.Module, x: torch.Tensor, name: str) -> torch.Tensor:
    """float64 ReLU mask of one layer, from the pre-activation sign."""
    out = {}

    def hook(_, __, z: torch.Tensor) -> None:
        out["z"] = z

    layer = model.ln if name == "relu1" else getattr(model, name)
    handle = layer.register_forward_hook(hook)
    with torch.no_grad():
        model(x)
    handle.remove()
    return (out["z"] > 0).double().reshape(x.shape[0], *out["z"].shape[1:])


def compare_grads(tag: str, model: torch.nn.Module, ours: np.ndarray, tol: float = 1e-4) -> None:
    """Error of every parameter tensor relative to its largest reference gradient."""
    ref = flat_grads(model)
    worst, worst_name, offset = 0.0, "", 0
    for name, p in model.named_parameters():
        part = slice(offset, offset + p.numel())
        scale = float(np.max(np.abs(ref[part]))) or 1.0
        err = float(np.max(np.abs(ours[part] - ref[part]))) / scale
        if err > worst:
            worst, worst_name = err, name
        offset += p.numel()
    report(
        f"{tag} gradients of all {offset} parameters",
        worst <= tol,
        f"worst max_rel_err={worst:.2e} in {worst_name} (tol {tol:.0e})",
    )


# ---------------------------------------------------------------------------
# Training and evaluation through the CLI
# ---------------------------------------------------------------------------


def train(build: Path, data: Path, ckpt: Path, *extra) -> subprocess.CompletedProcess:
    return run([build / "submission", "--mode", "train", "--input", data, "--output", ckpt, *extra])


def log_value(text: str, key: str) -> float:
    return float(text.split(f"{key}=")[-1].split()[0])


def check_default_run(build: Path, tmp: Path, name: str, *synth: str) -> None:
    """As the grader: train with no options, eval with and without --mode, limits."""
    work = tmp / name
    run([sys.executable, LAB / "tests" / "make_synth.py", "--out", work, *synth])
    proc, mib, wall = measured(
        [
            build / "submission",
            "--mode",
            "train",
            "--input",
            work / "train.bin",
            "--output",
            work / "model.ckpt",
        ]
    )
    print(f"    {name}: make_synth.py {' '.join(synth)}")
    report("train default", proc.returncode == 0, proc.stdout.splitlines()[-2])
    report("train time < 60 s", wall < 60, f"{wall:.1f} s")
    report("train VRAM < 512 MiB", mib < 512, f"{mib} MiB")
    size = (work / "model.ckpt").stat().st_size
    report("checkpoint <= 128 MiB", 0 < size <= 128 << 20, f"{size} bytes")
    outputs = []
    for args in ([], ["--mode", "eval"]):
        out = work / f"pred{len(args)}.txt"
        proc, mib, wall = measured(
            [
                build / "submission",
                *args,
                "--input",
                work / "test.bin",
                "--output",
                out,
                "--errors",
                work / "errors.txt",
            ]
        )
        report(f"eval {' '.join(args) or '(no --mode)'}", proc.returncode == 0, proc.stdout.strip())
        report(
            "eval VRAM < 512 MiB, time < 60 s", mib < 512 and wall < 60, f"{mib} MiB {wall:.1f} s"
        )
        outputs.append(out.read_bytes())
    report("eval with and without --mode identical", outputs[0] == outputs[1], "byte compare")

    _, test_labels = read_cifar(work / "test.bin")
    _, train_labels = read_cifar(work / "train.bin")
    lines = outputs[0].decode().splitlines()
    ok_format = len(lines) == len(test_labels) and all(
        s.isdigit() and len(s) <= 2 and 0 <= int(s) < 100 for s in lines
    )
    report("predictions: one class 0-99 per line", ok_format, f"{len(lines)} lines")
    pred = np.array([int(s) for s in lines])
    const = int(np.bincount(train_labels, minlength=100).argmax())
    err = float(np.mean(pred != test_labels))
    const_err = float(np.mean(const != test_labels))
    report("error <= 0.2 * constant error", err <= 0.2 * const_err, f"{err:.4f} vs {const_err:.4f}")
    errors = [int(s) for s in (work / "errors.txt").read_text().split()]
    expected = np.flatnonzero(pred != test_labels).tolist()
    report("Scan error list = indices of wrong predictions", errors == expected, f"{len(errors)}")


def check_overfit(build: Path, tmp: Path) -> None:
    """128 random-noise images with random labels: the network must memorize them."""
    rng = np.random.default_rng(SEED)
    images = rng.integers(0, 256, (128, 3, 32, 32), dtype=np.uint8)
    labels = rng.integers(0, 100, 128)
    work = tmp / "overfit"
    work.mkdir()
    write_cifar(work / "train.bin", images, labels)
    proc = train(build, work / "train.bin", work / "model.ckpt", "--epochs", "60", "--lr", "0.02")
    acc = log_value(proc.stdout, "train_acc") if proc.returncode == 0 else float("nan")
    shutil.copy(work / "train.bin", work / "same.bin")
    proc = run([build / "submission", "--input", work / "same.bin", "--output", work / "p.txt"])
    eval_acc = log_value(proc.stdout, "accuracy") if proc.returncode == 0 else float("nan")
    report(
        "overfit 128 random labels",
        eval_acc == 1.0,
        f"last epoch train_acc={acc:.4f}, eval accuracy on the same images={eval_acc:.4f}",
    )


def check_partial_and_determinism(build: Path, tmp: Path) -> None:
    """150 samples, batch 64: batches of 64, 64 and 22. Same seed, same weights."""
    rng = np.random.default_rng(SEED + 1)
    work = tmp / "partial"
    work.mkdir()
    write_cifar(
        work / "train.bin",
        rng.integers(0, 256, (150, 3, 32, 32), dtype=np.uint8),
        rng.integers(0, 100, 150),
    )
    ckpts = []
    for i, extra in enumerate((["--augment", "on"], ["--augment", "on"], ["--algo", "fixed"])):
        ckpts.append(work / f"m{i}.ckpt")
        proc = train(build, work / "train.bin", ckpts[-1], "--epochs", "3", *extra)
        ok = proc.returncode == 0 and "batches_per_epoch=3" in proc.stdout
        report(f"partial batch, {' '.join(extra)}", ok, proc.stdout.splitlines()[-3] if ok else "")
    same = ckpts[0].read_bytes() == ckpts[1].read_bytes()
    report("two runs with the same seed give identical weights", same, "byte compare")


# ---------------------------------------------------------------------------
# CLI errors
# ---------------------------------------------------------------------------


def error_files(tmp: Path) -> dict:
    good = tmp / "synth" / "train.bin"
    raw = good.read_bytes()
    files = {"good": good}
    for name, content in {
        "empty": b"",
        "truncated": raw[: 3074 * 3 + 100],
        "fine101": bytes([3, 100]) + raw[2:3074],
        "coarse20": bytes([20, 5]) + raw[2:3074],
    }.items():
        files[name] = tmp / f"{name}.bin"
        files[name].write_bytes(content)
    for name, ckpt in {
        "nockpt": None,
        "emptyckpt": b"",
        "badckpt": b"LAB5CNN1" + b"\0" * 100,
        "shortckpt": (tmp / "synth" / "model.ckpt").read_bytes()[:-4],
    }.items():
        folder = tmp / name
        folder.mkdir()
        shutil.copy(good, folder / "in.bin")
        if ckpt is not None:
            (folder / "model.ckpt").write_bytes(ckpt)
        files[name] = folder / "in.bin"
    # Next to a valid model.ckpt, so that only the input is wrong.
    files["synth_truncated"] = tmp / "synth" / "truncated.bin"
    files["synth_truncated"].write_bytes(raw[: 3074 * 3 + 100])
    link = tmp / "link_to_input.bin"
    link.symlink_to(good)
    files["link"] = link
    return files


def check_errors(build: Path, tmp: Path) -> None:
    exe = build / "submission"
    f = error_files(tmp)
    synth = tmp / "synth"
    out = tmp / "o.txt"
    tr = [exe, "--mode", "train", "--input"]
    cases = [
        ("--help", [exe, "--help"], 0),
        ("no arguments", [exe], 2),
        ("unknown flag", [exe, "--input", f["good"], "--output", out, "--foo", "1"], 2),
        ("unknown mode", [exe, "--mode", "test", "--input", f["good"], "--output", out], 2),
        ("missing value", [exe, "--input"], 2),
        ("bad batch", [*tr, f["good"], "--output", out, "--batch", "0"], 2),
        ("bad lr", [*tr, f["good"], "--output", out, "--lr", "-1"], 2),
        ("bad algo", [*tr, f["good"], "--output", out, "--algo", "x"], 2),
        ("train missing input", [*tr, tmp / "nope.bin", "--output", out], 2),
        ("train empty input", [*tr, f["empty"], "--output", out], 2),
        ("train truncated input", [*tr, f["truncated"], "--output", out], 2),
        ("train fine label 100", [*tr, f["fine101"], "--output", out], 2),
        ("train coarse label 20", [*tr, f["coarse20"], "--output", out], 2),
        ("eval truncated input", [exe, "--input", f["synth_truncated"], "--output", out], 2),
        ("eval missing checkpoint", [exe, "--input", f["nockpt"], "--output", out], 2),
        ("eval empty checkpoint", [exe, "--input", f["emptyckpt"], "--output", out], 2),
        ("eval broken checkpoint", [exe, "--input", f["badckpt"], "--output", out], 2),
        ("eval short checkpoint", [exe, "--input", f["shortckpt"], "--output", out], 2),
        ("train output = input", [*tr, f["good"], "--output", f["good"]], 1),
        ("train output = link to input", [*tr, f["good"], "--output", f["link"]], 1),
        (
            "eval output = input",
            [exe, "--input", synth / "test.bin", "--output", synth / "test.bin"],
            1,
        ),
        (
            "eval output = checkpoint",
            [exe, "--input", synth / "test.bin", "--output", synth / "model.ckpt"],
            1,
        ),
        (
            "train unwritable output",
            [*tr, f["good"], "--output", tmp / "no_dir" / "m.ckpt", "--epochs", "1"],
            1,
        ),
    ]
    sizes = {p: p.stat().st_size for p in (f["good"], synth / "test.bin", synth / "model.ckpt")}
    for name, args, expect in cases:
        proc = run(args, expect)
        detail = (proc.stderr.strip().splitlines() or [""])[0]
        report(f"exit code: {name}", proc.returncode == expect, f"{proc.returncode} {detail}")
    intact = all(p.stat().st_size == size for p, size in sizes.items())
    report("inputs and checkpoint untouched by conflicting --output", intact, "sizes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=LAB / "build")
    args = parser.parse_args()
    build = args.build.resolve()
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        check_scan(build)
        check_ops(build, tmp)
        check_gather(build, tmp)
        check_net(build, tmp, n=7, steps=2)
        check_net(build, tmp, n=64)
        check_net(build, tmp, n=64, algo="fixed")
        check_default_run(build, tmp, "synth", "--train", "3000")
        # A few hundred images: the update budget, not the epoch count, must decide.
        check_default_run(build, tmp, "tiny100", "--train", "200", "--test", "500")
        check_default_run(
            build,
            tmp,
            "tiny10",
            "--train",
            "200",
            "--classes",
            "10",
            "--noise",
            "80",
            "--shift",
            "4",
        )
        check_overfit(build, tmp)
        check_partial_and_determinism(build, tmp)
        check_errors(build, tmp)
    print(f"{len(FAILURES)} failures")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
