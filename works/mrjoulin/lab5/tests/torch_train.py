"""Reference training of the same network with PyTorch (nn layers, autograd, torch.optim.SGD).

Same initial weights (a checkpoint written by `gradcheck init`), the same input normalization,
batch size, SGD settings, learning-rate schedule (5% linear warm-up, then cosine to 0) and the
same augmentation rule (flip, then shift by up to 4 px with zero padding after normalization).
Shuffling and augmentation use torch's own generator, so the order differs from the C++ run.

    python3 tests/torch_train.py --init init.ckpt --train train.bin --val val.bin --test test.bin
        [--epochs 30] [--batch 64] [--lr 0.05] [--wd 5e-4] [--augment on] [--seed 2026]
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from reference import AlexNetStyle, load_flat, read_checkpoint, read_cifar


def load(path: Path, mean: np.ndarray, std: np.ndarray, device: str):
    images, labels = read_cifar(path)
    x = torch.tensor(images, device=device).float()
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    return (x - m) / s, torch.tensor(labels, device=device)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Flip, then shift by (dx, dy) in [-4, 4]; pixels from outside are 0."""
    b, dev = x.shape[0], x.device
    flip = torch.randint(0, 2, (b,), generator=gen, device=dev).bool()
    dx = torch.randint(-4, 5, (b,), generator=gen, device=dev)
    dy = torch.randint(-4, 5, (b,), generator=gen, device=dev)
    padded = torch.nn.functional.pad(x, (4, 4, 4, 4))
    grid = torch.arange(32, device=dev)
    cols = grid[None, :] + dx[:, None]
    cols = torch.where(flip[:, None], 31 - cols, cols) + 4
    rows = grid[None, :] + dy[:, None] + 4
    bi = torch.arange(b, device=dev)[:, None, None, None]
    ci = torch.arange(3, device=dev)[None, :, None, None]
    return padded[bi, ci, rows[:, None, :, None], cols[:, None, None, :]]


def evaluate(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    loss, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(y), 256):
            logits = model(x[i : i + 256])
            loss += torch.nn.functional.cross_entropy(
                logits, y[i : i + 256], reduction="sum"
            ).item()
            correct += (logits.argmax(1) == y[i : i + 256]).sum().item()
    model.train()
    return loss / len(y), correct / len(y)


def lr_at(step: int, total: int, peak: float) -> float:
    warmup = max(1, int(0.05 * total))
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("init", "train", "val", "test"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--augment", choices=("on", "off"), default="on")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    mean, std, params = read_checkpoint(args.init)
    model = AlexNetStyle().to(dev)
    load_flat(model, params.copy())
    train_x, train_y = load(args.train, mean, std, dev)
    val_x, val_y = load(args.val, mean, std, dev)
    test_x, test_y = load(args.test, mean, std, dev)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    n = len(train_y)
    batches = (n + args.batch - 1) // args.batch
    total = batches * args.epochs
    print(
        f"torch train={n} batch={args.batch} epochs={args.epochs} lr={args.lr} "
        f"augment={args.augment} cudnn.benchmark=True"
    )
    torch.cuda.synchronize()
    start = time.monotonic()
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(n, generator=gen, device=dev)
        loss_sum = torch.zeros((), device=dev)
        correct = torch.zeros((), device=dev)
        for b in range(batches):
            idx = order[b * args.batch : (b + 1) * args.batch]
            x = train_x[idx]
            if args.augment == "on":
                x = augment(x, gen)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, args.lr)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, train_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)
            correct += (logits.argmax(1) == train_y[idx]).sum()
            step += 1
        val_loss, val_acc = evaluate(model, val_x, val_y)
        print(
            f"epoch {epoch} train_loss={loss_sum.item() / n:.4f} "
            f"train_acc={correct.item() / n:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"time_s={time.monotonic() - start:.1f}",
            flush=True,
        )
    test_loss, test_acc = evaluate(model, test_x, test_y)
    print(
        f"final test_loss={test_loss:.4f} test_acc={test_acc:.4f} "
        f"train_s={time.monotonic() - start:.1f}"
    )


if __name__ == "__main__":
    main()
