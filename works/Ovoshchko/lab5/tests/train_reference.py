"""Train the matching PyTorch model from the CUDA run's initialization and order."""

import argparse
import math
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from compare_model import read_weights
from reference import build_model
from torch.nn import functional as F


def load_data(path):
    size = path.stat().st_size
    if not size or size % 3074:
        raise ValueError(f"Invalid CIFAR-100 file {path}")
    records = torch.from_file(str(path), size=size, dtype=torch.uint8).view(-1, 3074)
    if records[:, 1].max().item() >= 100:
        raise ValueError(f"Invalid fine label in {path}")
    return records


class CifarTransform:
    def __init__(self, seed):
        self.seed = seed
        self.mean = torch.tensor([0.5071, 0.4867, 0.4408], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.2675, 0.2565, 0.2761], device="cuda").view(1, 3, 1, 1)
        self.axis = torch.arange(32, device="cuda")

    def __call__(self, images, indices, epoch):
        if epoch:
            code = (indices.cuda() + self.seed + epoch * 0x9E3779B9) & 0xFFFFFFFF
            code = ((code ^ (code >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
            code = ((code ^ (code >> 15)) * 0x846CA68B) & 0xFFFFFFFF
            code = (code ^ (code >> 16)).view(-1, 1, 1)
            x = torch.where((code & 1).bool(), 31 - self.axis, self.axis)
            x = x + (code >> 1) % 9
            y = self.axis[:, None] + (code >> 1) // 9 % 9
            offsets = (40 * y + x).flatten(1).unsqueeze(1).expand(-1, 3, -1)
            padded = F.pad(images, (4, 4, 4, 4))
            images = padded.flatten(2).gather(2, offsets).view_as(images)
        return (images - self.mean) / self.std


def run_split(name, epoch, model, records, order, batch_size, optimizer=None, mark=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, dtype=torch.float64, device="cuda")
    with torch.set_grad_enabled(training):
        for indices in order.split(batch_size):
            if mark:
                mark("prepare")
            batch = records.index_select(0, indices)
            if mark:
                mark("h2d")
            batch = batch.cuda()
            if mark:
                mark("preprocess")
            images = batch[:, 2:].reshape(-1, 3, 32, 32).float() / 255.0
            if model.transform is not None:
                images = model.transform(images, indices, epoch if training else 0)
            labels = batch[:, 1].long()
            if training:
                if mark:
                    mark("zero_grad")
                optimizer.zero_grad(set_to_none=True)
            if mark:
                mark("forward")
            logits = model(images)
            if mark:
                mark("loss")
            loss = F.cross_entropy(logits, labels)
            if training:
                if mark:
                    mark("loss_and_model_backward")
                loss.backward()
                if mark:
                    mark("update")
                optimizer.step()
            if mark:
                mark("metrics")
            totals[0] += loss.detach().double() * len(indices)
            totals[1] += (logits.detach().argmax(1) == labels).sum()
            if mark:
                mark(None)
    loss, accuracy = (totals / len(order)).tolist()
    if not math.isfinite(loss):
        raise ValueError(f"Non-finite {name} loss at epoch {epoch}")
    print(f"{name} epoch={epoch} samples={len(order)} loss={loss:.7g} accuracy={accuracy:.7g}")
    return accuracy


def profile_training(model, records, order, batch_size, optimizer, trace):
    steps = min(100, len(order) // batch_size - 10)
    if steps < 1:
        raise ValueError("Profiling needs at least 11 full batches")
    start = 10 * batch_size
    run_split("warmup", 1, model, records, order[:start], batch_size, optimizer)
    indices = order[start : start + steps * batch_size]
    torch.cuda.synchronize()
    if trace:

        def annotate(stage):
            if stage != "prepare":
                torch.cuda.nvtx.range_pop()
            if stage:
                torch.cuda.nvtx.range_push(stage)

        with torch.cuda.profiler.profile():
            run_split("trace", 1, model, records, indices, batch_size, optimizer, annotate)
        return

    events = []

    def record(stage):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append((stage, event))

    begin = time.perf_counter()
    run_split("wall", 1, model, records, indices, batch_size, optimizer)
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - begin) * 1000 / steps
    run_split("profile", 1, model, records, indices, batch_size, optimizer, record)
    torch.cuda.synchronize()
    times = {}
    for (stage, first), (_, last) in zip(events, events[1:]):
        if stage:
            times[stage] = times.get(stage, 0.0) + first.elapsed_time(last) / steps
    print(
        f"steps={steps} full_step_wall_ms={wall_ms:.6f}",
        *(f"{name}_ms={value:.6f}" for name, value in times.items()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("train_log", type=Path)
    parser.add_argument("--profile", choices=("events", "nsys"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lines = args.train_log.read_text().splitlines()
    settings = next(line for line in lines if line.startswith("seed="))
    config = dict(field.split("=", 1) for field in settings.split() if "=" in field)
    epochs = 1 if args.profile else int(config["epochs"])
    seed = int(config["seed"])
    batch_size = int(config["batch_size"])
    torch.manual_seed(seed)
    train = load_data(args.data / "train.bin")
    if int(config["validation_count"]) != len(train) // 10 or len(train) < 10:
        raise ValueError("Reference export requires the default 10% validation split")
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        subprocess.run(
            [
                args.binary.resolve(),
                "--export-reference",
                directory,
                str(len(train)),
                str(epochs),
                str(seed),
            ],
            check=True,
        )
        initial = read_weights(torch, directory / "initial.ckpt")
        orders = [
            torch.tensor(list(map(int, line.split())), dtype=torch.long)
            for line in (directory / "order.txt").read_text().splitlines()
        ]
    validation, *training = orders
    if len(training) != epochs:
        raise ValueError("Missing epoch indices")
    model = build_model(initial).cuda()
    model.transform = CifarTransform(seed) if config.get("augment") == "1" else None
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config["learning_rate"]),
        momentum=float(config["momentum"]),
        weight_decay=float(config["weight_decay"]),
    )
    print(settings, "backend=pytorch", "device=" + torch.cuda.get_device_name())
    if args.profile:
        profile_training(model, train, training[0], batch_size, optimizer, args.profile == "nsys")
        return
    start, end, epoch_start, epoch_end = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    torch.cuda.reset_peak_memory_stats()
    best_accuracy = -1.0
    start.record()
    for epoch, indices in enumerate(training, 1):
        if "cosine_min_lr" in config and epochs > 1:
            minimum = float(config["cosine_min_lr"])
            weight = 0.5 * (1 + math.cos(math.pi * (epoch - 1) / (epochs - 1)))
            optimizer.param_groups[0]["lr"] = (
                minimum + (float(config["learning_rate"]) - minimum) * weight
            )
        elif epoch == int(config.get("lr_drop_after", epochs)) + 1:
            optimizer.param_groups[0]["lr"] = float(config["lr_after_drop"])
        epoch_start.record()
        run_split("train", epoch, model, train, indices, batch_size, optimizer)
        accuracy = run_split("validation", epoch, model, train, validation, batch_size)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        epoch_end.record()
        epoch_end.synchronize()
        print(
            f"epoch_timing epoch={epoch} learning_rate={optimizer.param_groups[0]['lr']} "
            f"epoch_stream_ms={epoch_start.elapsed_time(epoch_end):.3f}",
            flush=True,
        )
    end.record()
    end.synchronize()
    print(f"training_stream_ms={start.elapsed_time(end):.3f}")
    print(f"torch_peak_allocated_mib={torch.cuda.max_memory_allocated() / 2**20:.2f}")
    print(f"checkpoint_epoch={best_epoch}")
    model.load_state_dict(best_state)
    test = load_data(args.data / "test.bin")
    run_split("test", 0, model, test, torch.arange(len(test)), batch_size)


if __name__ == "__main__":
    main()
