"""Benchmark local ImageNet-1K NAT, DiNAT, and DiNAT-S model presets on CUDA."""

import argparse
import gc
from statistics import mean
import sys
from time import perf_counter

import timm
import torch

import model.classifiers  # Registers the local model factories with timm.
from model.attention import _build_block_mask
from model.rope import _axial_cos_sin


DEFAULT_MODELS = ("nat_tiny", "dinat_tiny", "dinat_s_tiny")
MODELS = (
    "nat_mini", "nat_tiny", "nat_small", "nat_base",
    "dinat_mini", "dinat_tiny", "dinat_small", "dinat_base", "dinat_large",
    "dinat_large_384", "dinat_large_384_11x11",
    "dinat_s_tiny", "dinat_s_small", "dinat_s_base", "dinat_s_large", "dinat_s_large_384",
)
CONFIGURATIONS = (
    ("rpb", "flex"),
    ("rope_axial", "flex"),
    ("rope_axial", "natten"),
    ("rope_mixed", "flex"),
    ("rope_mixed", "natten"),
)
COLUMNS = (
    ("model", "Model"), ("encoding", "Position"), ("backend", "Backend"),
    ("batch", "Batch"), ("size", "Size"), ("status", "Status"),
    ("first_infer", "First inference ms"), ("first_fwd", "First train fwd ms"),
    ("first_bwd", "First train bwd ms"),
    ("infer", "Inference ms"), ("train_fwd", "Train fwd ms"), ("train_bwd", "Train bwd ms"),
    ("infer_rate", "Infer img/s"), ("train_rate", "Train img/s"),
    ("infer_peak", "Infer peak MiB"), ("train_peak", "Train peak MiB"),
)


def forward(model, images):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(images)


def loss_for(outputs):
    return outputs.float().square().mean()


def first_call(operation):
    torch.cuda.synchronize()
    start = perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1000


def latency_summary(samples):
    return f"{min(samples):.2f}/{max(samples):.2f}/{mean(samples):.2f}"


def measure_inference(model, images, warmup, iterations):
    model.eval()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        outputs, first_ms = first_call(lambda: forward(model, images))
        del outputs
        for _ in range(warmup):
            forward(model, images)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        samples = []
        for _ in range(iterations):
            start.record()
            forward(model, images)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))

    return {
        "first_infer": f"{first_ms:.2f}",
        "infer": latency_summary(samples),
        "infer_rate": f"{images.shape[0] * 1000 / mean(samples):.1f}",
        "infer_peak": f"{torch.cuda.max_memory_allocated() / 2**20:.1f}",
    }


def measure_training(model, images, warmup, iterations):
    model.train()
    model.zero_grad(set_to_none=True)
    outputs, first_fwd_ms = first_call(lambda: forward(model, images))
    loss = loss_for(outputs)
    _, first_bwd_ms = first_call(loss.backward)
    del outputs, loss

    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        loss_for(forward(model, images)).backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    fwd_start = torch.cuda.Event(enable_timing=True)
    fwd_end = torch.cuda.Event(enable_timing=True)
    bwd_start = torch.cuda.Event(enable_timing=True)
    bwd_end = torch.cuda.Event(enable_timing=True)
    fwd_samples, bwd_samples = [], []

    for _ in range(iterations):
        model.zero_grad(set_to_none=True)
        fwd_start.record()
        outputs = forward(model, images)
        fwd_end.record()
        loss = loss_for(outputs)
        bwd_start.record()
        loss.backward()
        bwd_end.record()
        bwd_end.synchronize()
        fwd_samples.append(fwd_start.elapsed_time(fwd_end))
        bwd_samples.append(bwd_start.elapsed_time(bwd_end))
        del outputs, loss

    return {
        "first_fwd": f"{first_fwd_ms:.2f}",
        "first_bwd": f"{first_bwd_ms:.2f}",
        "train_fwd": latency_summary(fwd_samples),
        "train_bwd": latency_summary(bwd_samples),
        "train_rate": f"{images.shape[0] * 1000 / (mean(fwd_samples) + mean(bwd_samples)):.1f}",
        "train_peak": f"{torch.cuda.max_memory_allocated() / 2**20:.1f}",
    }


def benchmark_configuration(row, images, args):
    torch.manual_seed(0)
    model = timm.create_model(
        row["model"], pretrained=False, pos_encoding=row["encoding"],
        attention_backend=row["backend"],
    ).cuda()
    if args.compile:
        model = torch.compile(model, isolate_recompiles=True)
    row.update(measure_inference(model, images, args.warmup, args.iterations))
    row.update(measure_training(model, images, args.warmup, args.iterations))
    row["status"] = "OK"


def is_out_of_memory(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(error).lower()


def benchmark_group(name, batch, size, args):
    rows = [dict(model=name, batch=batch, size=size, encoding=encoding, backend=backend)
            for encoding, backend in CONFIGURATIONS]
    # A full sweep spans more shapes than an individual compiled graph cache.
    torch.compiler.reset()
    generator = torch.Generator(device="cuda").manual_seed(1)
    try:
        images = torch.randn((batch, 3, size, size), device="cuda", dtype=torch.bfloat16,
                             generator=generator)
    except torch.cuda.OutOfMemoryError:
        for row in rows:
            row["status"] = "OOM (input)"
        return rows

    for row in rows:
        print(f"{name} | {row['encoding']}/{row['backend']} | batch {batch} | {size}x{size}",
              file=sys.stderr, flush=True)
        _build_block_mask.cache_clear()
        _axial_cos_sin.cache_clear()
        try:
            benchmark_configuration(row, images, args)
        except Exception as error:
            if is_out_of_memory(error):
                row["status"] = "OOM"
            else:
                row["status"] = "ERROR"
                print(f"  {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def print_table(rows):
    values = [[str(row.get(key, "-")) for key, _ in COLUMNS] for row in rows]
    headers = [label for _, label in COLUMNS]
    widths = [max(map(len, column)) for column in zip(headers, *values)]
    print("\n" + " | ".join(label.ljust(width) for label, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in values:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(4, 8))
    parser.add_argument("--image-sizes", nargs="+", type=int, default=(224, 384, 512))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--compile", action="store_true", help="Also compile the whole model.")
    args = parser.parse_args()
    if min(*args.batch_sizes, *args.image_sizes, args.iterations) < 1 or args.warmup < 0:
        parser.error("batch sizes, image sizes, and iterations must be positive; warmup may be zero")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("a CUDA GPU with BF16 support is required")

    print(f"{torch.cuda.get_device_name()} | BF16 | whole-model compile={args.compile}")
    print("First calls use synchronized wall time and may reuse compiler caches.")
    print("Steady-state latency is min/max/mean in ms. Train img/s uses forward plus backward.")
    print("Peak allocated memory includes model and input tensors. Training timings exclude loss "
          "construction and optimizer steps.", flush=True)
    results = []
    for name in args.models:
        for size in args.image_sizes:
            for batch in args.batch_sizes:
                results.extend(benchmark_group(name, batch, size, args))
    print_table(results)
    return 1 if any(row["status"] == "ERROR" for row in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
