"""Benchmark local ImageNet-1K NAT, DiNAT, and DiNAT-S model presets on CUDA."""

import argparse
from contextlib import contextmanager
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
    ("rope_axial", "cutlass-fna"),
    ("rope_mixed", "flex"),
    ("rope_mixed", "cutlass-fna"),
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
MASK_COLUMNS = (
    ("size", "Image size"), ("features", "First-stage features"),
    ("grid", "Mask grid"), ("status", "Status"),
    ("first", "First mask ms"), ("hit", "Mask cache hit ms"),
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


@contextmanager
def progress(enabled, phase):
    if enabled:
        print(f"  Start {phase}", file=sys.stderr, flush=True)
        started = perf_counter()
    try:
        yield
    except Exception:
        if enabled:
            print(f"  Failed {phase}", file=sys.stderr, flush=True)
        raise
    else:
        if enabled:
            elapsed = perf_counter() - started
            print(f"  Finished {phase} in {elapsed:.3f} s", file=sys.stderr, flush=True)


def measure_inference(model, images, warmup, iterations, show_progress):
    model.eval()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        with progress(show_progress, "first inference"):
            outputs, first_ms = first_call(lambda: forward(model, images))
        del outputs
        with progress(show_progress, f"inference warmup ({warmup} passes)"):
            for _ in range(warmup):
                forward(model, images)
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        samples = []
        with progress(show_progress, f"timed inference ({iterations} passes)"):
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


def measure_training(model, images, warmup, iterations, show_progress):
    model.train()
    model.zero_grad(set_to_none=True)
    with progress(show_progress, "first training forward"):
        outputs, first_fwd_ms = first_call(lambda: forward(model, images))
    with progress(show_progress, "first backward"):
        loss = loss_for(outputs)
        _, first_bwd_ms = first_call(loss.backward)
    del outputs, loss

    with progress(show_progress, f"training warmup ({warmup} passes)"):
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

    with progress(show_progress, f"timed training ({iterations} forward and backward passes)"):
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
    row.update(measure_inference(model, images, args.warmup, args.iterations, args.progress))
    row.update(measure_training(model, images, args.warmup, args.iterations, args.progress))
    row["status"] = "OK"


def is_out_of_memory(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(error).lower()


def benchmark_group(name, batch, size, args):
    configurations = CONFIGURATIONS if args.case is None else (args.case.split("/"),)
    rows = [dict(model=name, batch=batch, size=size, encoding=encoding, backend=backend)
            for encoding, backend in configurations]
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


def first_stage_geometry(model, image_size):
    height, width = image_size, image_size
    for conv in model.patch_embed.proj:
        height, width = (
            (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
            for size, padding, dilation, kernel, stride in zip(
                (height, width), conv.padding, conv.dilation, conv.kernel_size, conv.stride,
            )
        )
    return height, width


def benchmark_masks(args):
    model = timm.create_model("nat_tiny", pretrained=False)
    attention = model.levels[0].blocks[0].attn
    kernel_height, kernel_width = attention.kernel_size
    device = torch.device("cuda", torch.cuda.current_device())
    rows = []
    for size in args.image_sizes:
        height, width = first_stage_geometry(model, size)
        dilation = attention.dilation
        if dilation is None:
            step = max(min(height // kernel_height, width // kernel_width), 1)
            dilation = (step, step)
        mask_height = max(height, kernel_height * dilation[0])
        mask_width = max(width, kernel_width * dilation[1])
        row = dict(size=f"{size}x{size}", features=f"{height}x{width}",
                   grid=f"{mask_height}x{mask_width}")
        rows.append(row)
        print(f"{row['size']} | first-stage features {row['features']} | mask grid {row['grid']}",
              file=sys.stderr, flush=True)
        _build_block_mask.cache_clear()
        torch.compiler.reset()
        mask_args = (mask_height, mask_width, attention.kernel_size, dilation, device)
        try:
            with progress(args.progress, f"first-stage mask build for {size}x{size}"):
                _, first_ms = first_call(lambda: _build_block_mask(*mask_args))
                del _
            with progress(args.progress, f"mask cache hit for {size}x{size}"):
                start = perf_counter()
                _build_block_mask(*mask_args)
                hit_ms = (perf_counter() - start) * 1000
            row.update(status="OK", first=f"{first_ms:.3f}", hit=f"{hit_ms:.3f}")
        except Exception as error:
            row["status"] = "OOM" if is_out_of_memory(error) else "ERROR"
            print(f"{size}x{size}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        finally:
            _build_block_mask.cache_clear()
            torch.cuda.empty_cache()
    print_table(rows, MASK_COLUMNS)
    return 1 if any(row["status"] == "ERROR" for row in rows) else 0


def print_table(rows, columns=COLUMNS):
    values = [[str(row.get(key, "-")) for key, _ in columns] for row in rows]
    headers = [label for _, label in columns]
    widths = [max(map(len, column)) for column in zip(headers, *values)]
    print("\n" + " | ".join(label.ljust(width) for label, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in values:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(4, 8))
    parser.add_argument("--image-sizes", nargs="+", type=int, default=(224, 384, 512))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--compile", action="store_true", help="Also compile the whole model.")
    parser.add_argument("--case", choices=tuple("/".join(case) for case in CONFIGURATIONS),
                        help="Benchmark a single position encoding and attention backend.")
    parser.add_argument("--progress", action="store_true", help="Show when each timing phase starts and ends.")
    parser.add_argument("--mask-only", action="store_true", help="Time only the NAT-Tiny first-stage mask.")
    args = parser.parse_args()
    if min(*args.batch_sizes, *args.image_sizes, args.iterations) < 1 or args.warmup < 0:
        parser.error("batch sizes, image sizes, and iterations must be positive; warmup may be zero")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    if args.mask_only:
        if args.models is not None and args.models != ["nat_tiny"]:
            parser.error("--mask-only supports only nat_tiny")
        print(f"{torch.cuda.get_device_name()} | NAT-Tiny first-stage mask", flush=True)
        print("First mask time includes compilation and GPU execution. Cache hit time measures host lookup.",
              flush=True)
        return benchmark_masks(args)
    if not torch.cuda.is_bf16_supported():
        parser.error("a CUDA GPU with BF16 support is required")

    print(f"{torch.cuda.get_device_name()} | BF16 | whole-model compile={args.compile}")
    print("First calls include compilation and GPU execution and may reuse compiler caches.")
    print("Steady-state latency is min/max/mean in ms. Train img/s uses forward plus backward.")
    print("Peak allocated memory includes model and input tensors. Training timings exclude loss "
          "construction and optimizer steps.", flush=True)
    results = []
    for name in args.models or DEFAULT_MODELS:
        for size in args.image_sizes:
            for batch in args.batch_sizes:
                results.extend(benchmark_group(name, batch, size, args))
    print_table(results)
    return 1 if any(row["status"] == "ERROR" for row in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
