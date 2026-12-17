from model.classifiers.nat import nat_mini
from model.attention import NATTEN_BACKENDS
# NOTE: a modern NVIDIA GPU (H100, A100, or V100) is recommended for this tutorial in
# order to reproduce the speedup numbers shown below and documented elsewhere.

import argparse

import torch
import warnings
import numpy as np
train = True
inference = False

parser = argparse.ArgumentParser(description="Benchmark eager and compiled NAT.")
parser.add_argument(
    "--bf16", action="store_true", help="Use CUDA BF16 autocast for training and inference."
)
parser.add_argument(
    "--natten-backend", choices=NATTEN_BACKENDS, default="cutlass-fna",
    help="NATTEN kernel to benchmark (default: %(default)s).",
)
args = parser.parse_args()

gpu_ok = False
if torch.cuda.is_available():
    device_cap = torch.cuda.get_device_capability()
    if device_cap in ((7, 0), (8, 0), (9, 0)):
        gpu_ok = True

if not gpu_ok:
    warnings.warn(
        "GPU is not NVIDIA V100, A100, or H100. Speedup numbers may be lower "
        "than expected."
    )


# Returns the result of running `fn()` and the time it took for `fn()` to run,
# in seconds. We use CUDA events and synchronization for the most accurate
# measurements.
def timed(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(end) / 1000


# Generates random input and targets data for the model, where `b` is
# batch size.
def generate_data(b):
    return (
        torch.randn(b, 3, 3520,3520).cuda(),
        torch.randint(1000, (b,)).cuda(),
    )


N_ITERS = 10


def init_model():
    return nat_mini(
        pretrained=False,
        attention_backend=args.natten_backend,
        pos_encoding="rope_axial",  # Use "rope_mixed" for learned mixed RoPE.
    ).cuda()

if inference:
    model = init_model()

    model_opt = init_model()
    model_opt.compile(mode="reduce-overhead")

    eager_times = []
    for i in range(N_ITERS):
        inp = generate_data(16)[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            _, eager_time = timed(lambda: model(inp))
        eager_times.append(eager_time)
        print(f"eager eval time {i}: {eager_time}")

    print("~" * 10)

    compile_times = []
    for i in range(N_ITERS):
        inp = generate_data(16)[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            _, compile_time = timed(lambda: model_opt(inp))
        compile_times.append(compile_time)
        print(f"compile eval time {i}: {compile_time}")
    print("~" * 10)


    eager_med = np.median(eager_times)
    compile_med = np.median(compile_times)
    speedup = eager_med / compile_med
    assert speedup > 1
    print(
        f"(eval) eager median: {eager_med}, compile median: {compile_med}, speedup: {speedup}x"
    )
    print("~" * 10)

if train:
    model = init_model()
    opt = torch.optim.Adam(model.parameters())


    def train(mod, data):
        opt.zero_grad(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            pred = mod(data[0])
            loss = torch.nn.CrossEntropyLoss()(pred, data[1])
        loss.backward()
        opt.step()


    eager_times = []
    for i in range(N_ITERS):
        inp = generate_data(16)
        _, eager_time = timed(lambda: train(model, inp))
        eager_times.append(eager_time)
        print(f"eager train time {i}: {eager_time}")
    print("~" * 10)

    model = init_model()
    opt = torch.optim.Adam(model.parameters())

    # Note that because we are compiling a regular Python function, we do not
    # call any .compile() method.
    train_opt = torch.compile(train, mode="default")

    compile_times = []
    for i in range(N_ITERS):
        inp = generate_data(16)
        _, compile_time = timed(lambda: train_opt(model, inp))
        compile_times.append(compile_time)
        print(f"compile train time {i}: {compile_time}")
    print("~" * 10)

    eager_med = np.median(eager_times)
    compile_med = np.median(compile_times)
    speedup = eager_med / compile_med
    assert speedup > 1
    print(
        f"(train) eager median: {eager_med}, compile median: {compile_med}, speedup: {speedup}x"
    )
    print("~" * 10)
