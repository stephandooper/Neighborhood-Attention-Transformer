"""Compare standalone FlexAttention and native NATTEN on the same RoPE inputs."""

import argparse

import torch

from model.attention import NeighborhoodAttention


def forward_and_gradients(layer, sample, upstream):
    sample = sample.detach().clone().requires_grad_()
    parameters = dict(layer.named_parameters())
    output = layer(sample)
    gradients = torch.autograd.grad(
        output, (sample, *parameters.values()), grad_outputs=upstream, allow_unused=True,
    )
    return {"output": output.detach(), **dict(zip(("input.grad", *parameters), gradients))}


def compare_tensors(name, flex, natten, atol, rtol):
    if flex is None or natten is None:
        print(f"  {name:<24} FAIL (missing gradient)")
        return False
    finite = bool(torch.isfinite(flex).all() and torch.isfinite(natten).all())
    nonzero = name != "rope.frequencies" or bool(
        torch.count_nonzero(flex) and torch.count_nonzero(natten)
    )
    close = finite and nonzero and torch.allclose(flex, natten, atol=atol, rtol=rtol)
    difference = (flex - natten).float()
    maximum = difference.abs().max().item()
    relative = (difference.norm() / natten.float().norm().clamp_min(1e-12)).item()
    detail = ""
    if not finite:
        detail = " (nonfinite value)"
    elif not nonzero:
        detail = " (zero frequency gradient)"
    print(f"  {name:<24} {'PASS' if close else 'FAIL'}  max_abs={maximum:.3e}  rel_l2={relative:.3e}{detail}")
    return close


def compare_mode(mode, sample, upstream, atol, rtol):
    options = dict(dim=64, num_heads=2, kernel_size=7, dilation=2, pos_encoding=mode)
    torch.manual_seed(0)
    flex = NeighborhoodAttention(**options, attention_backend="flex").cuda()
    natten = NeighborhoodAttention(**options, attention_backend="natten").cuda()
    natten.load_state_dict(flex.state_dict(), strict=True)
    flex_results = forward_and_gradients(flex, sample, upstream)
    natten_results = forward_and_gradients(natten, sample, upstream)

    print(f"\n{mode} (FlexAttention vs NATTEN CUTLASS)")
    if flex_results.keys() != natten_results.keys():
        print("  FAIL (different output or parameter names)")
        return False
    if mode == "rope_mixed" and "rope.frequencies" not in flex_results:
        print("  FAIL (learned frequency parameter is absent)")
        return False
    return all([
        compare_tensors(name, flex_results[name], natten_results[name], atol, rtol)
        for name in flex_results
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--rtol", type=float, default=2e-3)
    args = parser.parse_args()
    if args.atol < 0 or args.rtol < 0:
        parser.error("--atol and --rtol must be nonnegative")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    torch.set_float32_matmul_precision("highest")
    generator = torch.Generator(device="cuda").manual_seed(1)
    shape = (2, 15, 17, 64)
    sample = torch.randn(shape, device="cuda", generator=generator)
    upstream = torch.randn(shape, device="cuda", generator=generator) / sample.numel() ** 0.5
    print(f"{torch.cuda.get_device_name()} | FP32 | BHWC={shape} | window=7 | dilation=2")
    print(f"atol={args.atol:g}, rtol={args.rtol:g}")
    checks = [compare_mode(mode, sample, upstream, args.atol, args.rtol)
              for mode in ("rope_axial", "rope_mixed")]
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
