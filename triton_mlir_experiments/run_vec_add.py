from __future__ import annotations

import argparse

import torch
import triton

from .kernels import vec_add


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a simple Triton vector add kernel on CUDA and verify results.")
    parser.add_argument("--n-elements", type=int, default=4096)
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    device = torch.device("cuda")
    x = torch.randn(args.n_elements, device=device, dtype=torch.float32)
    y = torch.randn(args.n_elements, device=device, dtype=torch.float32)
    out = torch.empty_like(x)

    grid = (triton.cdiv(args.n_elements, args.block_size), )
    vec_add[grid](x, y, out, args.n_elements, BLOCK_SIZE=args.block_size)

    expected = x + y
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)
    max_err = (out - expected).abs().max().item()
    print({
        "device": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "n_elements": args.n_elements,
        "block_size": args.block_size,
        "max_err": max_err,
        "sample": out[:4].tolist(),
    })


if __name__ == "__main__":
    main()
