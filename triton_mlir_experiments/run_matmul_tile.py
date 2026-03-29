from __future__ import annotations

import argparse
import json

import torch

from .dump_pipeline import DEFAULT_OUTPUT, dump_kernel
from .kernels import DEFAULT_TARGET, matmul_tile_fp16
from .lower_ttgir import lower_ttgir


def first_match(text: str, needles: list[str]) -> str | None:
    for line in text.splitlines():
        if any(needle in line for needle in needles):
            return line.strip()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the FP16 matmul tile sample on CUDA and correlate it with Triton lowering artifacts.")
    parser.add_argument("--refresh-artifacts", action="store_true",
                        help="Recompile the sample and refresh the TTIR/TTGIR/LLVM/PTX dumps.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    block_m = 16
    block_n = 16
    block_k = 16
    device = torch.device("cuda")

    a = torch.randn((block_m, block_k), device=device, dtype=torch.float16)
    b = torch.randn((block_k, block_n), device=device, dtype=torch.float16)
    c = torch.empty((block_m, block_n), device=device, dtype=torch.float32)

    matmul_tile_fp16[(1, )](a, b, c, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k)

    expected = torch.matmul(a.float(), b.float())
    torch.testing.assert_close(c, expected, atol=1e-3, rtol=1e-3)
    max_err = (c - expected).abs().max().item()

    kernel_dir = DEFAULT_OUTPUT / "matmul_tile_fp16"
    if args.refresh_artifacts or not (kernel_dir / "ptx.ptx").exists():
        dump_kernel("matmul_tile_fp16", None, DEFAULT_OUTPUT)

    replay_dir = kernel_dir / "replayed"
    if args.refresh_artifacts or not (replay_dir / "ptx.ptx").exists():
        replay_dir.mkdir(parents=True, exist_ok=True)
        llvm_dialect_mlir, llvm_ir, replayed_ptx, replay_metadata = lower_ttgir(
            kernel_dir / "ttgir.mlir", DEFAULT_TARGET, None, None, 2)
        (replay_dir / "llvm_dialect.mlir").write_text(llvm_dialect_mlir)
        (replay_dir / "llvm.ll").write_text(llvm_ir)
        (replay_dir / "ptx.ptx").write_text(replayed_ptx)
        (replay_dir / "metadata.json").write_text(json.dumps(replay_metadata, indent=2, sort_keys=True, default=vars))

    ttgir = (kernel_dir / "ttgir.mlir").read_text()
    ptx = (kernel_dir / "ptx.ptx").read_text()
    llvm_dialect = (replay_dir / "llvm_dialect.mlir").read_text()

    summary = {
        "device": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "grid": (1, 1, 1),
        "num_warps": 4,
        "num_stages": 2,
        "max_err": max_err,
        "ttgir_dot": first_match(ttgir, ["tt.dot"]),
        "ttgir_shared": first_match(ttgir, ["ttg.local_alloc", "ttg.local_load"]),
        "llvm_tensor_core": first_match(llvm_dialect, ["nvvm.ldmatrix", "mma.sync"]),
        "ptx_tensor_core": first_match(ptx, ["ldmatrix.sync", "mma.sync.aligned"]),
        "artifact_dir": str(kernel_dir),
        "replay_dir": str(replay_dir),
    }
    print(summary)


if __name__ == "__main__":
    main()
