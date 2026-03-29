from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import triton

from .dump_pipeline import DEFAULT_OUTPUT, dump_kernel
from .kernels import DEFAULT_TARGET, tiled_gemm_fp16
from .lower_ttgir import lower_ttgir


def first_match(text: str, needles: list[str]) -> str | None:
    for line in text.splitlines():
        if any(needle in line for needle in needles):
            return line.strip()
    return None


def ensure_replayed_artifacts(kernel_dir: Path) -> Path:
    replay_dir = kernel_dir / "replayed"
    replay_dir.mkdir(parents=True, exist_ok=True)
    llvm_dialect_mlir, llvm_ir, replayed_ptx, replay_metadata = lower_ttgir(
        kernel_dir / "ttgir.mlir", DEFAULT_TARGET, None, None, 2)
    (replay_dir / "llvm_dialect.mlir").write_text(llvm_dialect_mlir)
    (replay_dir / "llvm.ll").write_text(llvm_ir)
    (replay_dir / "ptx.ptx").write_text(replayed_ptx)
    (replay_dir / "metadata.json").write_text(json.dumps(replay_metadata, indent=2, sort_keys=True, default=vars))
    return replay_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a multi-CTA tiled GEMM sample and correlate program_id/loop lowering with Triton artifacts.")
    parser.add_argument("--m-size", type=int, default=96)
    parser.add_argument("--n-size", type=int, default=80)
    parser.add_argument("--k-size", type=int, default=96)
    parser.add_argument("--refresh-artifacts", action="store_true",
                        help="Recompile the sample and refresh the TTIR/TTGIR/LLVM/PTX dumps.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    block_m = 32
    block_n = 32
    block_k = 32
    device = torch.device("cuda")

    a = torch.randn((args.m_size, args.k_size), device=device, dtype=torch.float16)
    b = torch.randn((args.k_size, args.n_size), device=device, dtype=torch.float16)
    c = torch.empty((args.m_size, args.n_size), device=device, dtype=torch.float32)

    grid = (triton.cdiv(args.m_size, block_m), triton.cdiv(args.n_size, block_n))
    tiled_gemm_fp16[grid](
        a,
        b,
        c,
        args.m_size,
        args.n_size,
        args.k_size,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )

    expected = torch.matmul(a.float(), b.float())
    torch.testing.assert_close(c, expected, atol=1e-3, rtol=1e-3)
    max_err = (c - expected).abs().max().item()

    kernel_dir = DEFAULT_OUTPUT / "tiled_gemm_fp16"
    if args.refresh_artifacts or not (kernel_dir / "ptx.ptx").exists():
        dump_kernel("tiled_gemm_fp16", None, DEFAULT_OUTPUT)

    replay_dir = kernel_dir / "replayed"
    if args.refresh_artifacts or not (replay_dir / "ptx.ptx").exists():
        replay_dir = ensure_replayed_artifacts(kernel_dir)

    ttir = (kernel_dir / "ttir.mlir").read_text()
    ttgir = (kernel_dir / "ttgir.mlir").read_text()
    ptx = (kernel_dir / "ptx.ptx").read_text()
    llvm_dialect = (replay_dir / "llvm_dialect.mlir").read_text()

    summary = {
        "device": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "shape": (args.m_size, args.n_size, args.k_size),
        "grid": (*grid, 1),
        "num_warps": 4,
        "num_stages": 2,
        "max_err": max_err,
        "ttir_program_id": first_match(ttir, ["tt.get_program_id"]),
        "ttgir_loop": first_match(ttgir, ["scf.for"]),
        "ttgir_dot": first_match(ttgir, ["tt.dot"]),
        "llvm_program_id": first_match(llvm_dialect, ["nvvm.read.ptx.sreg.ctaid.x", "nvvm.read.ptx.sreg.ctaid.y"]),
        "llvm_tensor_core": first_match(llvm_dialect, ["nvvm.ldmatrix", "mma.sync"]),
        "ptx_program_id": first_match(ptx, ["%ctaid.x", "%ctaid.y"]),
        "ptx_tensor_core": first_match(ptx, ["ldmatrix.sync", "mma.sync.aligned"]),
        "artifact_dir": str(kernel_dir),
        "replay_dir": str(replay_dir),
    }
    print(summary)


if __name__ == "__main__":
    main()
