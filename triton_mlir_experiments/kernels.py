from __future__ import annotations

from dataclasses import dataclass

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget


DEFAULT_TARGET = GPUTarget("cuda", 86, 32)


@dataclass(frozen=True)
class KernelSpec:
    name: str
    description: str
    fn: object
    signature: dict[str, str]
    constexprs: dict[str, int]
    options: dict[str, object]


@triton.jit
def vec_add(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def matmul_tile_fp16(a_ptr, b_ptr, c_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)[:, None]
    offs_n = tl.arange(0, BLOCK_N)[None, :]
    offs_k = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + offs_m * BLOCK_K + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * BLOCK_N + offs_n)
    acc = tl.dot(a, b)
    tl.store(c_ptr + offs_m * BLOCK_N + offs_n, acc)


@triton.jit
def tiled_gemm_fp16(a_ptr, b_ptr, c_ptr, m_size, n_size, k_size, stride_am, stride_ak, stride_bk, stride_bn,
                    stride_cm, stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_tile in range(0, tl.cdiv(k_size, BLOCK_K)):
        a = tl.load(
            a_ptrs,
            mask=(offs_m[:, None] < m_size) & (offs_k[None, :] < k_size - k_tile * BLOCK_K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < k_size - k_tile * BLOCK_K) & (offs_n[None, :] < n_size),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < m_size) & (offs_n[None, :] < n_size)
    tl.store(c_ptrs, acc, mask=c_mask)


KERNELS: dict[str, KernelSpec] = {
    "vec_add": KernelSpec(
        name="vec_add",
        description="Minimal pointer arithmetic and masked load/store.",
        fn=vec_add,
        signature={
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "out_ptr": "*fp32",
            "n_elements": "i32",
            "BLOCK_SIZE": "constexpr",
        },
        constexprs={"BLOCK_SIZE": 128},
        options={"num_warps": 4, "num_stages": 2},
    ),
    "matmul_tile_fp16": KernelSpec(
        name="matmul_tile_fp16",
        description="Single 16x16x16 FP16 dot-product tile that is easy to track into tensor-core PTX.",
        fn=matmul_tile_fp16,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "c_ptr": "*fp32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr",
        },
        constexprs={"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16},
        options={"num_warps": 4, "num_stages": 2},
    ),
    "tiled_gemm_fp16": KernelSpec(
        name="tiled_gemm_fp16",
        description="Multi-CTA FP16 GEMM with program_id tile mapping and a loop-carried K reduction.",
        fn=tiled_gemm_fp16,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "c_ptr": "*fp32",
            "m_size": "i32",
            "n_size": "i32",
            "k_size": "i32",
            "stride_am": "i32",
            "stride_ak": "i32",
            "stride_bk": "i32",
            "stride_bn": "i32",
            "stride_cm": "i32",
            "stride_cn": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr",
        },
        constexprs={"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32},
        options={"num_warps": 4, "num_stages": 2},
    ),
}


def parse_target(target: str | None) -> GPUTarget:
    if not target:
        return DEFAULT_TARGET
    backend, arch, warp_size = target.split(":")
    parsed_arch = int(arch) if backend == "cuda" else arch
    return GPUTarget(backend, parsed_arch, int(warp_size))
