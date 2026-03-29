from __future__ import annotations

import argparse
import json
from pathlib import Path

from triton._C.libtriton import ir, llvm, nvidia, passes
from triton.backends.compiler import GPUTarget

from .environment import default_artifacts_dir, ensure_triton_source_on_path
from .kernels import DEFAULT_TARGET, parse_target

ensure_triton_source_on_path()

from third_party.nvidia.backend.compiler import (  # noqa: E402
    CUDABackend,
    get_features,
    get_ptx_version_from_options,
    sm_arch_from_capability,
)


DEFAULT_INPUT = default_artifacts_dir() / "matmul_tile_fp16" / "ttgir.mlir"


def lower_ttgir(ttgir_path: Path, target: GPUTarget, num_warps: int | None, num_ctas: int | None,
                num_stages: int) -> tuple[str, str, str, dict[str, object]]:
    backend = CUDABackend(target)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    mod = ir.parse_mlir_module(str(ttgir_path), context)
    mod.context = context

    options_dict = {"num_stages": num_stages}
    if num_warps is not None:
        options_dict["num_warps"] = num_warps
    else:
        parsed_num_warps = mod.get_int_attr("ttg.num-warps")
        if parsed_num_warps is not None:
            options_dict["num_warps"] = parsed_num_warps
    if num_ctas is not None:
        options_dict["num_ctas"] = num_ctas
    else:
        parsed_num_ctas = mod.get_int_attr("ttg.num-ctas")
        if parsed_num_ctas is not None:
            options_dict["num_ctas"] = parsed_num_ctas

    options = backend.parse_options(options_dict)
    capability = target.arch
    ptx_version = get_ptx_version_from_options(options, target.arch)

    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.ttgpuir.add_combine_tensor_select_and_if(pm)
    passes.ttgpuir.add_allocate_warp_groups(pm)
    passes.convert.add_scf_to_cf(pm)
    passes.gluon.add_inliner(pm)
    nvidia.passes.ttgpuir.add_allocate_shared_memory_nv(pm, capability, ptx_version)
    nvidia.passes.ttnvgpuir.add_allocate_tensor_memory(pm)
    nvidia.passes.ttnvgpuir.add_check_matmul_two_cta(pm)
    passes.ttgpuir.add_allocate_global_scratch_memory(pm)
    nvidia.passes.ttnvgpuir.add_proxy_fence_insertion(pm, capability)
    nvidia.passes.ttgpuir.add_to_llvmir(pm, capability, ptx_version)
    passes.ttgpuir.add_canonicalize_llvm_ir(pm)
    passes.common.add_cse(pm)
    nvidia.passes.ttnvgpuir.add_warp_specialize_to_llvm(pm)
    nvidia.passes.ttnvgpuir.add_nvgpu_to_llvm(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    passes.convert.add_nvvm_to_llvm(pm)
    passes.llvmir.add_di_scope(pm)
    pm.run(mod, "experiments.lower_ttgir")

    llvm_dialect_mlir = str(mod)

    llvm.init_targets()
    llvm_context = llvm.context()
    llvm_mod = llvm.to_module(mod, llvm_context)
    proc = sm_arch_from_capability(capability)
    triple = "nvptx64-nvidia-cuda"
    features = get_features(options, target.arch)
    nvidia.set_short_ptr()
    llvm.attach_datalayout(llvm_mod, triple, proc, features)
    if options.enable_reflect_ftz:
        nvidia.set_nvvm_reflect_ftz(llvm_mod)
    if options.extern_libs and nvidia.has_extern_deps(llvm_mod):
        paths = [path for (_, path) in options.extern_libs]
        llvm.link_extern_libs(llvm_mod, paths)
    llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3)
    llvm_ir = str(llvm_mod)
    ptx = llvm.translate_to_asm(llvm_ir, triple, proc, features, ["nvptx-mad-wide-opt"], options.enable_fp_fusion,
                                False)

    replay_metadata = {
        "target": {
            "backend": target.backend,
            "arch": target.arch,
            "warp_size": target.warp_size,
        },
        "options": options.__dict__,
        "ptx_version": ptx_version,
        "ttgir_path": str(ttgir_path),
    }
    return llvm_dialect_mlir, llvm_ir, ptx, replay_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Triton's CUDA back-end starting from a TTGIR file.")
    parser.add_argument("--ttgir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--target", default=None, help="Target as backend:arch:warp_size. Default: cuda:86:32.")
    parser.add_argument("--num-warps", type=int, default=None, help="Override ttg.num-warps when replaying.")
    parser.add_argument("--num-ctas", type=int, default=None, help="Override ttg.num-ctas when replaying.")
    parser.add_argument("--num-stages", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    target = parse_target(args.target) if args.target else DEFAULT_TARGET
    input_path = args.ttgir.resolve()
    output_dir = args.output_dir or input_path.parent / "replayed"
    output_dir.mkdir(parents=True, exist_ok=True)

    llvm_dialect_mlir, llvm_ir, ptx, replay_metadata = lower_ttgir(
        input_path,
        target,
        args.num_warps,
        args.num_ctas,
        args.num_stages,
    )

    (output_dir / "llvm_dialect.mlir").write_text(llvm_dialect_mlir)
    (output_dir / "llvm.ll").write_text(llvm_ir)
    (output_dir / "ptx.ptx").write_text(ptx)
    (output_dir / "metadata.json").write_text(json.dumps(replay_metadata, indent=2, sort_keys=True, default=vars))
    print(f"replayed {input_path} into {output_dir}")


if __name__ == "__main__":
    main()
