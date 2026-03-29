from __future__ import annotations

import argparse
import json
from pathlib import Path

import triton
from triton.compiler import ASTSource

from .environment import default_artifacts_dir
from .kernels import KERNELS, parse_target

DEFAULT_OUTPUT = default_artifacts_dir()
TEXT_STAGE_FILENAMES = {
    "ttir": "ttir.mlir",
    "ttgir": "ttgir.mlir",
    "llir": "llir.ll",
    "ptx": "ptx.ptx",
}


def dump_kernel(name: str, target_str: str | None, output_dir: Path) -> Path:
    spec = KERNELS[name]
    target = parse_target(target_str)
    src = ASTSource(fn=spec.fn, signature=spec.signature, constexprs=spec.constexprs)
    compiled = triton.compile(src=src, target=target, options=spec.options)

    kernel_dir = output_dir / spec.name
    kernel_dir.mkdir(parents=True, exist_ok=True)

    for stage, filename in TEXT_STAGE_FILENAMES.items():
        (kernel_dir / filename).write_text(compiled.asm[stage])
    (kernel_dir / "cubin.bin").write_bytes(compiled.asm["cubin"])

    metadata = {
        "kernel": spec.name,
        "description": spec.description,
        "target": {
            "backend": target.backend,
            "arch": target.arch,
            "warp_size": target.warp_size,
        },
        "signature": spec.signature,
        "constexprs": spec.constexprs,
        "options": spec.options,
        "compiled_metadata": compiled.metadata._asdict(),
    }
    (kernel_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=vars))
    return kernel_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Triton kernels and dump each built-in stage.")
    parser.add_argument("--kernel", choices=["all", *KERNELS], default="all")
    parser.add_argument("--target", default=None, help="Target as backend:arch:warp_size. Default: cuda:86:32.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    names = list(KERNELS) if args.kernel == "all" else [args.kernel]
    for name in names:
        kernel_dir = dump_kernel(name, args.target, args.output_dir)
        print(f"{name}: wrote artifacts to {kernel_dir}")


if __name__ == "__main__":
    main()
