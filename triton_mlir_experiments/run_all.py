from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run_step(name: str, args: list[str], env: dict[str, str]) -> None:
    print(f"\n== {name} ==", flush=True)
    print(" ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=REPO_ROOT, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the current Triton learning/experiment workflow from one command.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip the compile-only smoke tests.")
    parser.add_argument("--skip-runtime", action="store_true", help="Skip GPU runtime samples.")
    parser.add_argument("--refresh-artifacts", action="store_true",
                        help="Refresh dumped TTIR/TTGIR/LLVM/PTX artifacts during runtime samples.")
    args = parser.parse_args()

    env = dict(os.environ)
    env.setdefault("TRITON_HOME", str(REPO_ROOT / ".triton"))

    if not args.skip_tests:
        run_step(
            "Smoke Tests",
            [PYTHON, "-m", "unittest", "triton_mlir_experiments.test_pipeline_smoke", "-v"],
            env,
        )

    run_step(
        "Dump Pipeline",
        [PYTHON, "-m", "triton_mlir_experiments.dump_pipeline"],
        env,
    )

    run_step(
        "Replay TTGIR Back-End",
        [
            PYTHON,
            "-m",
            "triton_mlir_experiments.lower_ttgir",
            "--ttgir",
            "artifacts/matmul_tile_fp16/ttgir.mlir",
        ],
        env,
    )

    if not args.skip_runtime:
        vec_add_cmd = [PYTHON, "-m", "triton_mlir_experiments.run_vec_add"]
        matmul_cmd = [PYTHON, "-m", "triton_mlir_experiments.run_matmul_tile"]
        tiled_gemm_cmd = [PYTHON, "-m", "triton_mlir_experiments.run_tiled_gemm"]
        if args.refresh_artifacts:
            matmul_cmd.append("--refresh-artifacts")
            tiled_gemm_cmd.append("--refresh-artifacts")

        run_step("Runtime VecAdd", vec_add_cmd, env)
        run_step("Runtime Matmul Tile", matmul_cmd, env)
        run_step("Runtime Tiled GEMM", tiled_gemm_cmd, env)


if __name__ == "__main__":
    main()
