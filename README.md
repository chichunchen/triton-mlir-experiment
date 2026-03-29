# Triton MLIR Experiments

This directory is now intended to be its own Git repo. It contains a small
learning playground for tracing Triton from Python kernels into TTIR, TTGIR,
LLVM IR, and PTX, plus a few CUDA runtime samples that correlate the generated
artifacts with real execution.

The current examples were validated on an RTX 3080 class target (`cuda:86:32`).

## Repo Layout

- [`triton_mlir_experiments`](/home/chichunchen/workspace/triton_experiment/experiments/triton_mlir_experiments): Python package with the dump, replay, and runtime entrypoints
- [`setup.sh`](/home/chichunchen/workspace/triton_experiment/experiments/setup.sh): creates a local venv and installs Triton from source
- [`run.sh`](/home/chichunchen/workspace/triton_experiment/experiments/run.sh): one-command workflow runner
- `artifacts/`: generated TTIR, TTGIR, LLVM, and PTX outputs

## Quick Start

If this repo is still nested inside a Triton checkout, use the parent checkout:

```bash
cd experiments
./setup.sh --triton-src .. --triton-home ..
./run.sh --refresh-artifacts
```

If this repo is cloned on its own, `./setup.sh` will clone Triton into
`.vendor/triton` at the pinned ref recorded in [`triton.version`](/home/chichunchen/workspace/triton_experiment/experiments/triton.version).

`setup.sh` writes `.triton-experiments.env`, which records the Triton source
path and the venv path for later runs.

`--triton-home ..` is only for the nested/local case where you want to reuse an
already-populated Triton cache. For a standalone published checkout, the default
repo-local `TRITON_HOME` is the right choice.

## What The Driver Runs

[`run.sh`](/home/chichunchen/workspace/triton_experiment/experiments/run.sh) dispatches to
[`triton_mlir_experiments.run_all`](/home/chichunchen/workspace/triton_experiment/experiments/triton_mlir_experiments/run_all.py),
which runs:

- the compile-only smoke tests,
- the stage dump pipeline,
- the TTGIR replay step,
- the CUDA runtime samples for `vec_add`, `matmul_tile_fp16`, and `tiled_gemm_fp16`.

Useful flags:

- `--skip-tests`
- `--skip-runtime`
- `--refresh-artifacts`

## Manual Workflow

All commands below assume you are in this repo root after running `./setup.sh`.

```bash
source ./.triton-experiments.env
```

Compile-only smoke test:

```bash
.venv/bin/python -m unittest triton_mlir_experiments.test_pipeline_smoke -v
```

Dump Triton's built-in compile stages:

```bash
.venv/bin/python -m triton_mlir_experiments.dump_pipeline
```

Replay the back half of the CUDA pipeline from a dumped TTGIR file:

```bash
.venv/bin/python -m triton_mlir_experiments.lower_ttgir \
  --ttgir artifacts/matmul_tile_fp16/ttgir.mlir
```

Run the CUDA samples directly:

```bash
.venv/bin/python -m triton_mlir_experiments.run_vec_add
.venv/bin/python -m triton_mlir_experiments.run_matmul_tile --refresh-artifacts
.venv/bin/python -m triton_mlir_experiments.run_tiled_gemm --refresh-artifacts
```

Artifacts land under `artifacts/<kernel>/`:

- `ttir.mlir`: Triton frontend IR (`tt.*` ops)
- `ttgir.mlir`: Triton GPU dialect IR (`ttg.*`, `ttng.*`, layout attributes)
- `llir.ll`: LLVM textual IR returned by `triton.compile(...).asm["llir"]`
- `ptx.ptx`: PTX returned by `triton.compile(...).asm["ptx"]`
- `cubin.bin`: assembled binary from `ptxas`

Useful quick checks:

```bash
rg 'tt\\.load|tt\\.store|arith\\.' artifacts/vec_add/ttir.mlir
rg 'ttg\\.|ttng\\.|dot' artifacts/matmul_tile_fp16/ttgir.mlir
rg 'mma|ldmatrix|wmma' artifacts/matmul_tile_fp16/ptx.ptx
rg 'tt.get_program_id|scf.for|tt.dot' artifacts/tiled_gemm_fp16/ttir.mlir artifacts/tiled_gemm_fp16/ttgir.mlir
```

## Manual CLI Lowering

For pass-by-pass `triton-opt` work, derive the tool paths from the configured
Triton checkout instead of hardcoding them:

```bash
BUILD_DIR=$(cd "$TRITON_SRC" && PYTHONPATH="./python" python3 -c 'from build_helpers import get_cmake_dir; print(get_cmake_dir())')
LLVM_BIN=$(find "$PWD/.triton/llvm" -path '*/bin' -type d | head -n 1)

"$TRITON_SRC/$BUILD_DIR/bin/triton-opt" artifacts/matmul_tile_fp16/ttgir.mlir \
  --allocate-shared-memory-nv='compute-capability=86 ptx-version=80' \
  --convert-triton-gpu-to-llvm='compute-capability=86 ptx-version=80' \
  --convert-nv-gpu-to-llvm \
  -o /tmp/triton_manual_llvm_dialect.mlir

"$LLVM_BIN/mlir-translate" --mlir-to-llvmir /tmp/triton_manual_llvm_dialect.mlir \
  > /tmp/triton_manual_llvm.ll

"$LLVM_BIN/opt" -O3 -S /tmp/triton_manual_llvm.ll -o /tmp/triton_manual_llvm.opt.ll

"$LLVM_BIN/llc" -mtriple nvptx64-nvidia-cuda -mcpu=sm_86 -mattr=+ptx80 \
  /tmp/triton_manual_llvm.opt.ll -o /tmp/triton_manual.ptx
```

## Backend Cross-References

The replay path depends on Triton's NVIDIA backend implementation in
`third_party/nvidia/backend/compiler.py`.

Useful upstream tests to compare against:

- `test/Conversion/tritongpu_to_ptx.mlir`
- `test/Conversion/tritonnvidiagpu_to_llvm.mlir`
