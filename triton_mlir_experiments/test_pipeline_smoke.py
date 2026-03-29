from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from .dump_pipeline import dump_kernel
from .kernels import DEFAULT_TARGET
from .lower_ttgir import lower_ttgir


class PipelineSmokeTest(unittest.TestCase):

    def test_vec_add_frontend_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            kernel_dir = dump_kernel("vec_add", None, out_dir)
            ttir = (kernel_dir / "ttir.mlir").read_text()
            ttgir = (kernel_dir / "ttgir.mlir").read_text()
            ptx = (kernel_dir / "ptx.ptx").read_text()
            self.assertIn("tt.func", ttir)
            self.assertIn("tt.load", ttir)
            self.assertIn("ttg.", ttgir)
            self.assertIn(".visible .entry", ptx)

    def test_matmul_backhalf_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            kernel_dir = dump_kernel("matmul_tile_fp16", None, out_dir)
            llvm_dialect_mlir, llvm_ir, ptx, _ = lower_ttgir(kernel_dir / "ttgir.mlir", DEFAULT_TARGET, None, None, 2)
            self.assertIn("llvm.func", llvm_dialect_mlir)
            self.assertIn("define", llvm_ir)
            self.assertIn(".visible .entry", ptx)

    def test_tiled_gemm_contains_loop_and_program_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            kernel_dir = dump_kernel("tiled_gemm_fp16", None, out_dir)
            ttir = (kernel_dir / "ttir.mlir").read_text()
            ttgir = (kernel_dir / "ttgir.mlir").read_text()
            ptx = (kernel_dir / "ptx.ptx").read_text()
            llvm_dialect_mlir, _, _, _ = lower_ttgir(kernel_dir / "ttgir.mlir", DEFAULT_TARGET, None, None, 2)
            self.assertIn("tt.get_program_id", ttir)
            self.assertIn("scf.for", ttgir)
            self.assertIn(".visible .entry", ptx)
            self.assertIn("nvvm.read.ptx.sreg.ctaid.x", llvm_dialect_mlir)


if __name__ == "__main__":
    unittest.main()
