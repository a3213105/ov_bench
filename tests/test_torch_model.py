"""Tests for generic ``--model-file`` PyTorch model loading (Python backend)."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import warnings

import openvino as ov

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from ov_bench.torch_model import (hf_model_dir, is_torch_model_path,
                                  load_torch_model, torch_input_dtypes)

try:
    import torch as _TORCH
    class AddOneModule(_TORCH.nn.Module):
        def forward(self, x):
            return x + 1.0

    class DTypeModule(_TORCH.nn.Module):
        def forward(self, x, mask, idx):
            return x + idx.to(x.dtype) + mask.to(x.dtype)

    class AnnotatedModule(_TORCH.nn.Module):
        def forward(self, x: _TORCH.FloatTensor,
                    mask: _TORCH.BoolTensor,
                    idx: _TORCH.IntTensor,
                    scale: _TORCH.DoubleTensor):
            return x

    class OptionalInputModule(_TORCH.nn.Module):
        def forward(self, x, mask=None):
            return x + (mask if mask is not None else 0)

    class OptionalInputsModule(_TORCH.nn.Module):
        def forward(self, x=None, mask=None):
            return (x if x is not None else 0) + (mask if mask is not None else 0)
except Exception:
    _TORCH = None
    AddOneModule = None
    DTypeModule = None
    AnnotatedModule = None
    OptionalInputModule = None
    OptionalInputsModule = None


def _torch():
    return _TORCH


def _ensure_jit_helpers(torch):
    for name, module_name in (("trace", "_trace"), ("save", "_serialization")):
        if hasattr(torch.jit, name):
            continue
        try:
            module = __import__("torch.jit." + module_name, fromlist=[name])
            setattr(torch.jit, name, getattr(module, name))
        except Exception:
            pass


class TorchModelLoadingTests(unittest.TestCase):
    def setUp(self):
        self.torch = _torch()
        if self.torch is None:
            self.skipTest("PyTorch is not installed")
        _ensure_jit_helpers(self.torch)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

        self.module = AddOneModule().eval()
        self.example = self.torch.zeros(1, 3, 8, 8)
        warnings.filterwarnings("ignore", category=FutureWarning)

    def _traced_file(self):
        scripted = self.torch.jit.trace(self.module, self.example)
        path = self.root / "add_one_traced.pt"
        self.torch.jit.save(scripted, str(path))
        return path

    def test_detects_torch_paths(self):
        self.assertTrue(is_torch_model_path(self.root / "model.pt"))
        self.assertTrue(is_torch_model_path(self.root / "model.pth"))
        self.assertTrue(is_torch_model_path(self.root / "model.safetensors"))
        self.assertIsNone(hf_model_dir(self.root / "model.safetensors"))

        checkpoint = self.root / "hf_model"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text(json.dumps({"image_size": 224}))
        (checkpoint / "model.safetensors").write_bytes(b"")
        self.assertTrue(is_torch_model_path(checkpoint))
        self.assertTrue(is_torch_model_path(checkpoint / "model.safetensors"))
        self.assertEqual(hf_model_dir(checkpoint / "model.safetensors").resolve(),
                         checkpoint.resolve())
        ir_like = self.root / "ir_dir"
        ir_like.mkdir()
        (ir_like / "config.json").write_text(json.dumps({"image_size": 224}))
        (ir_like / "model.bin").write_bytes(b"")
        self.assertFalse(is_torch_model_path(ir_like))
        self.assertIsNone(hf_model_dir(ir_like))

    def test_loads_torchscript_with_explicit_input_shape(self):
        model = load_torch_model(self._traced_file(), {"x": [1, 3, 8, 8]})
        self.assertEqual(len(model.inputs), 1)
        names = set(model.input(0).get_names())
        self.assertIn("x", names)
        self.assertTrue(model.input(0).get_partial_shape().compatible(
            ov.PartialShape([1, 3, 8, 8])))

    def test_loads_pickled_module_with_explicit_input_shape(self):
        path = self.root / "add_one_pickled.pt"
        self.torch.save(self.module, path)
        model = load_torch_model(path, {"x": [1, 3, 8, 8]})
        self.assertEqual(len(model.inputs), 1)
        self.assertEqual(len(model.outputs), 1)

    def test_rejects_mismatched_single_input_name(self):
        with self.assertRaises(Exception) as error:
            load_torch_model(self._traced_file(), {"wrong_name": [1, 3, 8, 8]})
        self.assertIn("mismatch", str(error.exception))

    def test_rejects_missing_required_and_non_first_single_input(self):
        if OptionalInputModule is None:
            self.skipTest("PyTorch is not installed")
        path = self.root / "optional_input.pt"
        self.torch.save(OptionalInputModule().eval(), path)
        with self.assertRaises(Exception) as error:
            load_torch_model(path, {"mask": [2]})
        self.assertIn("missing input", str(error.exception))
        if OptionalInputsModule is None:
            return
        optional_path = self.root / "optional_inputs.pt"
        self.torch.save(OptionalInputsModule().eval(), optional_path)
        with self.assertRaises(Exception) as error:
            load_torch_model(optional_path, {"mask": [2]})
        self.assertIn("first forward parameter", str(error.exception))

    def test_dynamic_shape_argument_skips_default_reshape(self):
        model = load_torch_model(self._traced_file(), {"x": [1, 3, 8, 8]},
                                 dynamic_shape=True)
        self.assertTrue(model.input(0).get_partial_shape().compatible(
            ov.PartialShape([1, 3, 8, 8])))

    def test_infers_annotated_input_dtypes(self):
        module = AnnotatedModule().eval()
        self.assertEqual(torch_input_dtypes(module, self.torch), {
            "x": "f32", "mask": "boolean", "idx": "i32", "scale": "f64"})

    def test_native_torch_input_dtype_overrides(self):
        if DTypeModule is None:
            self.skipTest("PyTorch is not installed")
        module = DTypeModule().eval()
        example = (self.torch.zeros(1, 2),
                   self.torch.zeros(1, 2, dtype=self.torch.bool),
                   self.torch.zeros(1, 2, dtype=self.torch.int64))
        traced = self.torch.jit.trace(module, example)
        path = self.root / "dtype_model.pt"
        self.torch.jit.save(traced, str(path))
        output = self.root / "dtype_baseline"
        result = self._run_cli(
            "--model-file", str(path),
            "--input-shape", "x=1,2", "--input-shape", "mask=1,2",
            "--input-shape", "idx=1,2",
            "--input-dtype", "mask=bool", "--input-dtype", "idx=int64",
            "--runtime", "torch", "--mode", "performance",
            "--iterations", "1", "--warmup", "0", "--threads", "2",
            "--cpu-pinning", "NO", "--perf-count", "NO",
            "--no-performance-output-files", "--output", str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((output / "results.json").read_text())
        dtypes = {entry["names"][0]: entry["dtype"]
                  for entry in report["input_analysis"]["inputs"]}
        self.assertEqual(dtypes, {"x": "f32", "mask": "boolean", "idx": "i64"})

    def _run_cli(self, *extra):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(REPO / "python") + (
            os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
        return subprocess.run(
            [sys.executable, "-m", "ov_bench", *extra],
            env=environment, capture_output=True, text=True, timeout=120)

    def test_engine_cli_accepts_torch_model_file(self):
        path = self._traced_file()
        output = self.root / "report"
        result = self._run_cli(
            "--model-file", str(path), "--input-shape", "x=1,3,8,8",
            "--mode", "performance", "--precisions", "FP32",
            "--iterations", "1", "--warmup", "0", "--threads", "2",
            "--cpu-pinning", "NO", "--perf-count", "NO", "--output", str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((output / "results.json").read_text())
        self.assertEqual(report["cases"][0]["status"], "PASS")
        self.assertIn("pytorch", report["cases"][0]["ir"])
        self.assertIn("pytorch_md5", report["cases"][0]["ir"])

    def test_native_torch_performance_baseline(self):
        path = self._traced_file()
        output = self.root / "torch_baseline"
        result = self._run_cli(
            "--model-file", str(path), "--input-shape", "x=1,3,8,8",
            "--runtime", "torch", "--mode", "performance",
            "--iterations", "2", "--warmup", "0", "--threads", "2",
            "--cpu-pinning", "NO", "--perf-count", "NO",
            "--no-performance-output-files", "--output", str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((output / "results.json").read_text())
        case = report["cases"][0]
        self.assertEqual(report["runtime"], "torch")
        self.assertEqual(case["runtime"], "torch")
        self.assertEqual(case["precision"], "FP32")
        self.assertEqual(case["framework"]["runtime"], "torch")
        self.assertEqual(case["performance"]["iterations"], 2)
        self.assertEqual(case["status"], "PASS")
        self.assertTrue((output / "summary.tsv").is_file())
        self.assertTrue((output / "add_one_traced" / "input_analysis.json").is_file())

    def test_native_torch_baseline_is_performance_only(self):
        path = self._traced_file()
        result = self._run_cli(
            "--model-file", str(path), "--input-shape", "x=1,3,8,8",
            "--runtime", "torch", "--mode", "accuracy",
            "--output", str(self.root / "rejected"))
        self.assertEqual(result.returncode, 2)
        result = self._run_cli(
            "--model-file", str(path), "--input-shape", "x=1,3,8,8",
            "--runtime", "torch", "--mode", "performance",
            "--precisions", "FP32,BF16", "--output", str(self.root / "rejected2"))
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
