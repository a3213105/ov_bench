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

from ov_bench.torch_model import hf_model_dir, is_torch_model_path, load_torch_model

try:
    import torch as _TORCH
    class AddOneModule(_TORCH.nn.Module):
        def forward(self, x):
            return x + 1.0
except Exception:
    _TORCH = None
    AddOneModule = None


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

    def test_engine_cli_accepts_torch_model_file(self):
        path = self._traced_file()
        output = self.root / "report"
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(REPO / "python") + (
            os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
        result = subprocess.run(
            [sys.executable, "-m", "ov_bench", "--model-file", str(path),
             "--input-shape", "x=1,3,8,8", "--mode", "performance",
             "--precisions", "FP32", "--iterations", "1", "--warmup", "0",
             "--threads", "2", "--cpu-pinning", "NO", "--perf-count", "NO",
             "--output", str(output)],
            env=environment, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((output / "results.json").read_text())
        self.assertEqual(report["cases"][0]["status"], "PASS")
        self.assertIn("pytorch", report["cases"][0]["ir"])
        self.assertIn("pytorch_md5", report["cases"][0]["ir"])


if __name__ == "__main__":
    unittest.main()
