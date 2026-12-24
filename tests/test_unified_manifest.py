"""Tests for the unified --manifest dataset interface (C++ and Python engines)."""

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
import openvino as ov
from openvino import opset13 as ops

BINARY = os.environ.get("OVBENCH_BINARY")
REPO = Path(__file__).resolve().parents[1]
MODEL = "dinov3-convnext-tiny-pretrain-lvd1689m"
BACKENDS = ("cpp", "python")


def _write_tensor(path, array):
    array = np.ascontiguousarray(array, dtype="<f4")
    data = array.tobytes()
    path.write_bytes(data)
    return {
        "file": path.name,
        "dtype": "f32",
        "shape": list(array.shape),
        "bytes": len(data),
        "md5": hashlib.md5(data).hexdigest(),
    }


def _write_png(path):
    width = height = 4
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" +
        chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
        chunk(b"IDAT", zlib.compress(raw)) +
        chunk(b"IEND", b""))


@unittest.skipUnless(BINARY, "Set OVBENCH_BINARY to run engine integration tests")
class UnifiedManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="unified-manifest-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.models = self.root / "models"
        self.folder = self.models / MODEL
        self.folder.mkdir(parents=True)
        self.run_id = 0

    def _create_image_ir(self, constant=False):
        x = ops.parameter([1, 3, 224, 224], np.float32, name="pixel_values")
        average = ops.reduce_mean(x, ops.constant([1, 2, 3], np.int64), False)
        value = ops.multiply(average, ops.constant(np.float32(0 if constant else 1)))
        if constant:
            value = ops.add(value, ops.constant(np.float32(1)))
        output = ops.broadcast(value, ops.constant([1, 1, 768], np.int64))
        output.output(0).set_names({"features"})
        ov.serialize(ov.Model([output], [x]), str(self.folder / f"{MODEL}.xml"))

    def _create_tiny_ir(self):
        path = self.models / "tiny.xml"
        x = ops.parameter([1, 2], np.float32, name="x")
        output = ops.add(x, ops.constant(np.float32(0)))
        output.output(0).set_names({"y"})
        ov.serialize(ov.Model([output], [x]), str(path))
        return path

    def _run(self, backend, args):
        self.run_id += 1
        output = self.root / f"report_{self.run_id}"
        environment = dict(os.environ)
        if backend == "cpp":
            command = [BINARY, *map(str, args), "--output", str(output)]
        else:
            environment["OVBENCH_PYTHON"] = sys.executable
            command = [str(REPO / "ov_bench"), "--backend", "python",
                       *map(str, args), "--output", str(output)]
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=120, env=environment)
        report = output / "results.json"
        payload = json.loads(report.read_text()) if report.exists() else None
        return result, payload

    def _common(self):
        return ["--threads", "2", "--warmup", "0", "--iterations", "1",
                "--cpu-pinning", "NO", "--perf-count", "NO"]

    def test_prepared_manifest_runs_without_prepared_flag(self):
        self._create_image_ir()
        descriptor = _write_tensor(self.root / "input.bin",
                                   np.ones((1, 3, 224, 224), dtype=np.float32))
        output = _write_tensor(self.root / "output.bin",
                               np.ones((1, 1, 768), dtype=np.float32))
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1, "reference_backend": "test", "models": [{
                "model": MODEL,
                "samples": [{
                    "image": "sample_0",
                    "input": descriptor,
                    "outputs": [output],
                }],
            }],
        }))
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                result, payload = self._run(backend, [
                    "--model-root", self.models, "--model", MODEL,
                    "--manifest", manifest, "--mode", "all",
                    "--precisions", "FP32", "--rounds", "2",
                    *self._common(),
                ])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(payload["status"], "PASS")
                self.assertTrue(payload["prepared_inputs"])
                case = payload["cases"][0]
                self.assertEqual(case["image_count"], 1)
                self.assertEqual(case["accuracy"]["passed_images"], 1)

    def test_image_reference_manifest_runs_without_prepared_flag(self):
        self._create_image_ir(constant=True)
        images = self.root / "images"
        images.mkdir()
        _write_png(images / "sample.png")
        reference = _write_tensor(self.root / "output.bin",
                                  np.ones((1, 1, 768), dtype=np.float32))
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1, "reference_backend": "test", "models": [{
                "model": MODEL,
                "samples": [{
                    "image": "sample.png",
                    "outputs": [reference],
                }],
            }],
        }))
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                result, payload = self._run(backend, [
                    "--model-root", self.models, "--model", MODEL,
                    "--images", images, "--manifest", manifest,
                    "--mode", "accuracy", "--precisions", "FP32",
                    *self._common(),
                ])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(payload["status"], "PASS")
                self.assertFalse(payload["prepared_inputs"])
                self.assertEqual(payload["cases"][0]["accuracy"]["passed_images"], 1)

    def test_model_file_manifest_runs_without_prepared_flag(self):
        model_file = self._create_tiny_ir()
        descriptor = _write_tensor(self.root / "input.bin",
                                   np.zeros((1, 2), dtype=np.float32))
        output = _write_tensor(self.root / "output.bin",
                               np.zeros((1, 2), dtype=np.float32))
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1, "reference_backend": "test", "models": [{
                "model": "tiny",
                "samples": [{
                    "image": "sample_0",
                    "inputs": [{"name": "x", **descriptor}],
                    "outputs": [output],
                }],
            }],
        }))
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                result, payload = self._run(backend, [
                    "--model-file", model_file, "--manifest", manifest,
                    "--mode", "all", "--precisions", "FP32", "--rounds", "2",
                    *self._common(),
                ])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(payload["status"], "PASS")
                self.assertTrue(payload["prepared_inputs"])

    def test_prepared_flag_is_rejected(self):
        self._create_image_ir()
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1, "models": [{
                "model": MODEL, "samples": [{"image": "sample_0"}],
            }],
        }))
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                result, _ = self._run(backend, [
                    "--model-root", self.models, "--model", MODEL,
                    "--manifest", manifest, "--mode", "accuracy",
                    "--precisions", "FP32", "--prepared-inputs",
                ])
                self.assertEqual(result.returncode, 2)
                self.assertIn("--prepared-inputs", result.stderr)


if __name__ == "__main__":
    unittest.main()
