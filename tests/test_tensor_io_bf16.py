"""Regression tests for BF16 tensor storage/numeric semantics."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from ov_bench import tensor_io  # noqa: E402


class Bf16TensorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_roundtrip_encodes_true_bf16_values(self):
        values = np.array([1.0, -2.5, 0.1], dtype=np.float32)
        tensor = tensor_io.from_numpy(values, "bf16", shape=[values.size])
        decoded = tensor_io.to_numpy(tensor)
        self.assertEqual(float(decoded[0]), 1.0)
        self.assertEqual(float(decoded[1]), -2.5)
        self.assertAlmostEqual(float(decoded[2]), 0.10009765625, places=7)
        bits = np.asarray(tensor.data).reshape(-1).view(np.uint16)
        self.assertEqual(int(bits[0]), 0x3F80)
        self.assertEqual(int(bits[1]), 0xC020)

    def test_tensor_info_uses_raw_bf16_bytes(self):
        tensor = tensor_io.from_numpy(np.array([1.0, 2.0], np.float32),
                                      "bf16", shape=[2])
        info = tensor_io.tensor_info(tensor)
        raw = np.asarray(tensor.data).reshape(-1).view(np.uint16).tobytes()
        self.assertEqual(info["dtype"], "bf16")
        self.assertEqual(info["bytes"], 4)
        self.assertEqual(info["md5"], __import__("hashlib").md5(raw).hexdigest())
        self.assertTrue(info["finite"])

        inf_tensor = tensor_io.from_numpy(np.array([np.inf], np.float32),
                                          "bf16", shape=[1])
        self.assertFalse(tensor_io.tensor_info(inf_tensor)["finite"])

    def test_bf16_inference_and_save_load_preserve_bits(self):
        parameter = ops.parameter([2], ov.Type.f32, name="x")
        converted = ops.convert(parameter, ov.Type.bf16)
        compiled = ov.Core().compile_model(ov.Model([converted], [parameter]),
                                           "CPU")
        request = compiled.create_infer_request()
        request.set_input_tensor(tensor_io.from_numpy(
            np.array([1.0, -2.5], np.float32), "f32", [2]))
        request.infer()
        output = request.get_output_tensor(0)
        self.assertEqual(tensor_io.element_type_of(output), "bf16")
        self.assertEqual(float(tensor_io.to_numpy(output)[0]), 1.0)
        self.assertEqual(float(tensor_io.to_numpy(output)[1]), -2.5)

        path = self.root / "bf16.bin"
        saved = tensor_io.save_tensor(output, str(path))
        self.assertEqual(os.path.getsize(path), 4)
        loaded = tensor_io.load_tensor({
            "dtype": "bf16", "shape": [2], "file": "bf16.bin",
            "bytes": saved["bytes"], "md5": saved["md5"],
            "finite": saved["finite"],
        }, str(self.root))
        self.assertEqual(tensor_io.tensor_info(loaded)["md5"], saved["md5"])
        self.assertEqual(tensor_io.compare_outputs(output, loaded)["status"],
                         "PASS")


if __name__ == "__main__":
    unittest.main()
