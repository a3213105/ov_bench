"""Tests for the --dynamic-shape (no static reshape) option."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from ov_bench.application import find_model, load_model  # noqa: E402
from ov_bench.engine import parse  # noqa: E402
from ov_bench.utils import OVBError  # noqa: E402

MODEL = "dinov3-convnext-tiny-pretrain-lvd1689m"


def _create_dynamic_ir(folder):
    x = ops.parameter([-1, 3, -1, -1], np.float32, name="pixel_values")
    average = ops.reduce_mean(x, ops.constant([1, 2, 3], np.int64), False)
    output = ops.broadcast(average, ops.constant([1, 1, 768], np.int64))
    output.output(0).set_names({"features"})
    folder.mkdir(parents=True, exist_ok=True)
    ov.serialize(ov.Model([output], [x]), str(folder / (MODEL + ".xml")))


class DynamicShapeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.models = self.root / "models"
        _create_dynamic_ir(self.models / MODEL)
        self.spec = find_model(MODEL)

    def test_default_keeps_static_reshape(self):
        model = load_model(self.spec, str(self.models))
        shape = model.input(0).get_partial_shape()
        self.assertTrue(shape.is_static)
        self.assertEqual(list(shape.get_shape()), [1, 3, 224, 224])

    def test_dynamic_shape_skips_reshape(self):
        model = load_model(self.spec, str(self.models), dynamic_shape=True)
        shape = model.input(0).get_partial_shape()
        self.assertFalse(shape.is_static)
        self.assertFalse(shape[2].is_static)
        self.assertFalse(shape[3].is_static)

    def test_parse_accepts_dynamic_shape(self):
        options = parse(["ov_bench", "--model-root", str(self.models),
                         "--output", str(self.root / "report"), "--images",
                         str(self.root), "--dynamic-shape"])
        self.assertIsNot(options, "help")
        self.assertTrue(options.dynamic_shape)

    def test_parse_rejects_static_batch_and_native_runtime(self):
        base = ["ov_bench", "--model-root", str(self.models), "--output",
                str(self.root / "report"), "--images", str(self.root)]
        with self.assertRaises(OVBError) as error:
            parse(base + ["--dynamic-shape", "--batch", "1"])
        self.assertIn("dynamic-shape", str(error.exception))
        with self.assertRaises(OVBError) as error:
            parse(["ov_bench", "--model-file", str(self.root / "m.onnx"),
                   "--runtime", "onnx", "--mode", "performance",
                   "--model-root", str(self.models), "--output",
                   str(self.root / "report"), "--dynamic-shape"])
        self.assertIn("dynamic-shape", str(error.exception))


if __name__ == "__main__":
    unittest.main()
