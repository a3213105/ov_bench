"""Regression tests for the unified summary merge script."""

import csv
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MULTI_HEADER = (
    "suite\tmodel\tprecision\truntime\tbatch\tinstances\tthreads_per_instance\t"
    "warmup\titerations\tinstances_completed\ttotal_throughput_fps\t"
    "throughput_per_instance_fps\tmax_instance_p99_ms\tstatus\ttaskset_bind\t"
    "hyper_threading\tbase_threads_per_instance\tduration_seconds\t"
    "total_timed_inferences\tsync_start\tmean_ms\tmax_instance_elapsed_seconds\t"
    "input_samples_per_instance\tresult_dir\n"
)


class SummaryShellTests(unittest.TestCase):
    def setUp(self):
        if shutil.which("bash") is None:
            self.skipTest("bash is not available")
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run_dir = Path(self.temporary.name) / "run"
        self.run_dir.mkdir(parents=True)

    def _run_summary(self):
        result = subprocess.run(
            ["bash", str(REPO / "tools/ov_bench_summary.sh"),
             "--run-dir", str(self.run_dir)],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.run_dir / "summary_all.tsv").open() as handle:
            return list(csv.DictReader(handle, delimiter="\t"))

    def _write_multi(self, row):
        with (self.run_dir / "multi_instance_summary.tsv").open("w") as handle:
            handle.write(MULTI_HEADER)
            handle.write(row)

    def test_iterations_mode_is_not_misclassified_as_duration(self):
        self._write_multi(
            "generic\tmodel.onnx\tFP32\tonnx\t0\t2\t1\t0\t2\t2\t100\t50\t"
            "1.2\tPASS\t0\tNO\t1\tN/A\t4\t0\t1.1\t0.1\t10\t/tmp/result\n")
        rows = self._run_summary()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["runtime"], "onnx")
        self.assertEqual(row["measurement_mode"], "iterations")
        self.assertEqual(row["iterations"], "2")
        self.assertEqual(row["duration_seconds"], "N/A")
        self.assertEqual(row["throughput_basis"], "inference_only")
        self.assertEqual(row["accuracy_passed"], "N/A")

    def test_duration_mode_via_legacy_summary_infers_runtime_from_path(self):
        legacy_header = MULTI_HEADER.replace("\truntime", "")
        legacy_row = (
            "generic\tmodel.onnx\tFP32\t0\t2\t1\t0\tN/A\t2\t100\t50\t"
            "1.2\tPASS\t0\tNO\t1\t2.5\t4\t0\t1.1\t2.5\t10\t"
            "/tmp/run/runtime_torch/i2/FP32/sync_0\n")
        with (self.run_dir / "multi_instance_summary.tsv").open("w") as handle:
            handle.write(legacy_header)
            handle.write(legacy_row)
        rows = self._run_summary()
        row = rows[0]
        self.assertEqual(row["runtime"], "torch")
        self.assertEqual(row["measurement_mode"], "duration")
        self.assertEqual(row["iterations"], "N/A")
        self.assertEqual(row["duration_seconds"], "2.5")
        self.assertEqual(row["throughput_basis"], "wall_clock")


if __name__ == "__main__":
    unittest.main()
