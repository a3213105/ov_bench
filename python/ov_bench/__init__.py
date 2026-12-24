"""ov_bench Python backend: functional port of the native C++ ov_bench engine.

Covers the same user-visible surface (CLI flags, results.json / summary.tsv
layout, modes performance|accuracy|stability|all|preprocess|single|
random-accuracy|tolerance-search|self-test|compare-stability) so the shell
entrypoints under tools/ can drive it in place of the C++ binary
(selected with --backend python).

Porting notes (differences from the C++ engine, documented on purpose):
- Random inputs are generated with a numpy ``Generator`` whose seed is derived
  from (seed, model id). The distribution parameters match the C++ code
  (normal(0,0.1) float, uniform{0,1} integer, Bernoulli(0.75) boolean) but the
  streams are NOT bit-identical to the C++ mt19937_64 sequence. Reproducibility
  holds *within* the Python backend for a fixed --seed.
- BF16 values are decoded from their raw 16-bit storage into float32 for
  numeric calculations and encoded with round-to-nearest-even when writing
  tensors. Byte- and bit-level consumers (md5, gather-guard) compare the raw
  BF16 bit patterns directly, identical in meaning to the native raw-byte
  handling.
- The FP16 DINOv3 ViT SDPA->BF16 graph rewrite is implemented on both
  backends with the same rewrite semantics (a BF16 subgraph per SDPA node
  plus a Convert back to the original element type); the Python port uses
  ``ov.opset13.convert`` / ``ov.opset13.scaled_dot_product_attention`` with
  the in-place ``node.output(0).replace(...)`` primitive and reports the
  same rewritten-node count (12) as the native engine.

Selecting the backend:
    ./ov_bench --backend python --mode <mode> ...   # Python backend (this package)
    ./ov_bench --backend cpp    --mode <mode> ...   # native C++ binary (if built)
Environment overrides: OVBENCH_BACKEND (cpp|python), OVBENCH_PYTHON
(interpreter with openvino+numpy), OVBENCH_CPP_BIN (path to the C++ binary).
"""

__version__ = "1.0.0"
