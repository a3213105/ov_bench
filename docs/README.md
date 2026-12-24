# OpenVINO C++/Python model inference benchmark

All standard native inference, accuracy, performance, stability and regression modes
use [src/main.cpp](../src/main.cpp). CMake builds the main executable
`ov_bench`; the optional `pred_memory` native memory diagnostic target is built
only with `-DOVBENCH_BUILD_MEMORY=ON` (see
[Native runtime memory and release diagnostics](#native-runtime-memory-and-release-diagnostics)).
Model-specific schemas, input preparation and graph policies are in
[src/application.cpp](../src/application.cpp).

The same user-visible surface (CLI flags, `results.json` / `summary.tsv` layout,
all modes) is also provided by a Python backend in
[python/ov_bench/](../python/ov_bench/). The root
[`ov_bench`](../ov_bench) entry script runs either engine with the same
command line (see [Backend selection](#backend-selection-c-or-python)):

```bash
./ov_bench --backend python --mode self-test
./ov_bench --backend cpp    --mode self-test
./ov_bench --mode self-test          # prefer built C++ binary, else Python
```

Root files: `ov_bench` (backend-selector entry script) and `CMakeLists.txt`.
Layout:

| Directory | Content |
|---|---|
| `src/` | C++ sources (`main.cpp`, `application.cpp`, `core.cpp`, `memory.cpp`, ...) |
| `include/ov_bench/` | C++ headers |
| `python/` | Python backend package (`python -m ov_bench`) |
| `tools/` | Shell test-item/orchestration entry points and Python reference/report/memory-diagnostic tools |
| `tests/` | C++ regression support and Python unit/integration tests (`test_*.py`) |
| `scripts/` | Shared shell pipeline configuration, build, validation, NUMA and summary helpers |
| `examples/` | Model-specific reference scripts, tools and validation for the documented image models |
| `docs/` | This README |

## Repository Architecture

| Layer | Main files | Responsibility |
|---|---|---|
| Backend selector | Root [`ov_bench`](../ov_bench) | One CLI entry point; selects C++ or Python via `--backend` / `OVBENCH_BACKEND` |
| Native engine | `src/`, `include/ov_bench/`, `CMakeLists.txt` | `main.cpp` dispatches modes; `application.cpp` owns model adapters; `core.cpp`, `image.cpp`, `random_accuracy.cpp` and `stability.cpp` implement shared inference workflows; `memory.cpp` provides the optional `pred_memory` diagnostic target |
| Python engine | `python/ov_bench/` | Independent engine with matching CLI/report conventions; modules divide engine dispatch, model/application handling, sessions, image preprocessing, random accuracy, stability, tensor I/O, PyTorch model loading and native ONNX Runtime/PyTorch baselines |
| Pipeline | `scripts/build_cpp.sh`, `tools/ov_bench_*.sh`, `scripts/` | Native build entrypoint; reusable all-items/item orchestration; shared argument parsing, validation, CPU allocation and summary merge |
| Reference utilities | `tools/*.py`, `examples/` | Dataset/reference export, framework workers, report summarizers, native runtime memory/MLAS diagnostics and model-specific image workflows; these are separate from the generic engine |
| Validation | `tests/`, `examples/tests/` | Native regression support, backend/unit tests (random accuracy, PyTorch loading, native baselines, runtime memory summaries, MLAS release tool) and real-image preprocessing checks |

The root `ov_bench` script prefers an executable `build/ov_bench` (or
`OVBENCH_CPP_BIN`) when no backend is selected; otherwise it runs the Python
package using `OVBENCH_PYTHON` or `python3`. `scripts/build_cpp.sh` builds the
native binary; `tools/ov_bench_all.sh` is the all-items orchestrator (build it
once, then pass `--binary build/ov_bench`) and delegates to the single-process,
core-scaling, multi-instance and summary item scripts. Registered-model runs
select `--suites dinov3,yolo-world,unet`; arbitrary or private models use
`--model-file` with their explicit model path.

## Supported models

| Family | Model IDs | Artifacts |
|---|---|---|
| DINOv3 | `dinov3-convnext-tiny-pretrain-lvd1689m`, `dinov3-convnext-small-pretrain-lvd1689m`, `dinov3-convnext-base-pretrain-lvd1689m`, `dinov3-convnext-large-pretrain-lvd1689m`, `dinov3-vits16-pretrain-lvd1689m`, `dinov3-vits16plus-pretrain-lvd1689m`, `dinov3-vitb16-pretrain-lvd1689m`, `dinov3-vitl16-pretrain-lvd1689m`, `dinov3-vith16plus-pretrain-lvd1689m`, `dinov3-vit7b16-pretrain-lvd1689m` | Existing XML/BIN IR, RGB normalized NCHW 224 |
| YOLO-World | `v2:640`, `v2:1280`, `v2.1:640`, `v2.1:1280` | Existing XML/BIN IR, letterboxed RGB; three raw heads |
| UNet | `unet_carvana_scale0.5_epoch2`, `unet_carvana_scale1.0_epoch2` | Existing XML/BIN IR; cubic resize to the deployment scale (0.5 / 1.0 of source), unnormalized 0..1 RGB, no crop |
These are numerical inference tests, not detection decoding/NMS or business
quality evaluation.

Models outside these registered image families (including private models) are
not registered by ID or suite. Run them directly by model file path with
`--model-file` (or `--model-file FILE[,FILE...]` in the pipeline), adding
`--input-shape NAME=DIMS` for any dynamic dimensions.

## Build and regression tests

The native build requires CMake >= 3.16, C++17, the OpenVINO Runtime SDK,
OpenSSL Crypto, libjpeg, libpng and nlohmann-json. The Python backend requires
Python with OpenVINO and NumPy; PyTorch `--model-file` support and framework
reference tests may also need PyTorch, Transformers/Safetensors (HuggingFace
checkpoints) or ONNX Runtime. All dependencies and their installation commands
are listed in [scripts/install_env.sh](../scripts/install_env.sh) (`bash
scripts/install_env.sh`; add `--python-only`, `--system-only`,
`--with-optional-python` or `--dry-run` as needed). Run the commands below from
the repository root.

To also build the optional native memory diagnostic target (`pred_memory`),
configure with `-DOVBENCH_BUILD_MEMORY=ON` and ensure ONNX Runtime development
headers (`onnxruntime_cxx_api.h`) and its shared library are discoverable by
CMake. `scripts/build_cpp.sh` builds only the `ov_bench` target.

```bash
CPP=$PWD
PYTHON=${PYTHON:-python3}
OPENVINO_CMAKE_DIR=/path/to/openvino/lib/cmake/openvino
mkdir -p "/tmp/ovbench-$(id -u)"
RUN="$(mktemp -d "/tmp/ovbench-$(id -u)/validation-XXXXXXXX")"
cmake -S "$CPP" -B "$RUN/build" -DCMAKE_BUILD_TYPE=Release \
  -DOpenVINO_DIR="$OPENVINO_CMAKE_DIR"
cmake --build "$RUN/build" --target ov_bench -j 4
BIN="$RUN/build/ov_bench"
"$BIN" --mode self-test
OVBENCH_PYTHON="$PYTHON" ./ov_bench --backend python --mode self-test
OVBENCH_BINARY="$BIN" "$PYTHON" -m unittest discover -s "$CPP/tests" -p 'test_*.py'
```

Configure separate builds for each OpenVINO SDK and use matching runtime
libraries. Do not mix headers/runtime versions or switch a compiled binary
between SDKs by changing `LD_LIBRARY_PATH`.

Generated tensors, builds, exports and caches belong in unique temporary
directories under `/tmp/ovbench-<uid>/`. Persist required JSON/TSV reports,
logs and provenance under the project reports directory. Temporary paths are
not archives; pass prepared manifests explicitly.

## Backend selection (C++ or Python)

Both engines expose the same CLI surface, modes and report layout:

| Backend | Entry point | Implementation |
|---|---|---|
| `cpp` | `ov_bench` (built from `src/`) | Native OpenVINO C++ API |
| `python` | `python -m ov_bench` (package [python/ov_bench/](../python/ov_bench/)) | OpenVINO Python API engine, same options, `results.json` / `summary.tsv` layout and modes |

The root [`ov_bench`](../ov_bench) script runs either engine with the same
command line:

```bash
./ov_bench --backend cpp    --mode self-test
./ov_bench --backend python --mode self-test
./ov_bench --mode self-test        # prefer the built C++ binary, else Python
```

`--backend` / `OVBENCH_BACKEND` selects the engine; `--binary` /
`OVBENCH_CPP_BIN` points at a built `ov_bench`; `OVBENCH_PYTHON` chooses
the Python interpreter. Without an explicit selection a runnable
`build/ov_bench` (or `OVBENCH_CPP_BIN`) selects `cpp`, otherwise the
Python backend is used; `--runtime onnx|torch` selects `python`
automatically and an explicit `--backend cpp` is rejected. Direct
`python -m ov_bench` invocation needs the package installed or
`PYTHONPATH="$CPP/python"`; the root selector sets that path automatically.

Covered modes on both backends: `performance`, `accuracy`, `stability`, `all`,
`preprocess`, `single`, `random-accuracy`, `tolerance-search`, `self-test`,
`gather-guard` and `compare-stability`. Exit-code contract: `0` all checks
passed, `1` a result-level check did not pass (e.g. a FAILED accuracy case),
`2` usage error, identically on both engines (exception classes
`OVBError`/`std::invalid_argument` vs. `OVRuntimeError`). The single-mode stage
timeout is the one exception to this table: it bypasses normal error handling
in both engines and exits `124` after writing `timeout.json`. Remaining documented
differences between the backends:

- Generated random input *streams* are not bit-identical between engines
  (C++ `std::mt19937_64` + `std::normal_distribution<float>` vs. seeded numpy
  `Generator`/PCG64 + ziggurat normal). The generation algorithms differ at
  both the bitstream and the transform level, so bit-exact unification would
  require reimplementing one engine's full RNG stack inside the other
  (fragile, maintenance-sensitive); the supported way to obtain identical
  inputs across engines is the unified `--manifest` dataset path, which the
  accuracy and single-item suites use. Reproducibility holds per backend for
  a fixed `--seed`; for cross-engine `random-accuracy` comparisons, compare
  against recorded input hashes, not assumed stream positions.
- BF16 values are decoded from their raw 16-bit storage into float32 for
  numerical comparisons and encoded back with round-to-nearest-even when
  creating inputs; byte-level md5/byte provenance uses the raw BF16 bit
  patterns, matching the native raw-byte handling.
- Native `--runtime onnx|torch` performance baselines are implemented only by
  the Python backend. The engine-level form requires `--model-file` and
  `--mode performance`; the pipeline additionally supports it for the
  multi-instance performance stage. Within the Python backend, generic random
  inputs use the same seeded stream for the OpenVINO run and the native ONNX
  Runtime/PyTorch baseline.

## Testing a new model

End-to-end path for an unregistered ONNX or XML/BIN model (and, on the Python
backend, Torch model files). No model ID registration, image set or manifest
is required: inputs are generated natively (see [Generic Model Files](#generic-model-files) for the full input format/seed semantics).

1) Build the native binary once per OpenVINO SDK (or use the Python backend):

```bash
bash scripts/build_cpp.sh --openvino-dir /path/to/openvino/cmake
source build/ov_bench_runtime.env   # runtime LD_LIBRARY_PATH
build/ov_bench --mode self-test     # smoke test before real runs
```

2) **Full test** — every pipeline item (single-process
performance+accuracy+stability, core-scaling sweep, multi-instance waves and the
combined `summary_all.tsv`) through one orchestrator call. `--mode all` is the
full pipeline; the engine-level `all` inside the single-process item already
covers performance, accuracy and MD5 stability:

```bash
tools/ov_bench_all.sh --binary build/ov_bench \
  --model-file /path/to/new_model.xml \
  --input-shape pixel_values=1,3,224,224 \
  --mode all --precisions FP32,BF16,FP16 \
  --threads 12 --warmup 3 --iterations 200 --stability-rounds 10 \
  --core-scaling 1,2,4,8 --taskset-bind 1 \
  --run-dir reports/new_model_$(date +%Y%m%d_%H%M%S)
```

Repeat `--model-file FILE` for multiple models; add `--input-shape` per dynamic
input. Registered image families use the same entry point with
`--suites dinov3,yolo-world,unet` (or the per-family wrappers under
`examples/scripts/register_*.sh`).

3) **Partial tests** — pick the item or engine mode that is needed:

```bash
# Pipeline items (still share one --run-dir; choose which stages run):
tools/ov_bench_all.sh --binary build/ov_bench --model-file M.xml \
  --mode single --no-core-scaling ...   # only single-process item
tools/ov_bench_all.sh --binary build/ov_bench --model-file M.xml \
  --mode multi ...                      # only multi-instance performance waves
                                        #   (core scaling is a single/all-mode item)
tools/ov_bench_single.sh     --binary build/ov_bench --model-file M.xml ... \
tools/ov_bench_corescaling.sh --binary build/ov_bench --model-file M.xml ... \
tools/ov_bench_multi.sh      --binary build/ov_bench --model-file M.xml ...

# Engine-level single item, one precision, small budget (fastest signal):
build/ov_bench --model-file M.xml --input-shape pixel_values=1,3,224,224 \
  --mode performance --precisions FP32 --iterations 50 \
  --cpu-pinning NO --perf-count NO --output reports/fast_perf

build/ov_bench --model-file M.xml --mode stability  --precisions FP32 --rounds 3 ...
build/ov_bench --model-file M.xml --mode accuracy   --precisions BF16 ...
build/ov_bench --model-file M.xml --mode preprocess ...   # dump preprocessing tensors
```

Pipeline `--mode` accepts `single|multi|all` (which items run); the binary
`--mode` selects the engine stage (`performance|accuracy|stability|all|
preprocess|single|random-accuracy|tolerance-search|self-test|gather-guard|
compare-stability`). Sub-budget flags apply to both: `--precisions` subset,
`--iterations N` or `--duration SECONDS`, `--batch`, `--dynamic-shape`,
`--perf-count`; the pipeline also accepts `--stability-rounds N`.

Notes: native random inputs are not business-correct data — `--manifest`
(see [Prepared references](#prepared-references-and-diagnostic-modes)) is the
path for real inputs/references. Generic loading does not apply family-specific
graph rewrites (e.g. the ViT SDPA BF16 rewrite).

## Active files

| Purpose | Entry points |
|---|---|
| Backend selector (C++/Python, same CLI) | [ov_bench](../ov_bench) (root script), [scripts/build_cpp.sh](../scripts/build_cpp.sh) |
| Python backend (all modes, same report layout) | [python/ov_bench/engine.py](../python/ov_bench/engine.py) via `python -m ov_bench`; native ONNX Runtime/PyTorch baselines in [python/ov_bench/framework.py](../python/ov_bench/framework.py) |
| Python backend modules | [python/ov_bench/application.py](../python/ov_bench/application.py), [session.py](../python/ov_bench/session.py), [image.py](../python/ov_bench/image.py), [random_accuracy.py](../python/ov_bench/random_accuracy.py), [stability.py](../python/ov_bench/stability.py), [tensor_io.py](../python/ov_bench/tensor_io.py), [torch_model.py](../python/ov_bench/torch_model.py), [selftest.py](../python/ov_bench/selftest.py) |
| PyTorch model loading (Python backend) | [python/ov_bench/torch_model.py](../python/ov_bench/torch_model.py) |
| Native shared functionality | [src/core.cpp](../src/core.cpp), [src/stability.cpp](../src/stability.cpp), [src/image.cpp](../src/image.cpp) |
| Self-test / gather guard | [include/ov_bench/self_test.hpp](../include/ov_bench/self_test.hpp), [python/ov_bench/selftest.py](../python/ov_bench/selftest.py), [tests/random_accuracy_core.cpp](../tests/random_accuracy_core.cpp) |
| Native runtime memory diagnostic (`pred_memory`, optional build) | [src/memory.cpp](../src/memory.cpp), [tools/summarize_runtime_memory.py](../tools/summarize_runtime_memory.py) |
| CPU plugin release experiments (experimental) | [tools/check_mlas_source_release.py](../tools/check_mlas_source_release.py) |
| Random accuracy and tolerance search | [src/random_accuracy.cpp](../src/random_accuracy.cpp), [tools/random_reference_worker.py](../tools/random_reference_worker.py) |
| Accuracy summaries | [tools/summarize_random_accuracy.py](../tools/summarize_random_accuracy.py), [tools/summarize_random_accuracy_versions.py](../tools/summarize_random_accuracy_versions.py) |
| Prepared datasets | [tools/export_reference.py](../tools/export_reference.py) |
| Multi-instance performance/stability (bound or unbound waves) | [tools/ov_bench_multi.sh](../tools/ov_bench_multi.sh) |
| Example: full DINOv3 / YOLO-World / UNet test pipeline | [examples/scripts/benchmark_image_models.sh](../examples/scripts/benchmark_image_models.sh) (delegates to the native build and all-items pipeline) |
| Native C++ build entrypoint (OpenVINO path resolution + CMake build) | [scripts/build_cpp.sh](../scripts/build_cpp.sh) |
| Suite registration (`--suites`, per-family model CSV, roots and inputs) | [tools/register_suite.sh](../tools/register_suite.sh) (`--print` or run-through to the orchestrator); family examples under [examples/scripts/](../examples/README.md) |
| Native C++ all-items orchestrator (registered `--suites` or generic `--model-file`) | [tools/ov_bench_all.sh](../tools/ov_bench_all.sh) |
| Native C++ test items (single-process / core-scaling / multi-instance / summary) | [tools/ov_bench_single.sh](../tools/ov_bench_single.sh), [tools/ov_bench_corescaling.sh](../tools/ov_bench_corescaling.sh), [tools/ov_bench_multi.sh](../tools/ov_bench_multi.sh), [tools/ov_bench_summary.sh](../tools/ov_bench_summary.sh) |
| Reference: Python IR benchmark worker (memory diagnostics) | [examples/tools/python_ir_benchmark.py](../examples/tools/python_ir_benchmark.py) |
| Reference: shared dataset/manifest helpers | [examples/tools/benchmark_common.py](../examples/tools/benchmark_common.py) |
| Reference: memory diagnostics | [examples/tools/check_precision_memory.py](../examples/tools/check_precision_memory.py) (Python IR, separate from native `pred_memory`) |
| CPU plugin deployment with guard/rollback | [tools/deploy_cpu_plugin.py](../tools/deploy_cpu_plugin.py) |
| Reference: real-model preprocessing validation | [examples/tests/validate_models.py](../examples/tests/validate_models.py) |
| Tests | [tests/test_random_accuracy.py](../tests/test_random_accuracy.py), [test_random_accuracy_summary.py](../tests/test_random_accuracy_summary.py), [test_random_reference_worker.py](../tests/test_random_reference_worker.py), [test_torch_model.py](../tests/test_torch_model.py), [test_dynamic_shape.py](../tests/test_dynamic_shape.py), [test_runtime_memory.py](../tests/test_runtime_memory.py), [test_mlas_source_release.py](../tests/test_mlas_source_release.py) |

The files under [examples/](../examples/README.md) are reference implementations
for the specific models originally benchmarked here (DinoV3 / YOLO-World /
UNet). To test your own model use the generic entry points above
(`--model-file` / `--input-shape`); they do not depend on anything in
`examples/`.

Historical fixed-source/pip comparison, one-off deployment and fixed
38/40-instance supplement scripts are no longer maintained here. Their reports
and deployment snapshots are not modified. The current matrix supports 40
instances directly.

The core-scaling sweep, `--core-scaling N[,N...]`, is **part of the default
single-process test set** (default list `1,2,4,8`): in `--mode single` or
`all` it runs as an additional item **after** the regular single-process
accuracy/performance/stability run, covering every selected suite, model,
precision and physical-core count. Use `--no-core-scaling` to run only the
regular single-process item. Bound points select cores from the last available
NUMA node (or `--single-numa-node N`), starting at the highest-numbered
physical core, and bind all SMT siblings with `taskset`. OpenVINO threads are
set to each requested core count. Results are saved to
`core_scaling_summary.tsv` and `core_scaling/`. With `--mode all`, the
multi-instance stage still runs after core scaling.

`--batch 0|N[,0|N...]` selects batch variants in the given order: `0` keeps
dynamic batch, while a positive integer reshapes to that static batch size.
For example, `--batch 0,1,2` tests dynamic, batch 1 and batch 2 in single,
multi-instance and core-scaling performance runs; summaries include a `batch`
column for every result. In multi-instance mode a comma-separated batch list
runs one independent wave per batch value under every `--sync-start` mode
(0, 1 and 2), each wave into its own `batch_0|N` subtree; `--sync-start 1` synchronizes
workers independently for each batch variant, while `2` runs independent and
synchronized waves. A single `--batch 0` runs only dynamic batch.

`--dynamic-shape` keeps the model's original dynamic input shape instead of
reshaping registered image models (DINOv3 / YOLO-World / UNet) to their static
`[1,3,size,size]` shape. For generic PyTorch/HuggingFace inputs converted by
the Python backend it also skips the default static reshape derived from
HuggingFace config (`pixel_values`), preserving the converted model's dynamic
shape; the derived HuggingFace shape is still used to generate random inputs
when no explicit `--input-shape` is supplied, while other dynamic models need
explicit `--input-shape` values for their dynamic dimensions. It applies to
model execution modes only, requires the OpenVINO runtime, and cannot be
combined with a static `--batch` value. Use it to measure the dynamic-shape
execution path (extra Reorder/Transpose nodes and lost fusions); the default
remains the static reshape.

Single mode defaults to 12 explicit OpenVINO threads; `--threads N` changes the
count. Core-scaling binds N physical cores and uses N OpenVINO threads.
`throughput_fps`
uses measured wall time; `inference_throughput_fps` is calculated from mean
single-inference latency.

In single mode, `--taskset-bind 1` binds execution to available CPUs on the
selected NUMA node, `0` leaves the process unbound, and `2` runs both variants
in that order. `--single-numa-node N` chooses a node explicitly; `last` uses
the highest-numbered available node by default. Result trees are separated
under `single/bind_1` and `single/bind_0`.
Core-scaling runs follow the same binding choices and record `taskset_bind` in
their summary.

All files ending in `.tsv` use tab characters between columns. Commas within
values, such as a `cpu_list`, remain part of that field.

## Generic Model Files

Test a new ONNX or XML/BIN model directly, without registering a model ID,
preparing images, generating manifests, or invoking Python:

```bash
"$BIN" --model-file /path/to/new_model.onnx \
  --mode performance --precisions FP32,BF16,FP16 \
  --samples 10 --seed 43 --threads 6 --warmup 3 --iterations 200 \
  --cpu-pinning NO --perf-count NO --no-performance-output-files \
  --output /path/to/NEW_REPORT_DIR
```

### PyTorch model files (Python backend)

The Python backend also accepts PyTorch model files for `--model-file` and
converts them to OpenVINO in memory before benchmarking. Supported inputs are
TorchScript or pickled `nn.Module` files (`.pt`, `.pth`, `.torchscript`) and
HuggingFace model checkpoints (a directory containing `config.json` plus
`model.safetensors` / `pytorch_model.bin`, or one of those weight files with a
sibling `config.json`). TorchScript/pickled files require `torch`; HuggingFace
checkpoints also require `transformers` and `safetensors`.

```bash
./ov_bench --backend python --model-file /path/to/model.safetensors \
  --mode performance --precisions FP32,BF16,FP16 \
  --samples 10 --seed 43 --threads 6 --warmup 3 --iterations 200 \
  --cpu-pinning NO --perf-count NO --no-performance-output-files \
  --output /path/to/NEW_REPORT_DIR

./ov_bench --backend python --model-file /path/to/traced_model.pt \
  --input-shape input=1,3,224,224 \
  --mode performance --precisions FP32 --output /path/to/NEW_REPORT_DIR
```

Example inputs are created from `--input-shape`; for HuggingFace image models
the shape is also derived from `config.json` / `preprocessor_config.json` when
no explicit shape is supplied. `--dynamic-shape` skips that default static
reshape for generic PyTorch/HuggingFace conversion. Native PyTorch baseline
inputs infer element types from forward annotations when present (for example
`torch.BoolTensor`, `torch.IntTensor`, `torch.DoubleTensor`), defaulting to
`f32`; TorchScript schema parameter names are used when Python signature
introspection is unavailable, and `--input-dtype NAME=DTYPE` (repeatable;
for example `--input-dtype idx=int64`) overrides the inferred dtype when the
saved TorchScript no longer carries Python annotations. Single-module state_dict files cannot be
converted without an architecture (use a TorchScript/pickled module or a
HuggingFace directory). Provenance in `results.json` records the PyTorch path
and hash (or `config_md5` and weight file sizes for HuggingFace directories).
The native C++ engine currently accepts ONNX and XML/BIN only.

For the multi-instance performance comparison baseline, `tools/ov_bench_multi.sh`
accepts `--runtime onnx|torch` and runs the original ONNX Runtime or PyTorch
model without converting it to OpenVINO. See
[Native ONNX Runtime / PyTorch multi-instance baseline](#native-onnx-runtime--pytorch-multi-instance-baseline).

The model's input names, element types and partial shapes are printed before
input generation, and recorded in `results.json` and
`<model>/input_analysis.json`. Unnamed inputs receive unique `input_N` names.
Static dimensions are read directly. Dynamic leading batch defaults to 1 if
compatible; other dynamic dimensions/ranks must be specified explicitly:

```bash
"$BIN" --model-file /path/to/new_model.xml \
  --input-shape pixel_values=1,3,224,224 \
  --mode all --precisions FP32,BF16,FP16 --samples 10 --seed 43 \
  --threads 6 --warmup 3 --iterations 200 --rounds 10 \
  --cpu-pinning NO --perf-count NO --no-performance-output-files \
  --output /path/to/NEW_REPORT_DIR
```

Repeat `--input-shape NAME=DIM[,DIM...]` for multiple inputs. `NAME=` specifies
a scalar. Shapes must match the model's declared constraints. XML models use
the corresponding sibling BIN file. ONNX external-data files must be available
where referenced by the model.

Floating inputs (`f16`, `bf16`, `f32`, `f64`) use normal(0, 0.1); integer inputs
(`i8/i16/i32/i64/u8/u16/u32/u64`) use uniform values in {0, 1}; booleans use
Bernoulli(0.75). Other dtypes are rejected explicitly. The seed is salted with
the model ID derived from its filename. Generated sample dtype, shape, MD5 and
finite-value metadata are retained for reproducibility. `--samples` controls
the cached random dataset size; `--iterations` remains the exact timed inference
count, cycling through that dataset across warmup, timing and cooldown.

Supported modes are `performance`, `stability`, `accuracy`, `all` and
`preprocess`. Accuracy compares against the same model/runtime's FP32 output,
not an independent framework reference. Integer/boolean outputs require exact
agreement. Stability reuses identical random inputs across rounds and checks
output MD5. Generic loading does not apply family-specific graph rewrites.

Do not combine `--model-file` with `--model-root`, `--model` or images. A
`--manifest` file may be supplied alongside `--model-file` to provide prepared
input tensors and/or reference outputs (the manifest model key must match the
model file stem). Generic random testing does not infer business input semantics:
index bounds, token ranges, shape-tensor contents and relationships between
inputs may require real prepared inputs or a model-specific adapter. Random
numeric tests are not business-accuracy certification. This direct-file entry
belongs to `ov_bench`; the suite pipeline continues to select registered
model families.

## Random multi-precision accuracy

```bash
"$BIN" --mode random-accuracy --model dinov3-convnext-tiny-pretrain-lvd1689m \
  --model-root /path/to/models_ov \
  --reference-root /path/to/models --reference-python "$PYTHON" \
  --precisions FP32,BF16,FP16 --iterations 100 --seed 43 \
  --threads 32 --cpu-pinning NO --perf-count NO \
  --output "$RUN/random"
```

For each model all selected compiled models and InferRequests coexist.
Each iteration generates fresh shared inputs and runs precisions sequentially.
Floating inputs use `normal(0,0.1)`; masks use Bernoulli(0.75) with first/last
entries valid/invalid when possible. This assumes True means valid.
Model-salted seeds and input hashes allow reproducible comparisons.
`--seed N` is configurable and defaults to 43 in the native runner. Pass the
same seed to repeated runs when reproducing candidate inputs; historical
reports retain their recorded seeds.

Only dynamic leading batch resolves automatically to 1. Other dynamic
dimensions require `--random-shapes FILE`, keyed by model ID and input name.

Reference priority is ONNX Runtime CPU FP32, recognized PyTorch CPU FP32,
then native OpenVINO FP32 when external assets are absent. An available but
broken framework reference is an error, not a reason to fall back.
`--reference-config FILE` explicitly selects reference backends and mappings.
For example:

```json
{
  "MODEL_ID": {"backend": "openvino"}
}
```

Use `"backend": "onnx"` for an explicit ONNX Runtime FP32 reference.
Specify every model to force one baseline for the entire selection.
The worker's [configuration schema](../tools/random_reference_worker.py) also supports
PyTorch/custom adapters and tensor-name mappings.

OpenVINO reference runs use the same runtime's FP32 InferRequest, creating it
even if FP32 is not selected. Its FP32 row is self-comparison, not independent
correctness or repeatability validation. This baseline measures precision
drift, not framework correctness. Each reference Python process handles
framework execution only; all tested OpenVINO inference stays in the engine
process that owns the benchmark (C++ binary or Python backend).

### Criteria and metrics

Each floating output must have cosine **strictly greater than 0.99** and
every element must satisfy:

```text
abs(actual[i] - reference[i]) <= atol + rtol * abs(reference[i])
```

Integer/boolean outputs require exact equality. Nonfinite values fail.
Zero-norm comparisons require exact equality for the cosine condition.

| Precision | atol | rtol |
|---|---:|---:|
| FP32 | 1e-5 | 1e-4 |
| BF16 | 1e-3 | 1e-2 |
| FP16 | 1e-4 | 1e-3 |

Override with precision-keyed maps, for example
`--atol FP32=1e-5,BF16=1e-3 --rtol FP16=1e-3`.
Omitted precisions retain defaults; duplicate, negative and nonfinite entries
are rejected.

Every input/output record retains name, shape, dtype, cosine, NRMSE,
`mean_abs`, `max_abs`, `abs_error_variance`, exact-equality flags, nonfinite
and out-of-tolerance counts, and input/output hashes.
For `e=abs(actual-reference)`, variance is `sum((e-mean(e))^2)/N`:
population variance of absolute errors, not signed-error variance or MSE.
Single-element variance is zero; nonfinite comparisons report null metrics.

Outputs are `results.json`, `summary.tsv`, per-case JSON, `outputs.tsv`, and
`precision_metrics.tsv`. The latter records one row per iteration and output
with `cosine`, `max_abs`, `normalized_rmse`, and `mismatched_elements`; undefined
floating-point metrics are written as `null`. The JSON retains the same metrics
per output (`cosine_similarity` is the JSON field corresponding to TSV `cosine`).
The TSV pools variance for each named output over all iterations, including
between-iteration mean differences; it is not the average of individual
variances. Unavailable pooled variance is blank. Variance does not affect
pass/fail. Framework diagnostics are in per-model `reference_worker.log`;
temporary raw transport files are removed after use.

Both engines start the reference worker with an explicit
`TBB_MAX_THREAD_NUM`/`OMP_NUM_THREADS` cap of `max(4, 2*threads)` (the
inference session itself still runs with `--threads`), so the worker's READY
handshake cannot be starved on large hosts by oversized global thread arenas.

### Optional shared-input rejection sampling

Add `--resample-common-cosine-failures` to `--mode random-accuracy`
with both BF16 and FP16 selected (FP32 remains optional). The default is off.
For each shared random candidate, evaluate every selected precision against
the configured reference using `--threshold` (default 0.99). Accept the input
if **all output cosine checks pass in BF16 OR all pass in FP16**. If both
precisions have a failing output, save the rejected input and generate a
fresh candidate. The failing outputs need not have the same name.
Zero-norm and nonfinite cosine checks retain the existing rules.
Element tolerances are not used to select inputs and are not relaxed.

`--iterations N` then means **N accepted inputs per model**, not N attempts.
Retries are unlimited, as requested; a model whose low-precision cosine
checks always fail will not finish without external cancellation. All
precisions share the accepted subset. Accepted records retain the original
0-based candidate `iteration` (which can have gaps), plus a contiguous
0-based `accepted_index`. Metrics and pass/fail summaries include accepted
inputs only; accepting an input does not imply joint accuracy passes.

`results.json` includes a `sampling` policy, selection-bias warning and
per-model attempted/accepted/rejected counters, updated after each candidate.
Matrix JSON summaries retain the sampling policy and TSV summaries include
attempted/rejected counts when this option is enabled.
Rejected candidates are flushed individually to
`MODEL/rejected_inputs.jsonl`, recording seed, candidate iteration,
threshold, reference metadata, input hashes and all selected precisions'
per-output metrics. Exact raw input tensors are retained under
`MODEL/rejected_inputs/random_ITERATION/`; descriptor paths are relative to
the per-model directory. Retaining rejected tensors can require substantial
disk space. No rejected records are mixed into normal accuracy aggregates.

This is a **conditional random sample**, not an unfiltered accuracy result
or evidence that rejected inputs are invalid. Keep an unfiltered run for
comparison. Fixed seed/model reproduces the candidate stream; selected
subsets can differ across reference backends, ISA paths or runtime versions,
so compare retained input hashes before treating results as paired.

Runtime failures are reported rather than bypassed with model-specific shape
workarounds.

### FP32 tolerance search

`--mode tolerance-search --precisions FP32` searches a common multiplier
`s>=1` along `atol=s*1e-5, rtol=s*1e-4`. Cosine, nonfinite and integer failures
stop the model without tolerance relaxation. Expansion/bisection use the
maximum per-element required scale; a fresh complete inference pass then
verifies the selected tolerances and input hashes. Relative scale resolution
is `1e-8`; bounds are rounded outward.

`calibration_accuracy` retains default results, `accuracy` retains final
verification, and `tolerance_search` records trials/bounds/status.
These are empirical minima along a fixed ratio, not independent global
minima or business acceptance criteria.

## Performance and stability

Native image-model example:

```bash
"$BIN" --mode performance --model dinov3-convnext-tiny-pretrain-lvd1689m \
  --model-root /path/to/models_ov --images /path/to/test_images \
  --precisions FP32,BF16,FP16 --threads 6 --warmup 1 --iterations 100 \
  --cpu-pinning NO --perf-count NO --output "$RUN/performance"
```

`--manifest FILE` is the single universal dataset option: if its samples contain
`input`/`inputs` tensor descriptors, those prepared tensors are used directly
(no `--images` needed); if it only supplies reference `outputs`, `--images`
supplies the image inputs. Performance measures each input batch individually, excludes preprocessing,
binding, compilation, warmup, cooldown and disk output, and records raw latencies.
Warmup and performance iterations count individual inference calls, not dataset
rounds. Each call consumes the next input, wrapping to the first at the end of the
dataset. The input cursor continues across warmup, performance and cooldown.
Cooldown immediately follows measured inference and executes the same number of
calls as warmup. Only `--iterations` calls are timed; warmup, cooldown and later
output checks are excluded. The performance JSON records `iterations`,
`warmup_iterations` and `cooldown_iterations`. `sample_indices.json` records the
0-based dataset indices used for timed inference.
Alternatively use `--duration SECONDS` instead of `--iterations`. Explicitly
specifying both is rejected. Duration uses monotonic elapsed wall time starting
after warmup/the start barrier, completes at least one inference, and stops
starting new calls when the target is reached. The last call may finish after
the target. Cooldown and later output validation remain outside the measurement.
In duration mode, throughput is completed timed calls divided by actual elapsed
seconds; inference-only throughput is additionally recorded as
`inference_throughput_fps`. JSON records the requested duration, elapsed seconds,
and actual completed count; the TSV adds `timed_inferences`/`elapsed_seconds`.
This option applies to native `performance` and `all` modes, and is also accepted
by both pipeline entry points. Precision/stability coverage is unchanged.
ViT-S/16 and ViT-S/16+ FP16 default to exactly 12 BF16 SDPA rewrites.
`--no-sdpa-bf16` is the diagnostic opt-out; the redundant enable alias was
removed. Other models/precisions are not rewritten.

For stability, run the native mode and compare saved hashes across processes:

```bash
for process in a b; do
  "$BIN" --mode stability --model-root /path/to/prepared \
    --manifest /path/to/manifest.json --model MODEL_ID \
    --precisions FP32,BF16,FP16 --rounds 10 --threads 6 \
    --cpu-pinning NO --perf-count NO --output "$RUN/stability_$process"
done
"$BIN" --mode compare-stability --stability-dir "$RUN/stability_a" \
  --stability-dir "$RUN/stability_b" \
  --output "$RUN/stability_comparison.json"
```

Cross-process comparison requires at least two distinct process identities.
Repeat `--stability-dir` for multiple runs. Current `stb2` filenames encode model,
input, precision, process, round and output port, preventing collisions.
Comparison verifies hashes, output identities and process/round coverage;
stability is not an accuracy check. Legacy `stb1` filenames are explicitly
rejected rather than silently skipped; historical result files are unchanged.

The bound, multi-instance image-model matrix is provided by
[tools/ov_bench_multi.sh](../tools/ov_bench_multi.sh) (NUMA-group-bound or unbound
waves with synchronized starts and hyper-threading sweeps). The original
topology-specific 15-process / 6-physical-core-plus-HT Python reference runner
is not part of the tracked repository; when present it is kept only as a
git-ignored `tmp/` archive for local reproducibility. Cross-process stability is
compared through `ov_bench --mode compare-stability`, never a separate
executable.

### Native ONNX Runtime / PyTorch multi-instance baseline

The Python backend can run the original ONNX Runtime or PyTorch model directly
through `--runtime onnx|torch` instead of converting it to OpenVINO. At the
engine level this requires one `--model-file`, `--mode performance`, and FP32
(`--precisions` may be omitted or passed as `FP32`):

```bash
./ov_bench --backend python --model-file /path/to/new_model.onnx \
  --runtime onnx --mode performance --precisions FP32 \
  --threads 12 --warmup 3 --iterations 200 \
  --output reports/baseline_onnx
```

`--runtime onnx` accepts a `.onnx` file; `--runtime torch` accepts the same
TorchScript, pickled `nn.Module` or HuggingFace checkpoint inputs as PyTorch
`--model-file` loading. Engine-level baseline runs write the normal
`results.json` / `summary.tsv`, plus `runtime` / `framework` / `effective_config`
fields and a `runtime_graph.json` marked `runtime_graph_available: false`.

The root `ov_bench` selector chooses the Python backend automatically when
`--runtime onnx|torch` is present; the C++ engine rejects these runtimes.

For multi-instance performance waves, `tools/ov_bench_multi.sh` accepts
`--runtime onnx|torch` as well. In the pipeline, `--runtime` requires
`--mode multi`, raw `--model-file` targets (the `generic` suite), and FP32
(`--precisions` omitted or `FP32`); the single-process and core-scaling stages
reject it.

All performance settings match the OpenVINO multi-instance run: `--threads`,
`--instances`, `--warmup`, `--iterations`/`--duration`, `--batch`,
`--sync-start`, `--taskset-bind`, `--perf-count`, `--hyper-threading`, the
generic random-input dataset/seed defaults, and the cyclic input cursor across
warmup, timed inference and cooldown. Workers are launched through the Python
backend: `--threads` maps to ORT `intra_op_num_threads` (with one inter-op
thread, sequential execution and graph optimization enabled) and to
`torch.set_num_threads` (with one inter-op thread). OpenVINO's internal CPU
pinning and hyper-threading properties have no ORT/PyTorch equivalent; bound
waves still use external `taskset` affinity, and unbound hyper-threading waves
pass the doubled thread count.

```bash
tools/ov_bench_multi.sh --runtime onnx --mode multi \
  --model-file /path/to/new_model.onnx --input-shape pixel_values=1,3,224,224 \
  --threads 12 --taskset-bind 0 --instances 1,2,4 \
  --warmup 3 --iterations 200 --run-dir reports/baseline_onnx

tools/ov_bench_multi.sh --runtime torch --mode multi \
  --model-file /path/to/traced_model.pt --input-shape input=1,3,224,224 \
  --threads 12 --taskset-bind 0 --instances 1,2,4 \
  --warmup 3 --iterations 200 --run-dir reports/baseline_torch
```

Baseline workers write the same `results.json` / `summary.tsv` files and feed
the same `multi_instance_summary.tsv`; their result trees are separated under
`multi_instance/<suite>/<model>/bind_<n>/runtime_<runtime>/`. Case records
carry `runtime` and a `framework` block (ORT/PyTorch version, provider and
thread configuration), and `effective_config` records the requested affinity
and thread settings. The multi-instance and unified summaries also include a
`runtime` column (`openvino`, `onnx`, or `torch`). ONNX Runtime and PyTorch are
optional Python dependencies (`scripts/install_env.sh --with-optional-python`).

## Native runtime memory and release diagnostics

These tools are separate from the normal benchmark engines and are not invoked
by the standard test pipeline.

### `pred_memory` (optional native build)

Configure with `-DOVBENCH_BUILD_MEMORY=ON` to build the `pred_memory`
executable from [src/memory.cpp](../src/memory.cpp). It requires ONNX Runtime
development headers (`onnxruntime_cxx_api.h`) and a discoverable ONNX Runtime
library, and supports only registered `prediction` family models.

```bash
cmake -S "$CPP" -B "$RUN/build-memory" -DCMAKE_BUILD_TYPE=Release \
  -DOpenVINO_DIR="$OPENVINO_CMAKE_DIR" -DOVBENCH_BUILD_MEMORY=ON
cmake --build "$RUN/build-memory" --target pred_memory -j 4

# Prepare 10 deterministic random input samples per prediction model:
"$RUN/build-memory/pred_memory" --prepare /path/to/models "$RUN/memory_inputs"

# Run one serialized backend/process into a new output directory:
"$RUN/build-memory/pred_memory" /path/to/models "$RUN/memory_inputs/inputs.json" \
  MODEL_ID ov FP32 6 10 "$RUN/memory_case"
```

`--prepare` writes `inputs.json` and per-model tensor files and refuses an
existing output directory. The run form is
`pred_memory MODEL_ROOT MANIFEST MODEL BACKEND PRECISION THREADS ITERATIONS
OUTPUT`, where `BACKEND` is `ov|ort`, `PRECISION` is `FP32|BF16|FP16` (ORT is
FP32 only), and `OUTPUT` must be a new directory. Each iteration runs one
serialized inference and checks finite outputs with the expected numeric
dtypes. It writes `result.json`, `stages.jsonl` (RSS/PSS/USS/private/allocator
deltas per stage, including process baseline, compile, request, steady state
and release), `runtime_graph.json` for OV runs and `loaded_maps.txt`; failures
write `error.json`. For OV runs the source model is released immediately after
compilation. Optional environment switches: `OVBENCH_VERIFY_STABILITY` (check
same-input output MD5), `OVBENCH_THREE_BATCHES=1` (OV only, exactly 3
iterations with batch 1/2/3 inputs), `OVBENCH_CPU_PLUGIN` and
`OVBENCH_CPU_PLUGIN_CONFIG`.

### Runtime allocation trace summary

[tools/summarize_runtime_memory.py](../tools/summarize_runtime_memory.py)
summarizes an opt-in serialized CPU plugin allocation trace
(`OV_CPU_RUNTIME_MEMORY_STATS_PATH` instrumentation) without changing the
benchmark path:

```bash
python tools/summarize_runtime_memory.py --trace /path/to/runtime.jsonl --calls 10
```

It validates the expected number of completed requests and writes
`<trace>.summary.json`, `<trace>.by_stage.tsv`, `<trace>.intervals.tsv`,
`<trace>.buffers.tsv` and `<trace>.top_nodes.tsv`. These are diagnostics:
nested allocation rows are inclusive (sum only equal depth), observed
addresses/sizes are not retained-ownership or peak-memory measurements, and
there is no per-node RSS attribution.

### CPU plugin release experiments

[tools/check_mlas_source_release.py](../tools/check_mlas_source_release.py)
runs the `pred_memory` binary in isolated native processes for the
`mlas-source`, `fc-compile-artifacts` and `graph-disconnect` experiments. It
runs baseline and release variants for fixed and dynamic (3-batch) shapes,
requires same-precision output hashes and shapes to match, confirms expected
release events, and writes `summary.json` with stage deltas. The tool sets the
required experimental CPU plugin environment variables. These experiments are
destructive diagnostic checks of specific low-precision executors, not a
supported optimization or a general safety/accuracy proof.

The reference Python-IR memory diagnostic
[examples/tools/check_precision_memory.py](../examples/tools/check_precision_memory.py)
measures the Python native runtime's RSS/PSS in fresh processes for the
documented image models; it is separate from the native `pred_memory` path.

## Prepared references and diagnostic modes

[export_reference.py](../tools/export_reference.py) exports image-model
input/reference tensors. Pass the resulting manifest explicitly. The same
`--manifest` option is used for prepared input tensors (samples with `input` or
`inputs`) and image reference datasets (samples with only `outputs`, paired with
`--images`); the engine detects the input source per manifest model. `--mode
accuracy` retains dataset-level aggregate cosine behavior for existing prepared
references; it is not the per-output joint tolerance criterion of
`random-accuracy`.

`--mode all` runs performance, prepared accuracy and stability. `preprocess`
exports native image preprocessing tensors. `single` executes one prepared
sample/precision and logs stages with a configurable timeout, exiting 124 and
writing `timeout.json` on timeout. `gather-guard [--cpu-plugin FILE]` checks
Gather BF16 output and memory bounds. All are dispatched by the same main.

For a complete real-model preprocessing/inference regression:

```bash
"$PYTHON" "$CPP/examples/tests/validate_models.py" --binary "$BIN" \
  --manifest /path/to/reference/manifest.json --output "$RUN/model_validation"
```

This checks all seven image-model specifications and three precisions.
Unit tests also cover random references, tolerance search, exact integer
handling, variance, stability, default graph policies, the `--dynamic-shape`
option, PyTorch model loading, native ONNX Runtime/PyTorch baselines, runtime
memory trace summaries and the CPU plugin release experiment tool.
