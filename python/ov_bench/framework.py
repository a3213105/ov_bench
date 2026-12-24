"""Native ONNX Runtime / PyTorch performance baselines.

The generic ``--model-file`` path converts ONNX/XML/PyTorch inputs to OpenVINO
before benchmarking.  With ``--runtime onnx`` or ``--runtime torch`` the
original model runs natively instead, using the same benchmark configuration
as the OpenVINO path: identical random input generation (seed, model id,
shapes, batch), thread count, warmup/iterations/duration budget, start signal,
cyclic input cursor, latency accounting and report layout.

Native baselines are FP32 and ``--mode performance`` only.  ``--threads`` maps
to ORT ``intra_op_num_threads`` (with a single inter-op thread, sequential
execution, graph optimization enabled) and to ``torch.set_num_threads`` (with
one inter-op thread).  OpenVINO-specific plugin flags are echoed in
``effective_config``; ORT/PyTorch expose no equivalent internal pinning or
hyper-threading switches, so use external affinity (for example ``taskset``)
when needed.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import tensor_io
from .torch_model import (load_native_torch, torch_forward_params,
                          torch_input_dtypes, unwrap_torch_output,
                          validate_torch_input_names)
from .utils import OVRuntimeError, fail


class BaselineSample:
    __slots__ = ("image", "inputs", "references")

    def __init__(self, image, inputs, references):
        self.image = image
        self.inputs = inputs
        self.references = references


@dataclass
class InputDescriptor:
    name: str
    names: list = field(default_factory=list)
    dtype: str = "f32"
    dims: list = field(default_factory=list)
    shape: list = field(default_factory=list)
    partial_shape: str = ""


_ORT_TO_OV = {
    "tensor(float)": "f32",
    "tensor(double)": "f64",
    "tensor(float16)": "f16",
    "tensor(bfloat16)": "bf16",
    "tensor(int8)": "i8",
    "tensor(int16)": "i16",
    "tensor(int32)": "i32",
    "tensor(int64)": "i64",
    "tensor(uint8)": "u8",
    "tensor(uint16)": "u16",
    "tensor(uint32)": "u32",
    "tensor(uint64)": "u64",
    "tensor(bool)": "boolean",
}

_OV_TO_NUMPY = {
    "f32": np.float32,
    "f64": np.float64,
    "f16": np.float16,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "u64": np.uint64,
    "boolean": np.bool_,
}

_NUMPY_TO_OV = {np.dtype(value): key for key, value in _OV_TO_NUMPY.items()}

_REAL_GENERIC = {"f16", "bf16", "f32", "f64"}
_INT_GENERIC = {"i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"}


def _seed_generator(seed, model_id):
    entropy = seed.to_bytes(8, "little", signed=False) + model_id.encode("utf-8")
    digest = int.from_bytes(hashlib.sha256(entropy).digest()[:8], "little")
    return np.random.default_rng(digest)


def _shape_text(dims):
    if dims is None:
        return "?"
    return "[" + ",".join("?" if dim is None else str(dim) for dim in dims) + "]"


def _random_array(dtype, generator, size):
    """Same distribution and RNG call sequence as ``application.random_inputs``."""
    if dtype in _REAL_GENERIC:
        raw = generator.normal(0.0, 0.1, size)
        if dtype == "f64":
            return raw.astype(np.float64)
        if dtype == "f16":
            return raw.astype(np.float64).astype(np.float16)
        return raw.astype(np.float32)
    if dtype in _INT_GENERIC:
        return generator.integers(0, 2, size).astype(_OV_TO_NUMPY[dtype])
    if dtype == "boolean":
        return generator.random(size) < 0.75
    fail("Unsupported generic random input dtype: " + dtype)


def _numpy_to_ov_dtype(dtype):
    name = getattr(dtype, "name", str(dtype))
    if "bfloat16" in name:
        return "bf16"
    key = np.dtype(dtype)
    if key not in _NUMPY_TO_OV:
        fail("Unsupported native framework output dtype: " + str(key))
    return _NUMPY_TO_OV[key]


def _base_effective_config(o, runtime):
    config = {
        "INFERENCE_NUM_THREADS": str(o.threads),
        "NUM_STREAMS": "1",
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_PRECISION_HINT": "f32",
        "PERF_COUNT": "YES" if o.profiling else "NO",
        "RUNTIME": runtime,
    }
    # Native frameworks expose no OpenVINO pinning/HT switches; external
    # affinity is applied by the multi-instance orchestrator via taskset.
    if o.cpu_pinning is not None:
        config["REQUESTED_CPU_PINNING"] = "YES" if o.cpu_pinning else "NO"
    if o.hyper_threading is not None:
        config["REQUESTED_HYPER_THREADING"] = "YES" if o.hyper_threading else "NO"
    return config


def _find_shape_override(desc, shapes):
    matches = [key for key in shapes if key in set(desc.names)]
    if len(matches) > 1:
        fail("Multiple random shape overrides for aliases of input: " + desc.name)
    if not matches:
        return None
    return list(shapes[matches[0]])


def _resolve_onnx_shape(desc, o, declared):
    """Resolve generated shape and display dims for an ONNX input."""
    dims = None if declared is None else list(declared)
    override = _find_shape_override(desc, o.input_shapes)
    if override is not None:
        if dims is not None:
            if len(override) != len(dims):
                fail("Random shape incompatible with input: " + desc.name)
            for declared_dim, value in zip(dims, override):
                if declared_dim is not None and declared_dim != value:
                    fail("Random shape incompatible with input: " + desc.name)
        if o.batch > 0:
            if dims is None or not dims:
                fail("Static batch requires a ranked ONNX input: " + desc.name)
            if dims[0] is not None and dims[0] != o.batch:
                fail("Requested batch %d conflicts with static input batch %d for %s" % (
                    o.batch, dims[0], desc.name))
            override[0] = o.batch
            if dims[0] is None:
                dims[0] = o.batch
        return dims, list(override)
    if o.batch > 0:
        if dims is None or not dims:
            fail("Static batch requires a ranked ONNX input: " + desc.name)
        if dims[0] is not None and dims[0] != o.batch:
            fail("Requested batch %d conflicts with static input batch %d for %s" % (
                o.batch, dims[0], desc.name))
        dims[0] = o.batch
    if dims is None:
        fail("Random input requires explicit shape for dynamic rank: " + desc.name)
    shape = []
    for axis, dim in enumerate(dims):
        if dim is not None:
            shape.append(dim)
        elif axis == 0:
            shape.append(1)
        else:
            fail("Unresolved random input dimension: " + desc.name +
                 "; specify --input-shape NAME=DIM[,DIM...] for --model-file")
    return dims, shape


class OnnxRunner:
    runtime = "onnx"

    def __init__(self, path, o, out_dir):
        started = time.monotonic()
        try:
            import onnxruntime as ort
        except Exception as error:
            raise OVRuntimeError(
                "Native ONNX Runtime baseline requires onnxruntime "
                "(pip install onnxruntime): " + str(error))
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(o.threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        if o.profiling:
            options.enable_profiling = True
            options.profile_file_prefix = os.path.join(
                os.path.abspath(out_dir), "onnxruntime_profile")
        self._ort = ort
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"])
        providers = self.session.get_providers()
        if providers != ["CPUExecutionProvider"]:
            raise OVRuntimeError(
                "ONNX Runtime did not select CPU-only execution: " + repr(providers))
        self._descriptors = []
        for port in self.session.get_inputs():
            dtype = _ORT_TO_OV.get(port.type)
            if dtype is None:
                fail("Unsupported ONNX input dtype: " + str(port.type))
            declared = None
            if port.shape is not None:
                declared = [dim if isinstance(dim, int) and dim > 0 else None
                            for dim in port.shape]
            desc = InputDescriptor(name=port.name, names=[port.name], dtype=dtype)
            dims, shape = _resolve_onnx_shape(desc, o, declared)
            desc.dims = dims
            desc.shape = shape
            desc.partial_shape = _shape_text(dims)
            self._descriptors.append(desc)
        self._output_ports = []
        for port in self.session.get_outputs():
            dtype = _ORT_TO_OV.get(port.type)
            if dtype is None:
                fail("Unsupported ONNX output dtype: " + str(port.type))
            dims = None
            if port.shape is not None:
                dims = [dim if isinstance(dim, int) and dim > 0 else None
                        for dim in port.shape]
            self._output_ports.append({
                "names": [port.name],
                "shape": dims,
                "dtype": dtype,
            })
        self.output_names = [port.name for port in self.session.get_outputs()]
        self._feed = None
        self._last = None
        self.setup_seconds = time.monotonic() - started
        self._effective_config = _base_effective_config(o, "onnx")
        self._effective_config.update({
            "ORT_INTRA_OP_NUM_THREADS": str(o.threads),
            "ORT_INTER_OP_NUM_THREADS": "1",
            "ORT_EXECUTION_MODE": "ORT_SEQUENTIAL",
            "ORT_GRAPH_OPTIMIZATION_LEVEL": "ORT_ENABLE_ALL",
            "ORT_PROVIDER": "CPUExecutionProvider",
        })
        self._framework_info = {
            "runtime": "onnx",
            "onnxruntime_version": getattr(ort, "__version__", ""),
            "providers": providers,
            "session_options": {
                "intra_op_num_threads": int(o.threads),
                "inter_op_num_threads": 1,
                "execution_mode": "ORT_SEQUENTIAL",
                "graph_optimization_level": "ORT_ENABLE_ALL",
                "enable_profiling": bool(o.profiling),
            },
        }

    def descriptors(self):
        return self._descriptors

    def input_ports(self):
        return [{
            "index": index,
            "names": list(desc.names),
            "dtype": desc.dtype,
            "partial_shape": desc.partial_shape,
        } for index, desc in enumerate(self._descriptors)]

    def output_ports(self):
        return [dict(port) for port in self._output_ports]

    def effective_config(self):
        return dict(self._effective_config)

    def framework_info(self):
        return dict(self._framework_info)

    def inference_context(self):
        return contextlib.nullcontext()

    def bind(self, sample):
        by_name = {name: tensor for name, tensor in sample.inputs}
        feed = {}
        for desc in self._descriptors:
            if desc.name not in by_name:
                fail("Missing input tensor: " + desc.name)
            array = tensor_io.to_numpy(by_name[desc.name])
            if desc.dtype == "bf16":
                try:
                    import ml_dtypes
                    feed[desc.name] = np.ascontiguousarray(
                        array.astype(ml_dtypes.bfloat16))
                except Exception as error:
                    raise OVRuntimeError(
                        "Native ONNX Runtime bfloat16 inputs require ml_dtypes: " +
                        str(error))
            else:
                target = _OV_TO_NUMPY.get(desc.dtype, np.float32)
                feed[desc.name] = np.ascontiguousarray(array, dtype=target)
        self._feed = feed

    def infer(self):
        self._last = self.session.run(self.output_names, self._feed)

    def copy_outputs(self):
        outputs = []
        for array in self._last:
            array = np.asarray(array)
            dtype = _numpy_to_ov_dtype(array.dtype)
            if dtype == "bf16":
                array = array.astype(np.float32)
            outputs.append(tensor_io.from_numpy(
                np.ascontiguousarray(array), dtype, shape=list(array.shape)))
        return outputs


class TorchRunner:
    runtime = "torch"

    def __init__(self, path, o, out_dir):
        del out_dir
        started = time.monotonic()
        model, torch, metadata, default_shapes = load_native_torch(path)
        self.torch = torch
        self.model = model
        self._torch_dtype_to_ov = {
            torch.float32: "f32",
            torch.float64: "f64",
            torch.float16: "f16",
            torch.bfloat16: "bf16",
            torch.int8: "i8",
            torch.int16: "i16",
            torch.int32: "i32",
            torch.int64: "i64",
            torch.uint8: "u8",
            torch.bool: "boolean",
        }
        self._ov_to_torch = {name: dtype for dtype, name in self._torch_dtype_to_ov.items()}
        try:
            torch.set_num_threads(int(o.threads))
        except Exception as error:
            raise OVRuntimeError("Unable to configure PyTorch threads: " + str(error))
        if hasattr(torch, "set_num_interop_threads"):
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        forward_params = torch_forward_params(self.model)
        input_dtypes = torch_input_dtypes(self.model, torch)
        explicit = bool(o.input_shapes)
        shapes = ({str(name): [int(dim) for dim in dims]
                   for name, dims in o.input_shapes.items()}
                  if explicit else
                  {str(name): [int(dim) for dim in dims]
                   for name, dims in default_shapes.items()})
        if not shapes:
            fail("PyTorch baseline requires --input-shape NAME=DIM[,DIM...] "
                 "unless the model has HuggingFace default shapes")
        validate_torch_input_names(self.model, shapes)
        dtype_overrides = {str(name): dtype for name, dtype in o.input_dtypes.items()}
        unresolved_dtypes = [name for name in dtype_overrides if name not in shapes]
        if unresolved_dtypes:
            fail("PyTorch model input name/dtype mismatch: --input-dtype names %s "
                 "are not in the model inputs %s" % (unresolved_dtypes, list(shapes)))
        ordered = []
        remaining = dict(shapes)
        for name in forward_params:
            if name in remaining:
                ordered.append((name, remaining.pop(name)))
        ordered.extend(remaining.items())
        self._descriptors = []
        for name, dims in ordered:
            if not dims:
                fail("PyTorch baseline input requires a ranked shape: " + name)
            shape = list(dims)
            if o.batch > 0:
                shape[0] = o.batch
            dtype = dtype_overrides.get(name, input_dtypes.get(name, "f32"))
            self._descriptors.append(InputDescriptor(
                name=name, names=[name], dtype=dtype,
                dims=list(shape), shape=list(shape),
                partial_shape=_shape_text(shape)))
        self._last = None
        self._positional = None
        self._bound = None
        self._use_keyword = bool(forward_params) and all(
            desc.name in forward_params for desc in self._descriptors)
        self.setup_seconds = time.monotonic() - started
        self._effective_config = _base_effective_config(o, "torch")
        self._effective_config.update({
            "TORCH_NUM_THREADS": str(torch.get_num_threads()),
            "TORCH_NUM_INTEROP_THREADS": str(self._interop_threads(torch)),
        })
        self._framework_info = {
            "runtime": "torch",
            "torch_version": getattr(torch, "__version__", ""),
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": self._interop_threads(torch),
            "loader": metadata.get("loader", metadata.get("format", "torch")),
        }

    @staticmethod
    def _interop_threads(torch):
        try:
            return torch.get_num_interop_threads()
        except Exception:
            return 1

    def descriptors(self):
        return self._descriptors

    def input_ports(self):
        return [{
            "index": index,
            "names": list(desc.names),
            "dtype": desc.dtype,
            "partial_shape": desc.partial_shape,
        } for index, desc in enumerate(self._descriptors)]

    def output_ports(self):
        if not self._last:
            return []
        ports = []
        for index, tensor in enumerate(self._last):
            dtype = self._torch_dtype_to_ov.get(tensor.dtype)
            if dtype is None:
                fail("Unsupported PyTorch output dtype: " + str(tensor.dtype))
            ports.append({
                "names": ["output_%d" % index],
                "shape": [int(dim) for dim in tensor.shape],
                "dtype": dtype,
            })
        return ports

    def effective_config(self):
        return dict(self._effective_config)

    def inference_context(self):
        return self.torch.inference_mode()

    def framework_info(self):
        return dict(self._framework_info)

    def bind(self, sample):
        torch = self.torch
        by_name = {name: tensor for name, tensor in sample.inputs}
        tensors = []
        for desc in self._descriptors:
            if desc.name not in by_name:
                fail("Missing input tensor: " + desc.name)
            target_dtype = self._ov_to_torch.get(desc.dtype)
            if target_dtype is None:
                fail("Unsupported PyTorch input dtype: " + str(desc.dtype))
            array = tensor_io.to_numpy(by_name[desc.name])
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            if tensor.dtype != target_dtype:
                tensor = tensor.to(target_dtype)
            tensors.append(tensor)
        if self._use_keyword:
            self._bound = {desc.name: tensor
                           for desc, tensor in zip(self._descriptors, tensors)}
            self._positional = None
        else:
            self._bound = None
            self._positional = tuple(tensors)

    def infer(self):
        if self._use_keyword:
            output = self.model(**self._bound)
        else:
            output = self.model(*self._positional)
        unwrapped = unwrap_torch_output(output, self.torch)
        if isinstance(unwrapped, self.torch.Tensor):
            self._last = [unwrapped]
        elif isinstance(unwrapped, (tuple, list)):
            self._last = [item for item in unwrapped
                          if isinstance(item, self.torch.Tensor)]
        else:
            raise OVRuntimeError(
                "PyTorch model output is not a tensor or tensor sequence")

    def copy_outputs(self):
        outputs = []
        for tensor in self._last:
            dtype = self._torch_dtype_to_ov.get(tensor.dtype)
            if dtype is None:
                fail("Unsupported PyTorch output dtype: " + str(tensor.dtype))
            cpu_tensor = tensor.detach().to("cpu").contiguous()
            if dtype == "bf16":
                array = cpu_tensor.float().numpy()
            else:
                array = cpu_tensor.numpy()
            outputs.append(tensor_io.from_numpy(
                array, dtype, shape=list(array.shape)))
        return outputs


def create_runner(o, model_path, out_dir):
    if o.runtime == "onnx":
        return OnnxRunner(Path(model_path), o, out_dir)
    if o.runtime == "torch":
        return TorchRunner(Path(model_path), o, out_dir)
    fail("Unsupported native --runtime: " + str(o.runtime))


def generate_samples(o, model_id, runner):
    generator = _seed_generator(o.seed, model_id)
    descriptors = runner.descriptors()
    samples = []
    for sample_index in range(o.random_samples):
        inputs = []
        for desc in descriptors:
            size = int(np.prod(desc.shape)) if desc.shape else 1
            array = _random_array(desc.dtype, generator, size)
            tensor = tensor_io.from_numpy(array, desc.dtype, shape=list(desc.shape))
            inputs.append((desc.name, tensor))
        samples.append(BaselineSample("synthetic_%02d" % sample_index, inputs, []))
    if not samples:
        raise OVRuntimeError("Empty input dataset: " + model_id)
    return samples


def write_runtime_graph(out_dir, runner):
    from .utils import write_json
    write_json(os.path.join(out_dir, "runtime_graph.json"), {
        "runtime": runner.runtime,
        "runtime_graph_available": False,
        "nodes": [],
        "note": "Runtime graph is only available for the OpenVINO backend; "
                "native framework baselines execute the original model.",
    })



def input_analysis(o, spec, samples, runner):
    inputs_desc = runner.input_ports()
    for index in range(len(inputs_desc)):
        generated = [{
            "sample": sample.image,
            "tensor": tensor_io.tensor_info(sample.inputs[index][1]),
        } for sample in samples]
        inputs_desc[index]["samples"] = generated
    return {
        "model_file": o.model_file,
        "runtime": runner.runtime,
        "seed": o.seed,
        "samples": len(samples),
        "inputs": inputs_desc,
        "generation": "Floating: normal(0,0.1); integer: uniform {0,1}; "
                      "boolean: Bernoulli(0.75)",
        "scope": "Synthetic inputs do not infer index bounds, shape tensor "
                 "values, or application semantics.",
    }