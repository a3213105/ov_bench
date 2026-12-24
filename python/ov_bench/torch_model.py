"""PyTorch model loading for generic ``--model-file`` support.

The Python backend accepts PyTorch model files in addition to ONNX and XML/BIN
IR files. Supported inputs:

* TorchScript or pickled ``torch.nn.Module`` files (``.pt``, ``.pth``,
  ``.torchscript``).
* HuggingFace model directories (``config.json`` plus ``model.safetensors`` /
  ``pytorch_model.bin``) or one of their weight files (e.g. ``model.safetensors``
  with a sibling ``config.json``). These require ``transformers`` and
  ``safetensors``.

The loaded PyTorch module is converted to an OpenVINO model in memory with
``ov.convert_model`` and then handled exactly like any other generic model
(performance, accuracy, stability, all, preprocess). Example inputs are built
from the supplied ``--input-shape`` values; for HuggingFace image models the
shape is also derived from ``config.json`` / ``preprocessor_config.json`` when
no explicit shape is given.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import openvino as ov

from .utils import OVRuntimeError

_TORCH_SUFFIXES = {".pt", ".pth", ".torchscript"}
_WEIGHT_SUFFIXES = {".safetensors"}
_HF_WEIGHT_NAMES = {
    "model.safetensors", "pytorch_model.bin",
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
}


def _import_torch():
    try:
        import torch
    except Exception as error:
        raise OVRuntimeError(
            "PyTorch model support requires torch: " + str(error))
    _ensure_jit_api(torch)
    return torch


def _ensure_jit_api(torch):
    """Restore torch.jit helpers that some PyTorch builds no longer re-export.

    OpenVINO's PyTorch decoder calls ``torch.jit.trace`` / ``torch.jit.script``
    / ``torch.jit.load``. Recent development builds (for example 2.17 dev) may
    keep those functions in the ``torch.jit._trace`` / ``_script`` /
    ``_serialization`` submodules without exporting them on ``torch.jit``.
    """
    try:
        jit = torch.jit
    except Exception:
        return
    if not hasattr(jit, "trace"):
        try:
            from torch.jit import _trace
            jit.trace = _trace.trace
        except Exception:
            pass
    if not hasattr(jit, "script"):
        try:
            from torch.jit import _script
            jit.script = _script.script
        except Exception:
            pass
    if not hasattr(jit, "load"):
        try:
            from torch.jit import _serialization
            jit.load = _serialization.load
        except Exception:
            pass
    if not hasattr(jit, "save"):
        try:
            from torch.jit import _serialization
            jit.save = _serialization.save
        except Exception:
            pass


def _has_hf_config(directory: Path) -> bool:
    return (directory / "config.json").is_file()


def _is_hf_weight_name(name: str) -> bool:
    name = name.lower()
    return (name in _HF_WEIGHT_NAMES or name.endswith(".safetensors")
            or name == "pytorch_model.bin"
            or (name.startswith("pytorch_model-") and name.endswith(".bin")))


def _has_hf_weights(directory: Path) -> bool:
    try:
        for item in directory.iterdir():
            if item.is_file() and _is_hf_weight_name(item.name):
                return True
    except OSError:
        return False
    return False


def hf_model_dir(path) -> Path | None:
    """Return the HuggingFace model directory for *path*, if applicable."""
    path = Path(path)
    if path.is_dir():
        return path if (_has_hf_config(path) and _has_hf_weights(path)) else None
    parent = path.parent
    if not (_has_hf_config(parent) and _is_hf_weight_name(path.name)):
        return None
    return parent


def is_torch_model_path(path) -> bool:
    path = Path(path)
    if hf_model_dir(path) is not None:
        return True
    suffix = path.suffix.lower()
    if suffix in _TORCH_SUFFIXES:
        return True
    if suffix in _WEIGHT_SUFFIXES:
        # Treat bare safetensors files as PyTorch inputs so the loader can give
        # a clear config.json error instead of an OpenVINO format failure.
        return True
    return False


def _load_hf_model(model_dir: Path, torch):
    try:
        from transformers import AutoModel
    except Exception as error:
        raise OVRuntimeError(
            "PyTorch HuggingFace model loading requires transformers and "
            "safetensors (pip install transformers safetensors): " + str(error))
    model = None
    last_type_error = None
    for key in ("dtype", "torch_dtype"):
        try:
            model = AutoModel.from_pretrained(
                str(model_dir), **{key: torch.float32}, local_files_only=True)
            break
        except (TypeError, ValueError) as error:
            last_type_error = error
            model = None
    if model is None:
        try:
            model = AutoModel.from_pretrained(
                str(model_dir), local_files_only=True)
        except Exception as error:
            raise OVRuntimeError(
                "Unable to load PyTorch model %s: %s%s" % (
                    model_dir, error,
                    " (%s)" % last_type_error if last_type_error else ""))
    try:
        model = model.to(device="cpu", dtype=torch.float32)
    except Exception:
        model = model.cpu().float()
    return model.eval(), {
        "loader": "transformers.AutoModel.from_pretrained",
        "model_dir": str(model_dir),
    }


def _load_torch_file(path: Path, torch):
    model = None
    jit_error = None
    try:
        model = torch.jit.load(str(path), map_location="cpu")
    except Exception as error:
        jit_error = error
    if model is None:
        try:
            try:
                model = torch.load(str(path), map_location="cpu",
                                   weights_only=False)
            except TypeError:
                model = torch.load(str(path), map_location="cpu")
        except Exception as error:
            raise OVRuntimeError(
                "Unable to load PyTorch model %s: %s (TorchScript load error: %s)"
                % (path, error, jit_error))
    if not isinstance(model, torch.nn.Module):
        if isinstance(model, dict):
            for key in ("model", "module"):
                if isinstance(model.get(key), torch.nn.Module):
                    model = model[key]
                    break
        if not isinstance(model, torch.nn.Module):
            raise OVRuntimeError(
                "PyTorch file %s does not contain an nn.Module; state_dict-only "
                "files cannot be converted (use a TorchScript/pickled module or "
                "a HuggingFace model directory with config.json)" % path)
    try:
        model = model.float()
    except Exception:
        pass
    return model.eval(), {"path": str(path), "format": "torchscript-or-pickle"}


def _unwrap_output(output, torch):
    if isinstance(output, torch.Tensor):
        return output
    last_hidden = getattr(output, "last_hidden_state", None)
    if isinstance(last_hidden, torch.Tensor):
        return last_hidden
    if isinstance(output, dict) or hasattr(output, "keys"):
        try:
            for key in ("last_hidden_state", "logits"):
                if key in output and isinstance(output[key], torch.Tensor):
                    return output[key]
            tensors = [output[key] for key in output
                       if isinstance(output[key], torch.Tensor)]
            if len(tensors) == 1:
                return tensors[0]
            if tensors:
                return tuple(tensors)
        except Exception:
            pass
    if isinstance(output, (tuple, list)):
        tensors = [item for item in output if isinstance(item, torch.Tensor)]
        if len(tensors) == 1:
            return tensors[0]
        if tensors:
            return tuple(tensors)
    return output


def _adapter_module(model, torch):
    class OutputAdapter(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *args, **kwargs):
            return _unwrap_output(self.module(*args, **kwargs), torch)

    return OutputAdapter(model).eval()


def _schema_parameters(model):
    try:
        schema = model.forward.schema
    except Exception:
        return []
    arguments = getattr(schema, "arguments", None)
    if arguments is None:
        return []
    parameters = []
    for argument in arguments:
        name = getattr(argument, "name", "")
        if name:
            parameters.append((name, inspect.Parameter.empty))
    return parameters


def _forward_parameters(model):
    try:
        signature = inspect.signature(model.forward)
    except Exception:
        signature = None
    parameters = []
    if signature is not None:
        for name, parameter in signature.parameters.items():
            if name == "self" or name.startswith("_"):
                continue
            if parameter.kind in (inspect.Parameter.VAR_POSITIONAL,
                                  inspect.Parameter.VAR_KEYWORD):
                continue
            parameters.append((name, parameter.annotation))
    if parameters:
        return parameters
    return [(name, annotation) for name, annotation in _schema_parameters(model)
            if name != "self" and not name.startswith("_")]


def _required_forward_params(model):
    """Return required Python forward parameter names when introspectable."""
    try:
        signature = inspect.signature(model.forward)
    except Exception:
        return []
    required = []
    for name, parameter in signature.parameters.items():
        if name == "self" or name.startswith("_"):
            continue
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL,
                              inspect.Parameter.VAR_KEYWORD):
            continue
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
    return required


def _forward_params(model):
    return [name for name, _annotation in _forward_parameters(model)]


_TORCH_DTYPE_TEXT = {
    "bool": "boolean",
    "torch.bool": "boolean",
    "BoolTensor": "boolean",
    "int8": "i8",
    "torch.int8": "i8",
    "CharTensor": "i8",
    "int16": "i16",
    "torch.int16": "i16",
    "ShortTensor": "i16",
    "int32": "i32",
    "torch.int32": "i32",
    "IntTensor": "i32",
    "int64": "i64",
    "torch.int64": "i64",
    "LongTensor": "i64",
    "uint8": "u8",
    "torch.uint8": "u8",
    "ByteTensor": "u8",
    "float16": "f16",
    "torch.float16": "f16",
    "HalfTensor": "f16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    "BFloat16Tensor": "bf16",
    "float32": "f32",
    "torch.float32": "f32",
    "FloatTensor": "f32",
    "float": "f32",
    "float64": "f64",
    "torch.float64": "f64",
    "DoubleTensor": "f64",
    "double": "f64",
}


def _annotation_dtype(annotation, torch):
    if annotation is inspect.Parameter.empty or annotation is None:
        return "f32"
    args = getattr(annotation, "__args__", None)
    if args:
        remaining = [item for item in args if item is not type(None)]
        if len(remaining) == 1:
            return _annotation_dtype(remaining[0], torch)
    if isinstance(annotation, torch.dtype):
        return _TORCH_DTYPE_TEXT.get(str(annotation), "f32")
    if isinstance(annotation, str):
        text = annotation.strip()
        if ("|" in text or "Union[" in text or
                text.startswith("Optional[") or
                text.startswith("typing.Optional[") or
                text.startswith("typing.Union[")):
            cleaned = (text.replace("typing.", "").replace("Optional[", "")
                       .replace("Union[", "").replace("]", ""))
            for group in cleaned.split("|"):
                for part in group.split(","):
                    part = part.strip()
                    if part and part not in ("None", "NoneType", ""):
                        dtype = _annotation_dtype(part, torch)
                        if dtype != "f32" or "Tensor" in part or part in _TORCH_DTYPE_TEXT:
                            return dtype
            return "f32"
        if text in _TORCH_DTYPE_TEXT:
            return _TORCH_DTYPE_TEXT[text]
        short = text.rsplit(".", 1)[-1]
        if short in _TORCH_DTYPE_TEXT:
            return _TORCH_DTYPE_TEXT[short]
        return "f32"
    name = getattr(annotation, "__name__", None)
    if name in _TORCH_DTYPE_TEXT:
        return _TORCH_DTYPE_TEXT[name]
    return "f32"


def torch_input_dtypes(model, torch):
    """Infer OV dtype names for a PyTorch forward signature (default f32)."""
    return {name: _annotation_dtype(annotation, torch)
            for name, annotation in _forward_parameters(model)}


def validate_torch_input_names(model, shapes):
    if not shapes:
        return
    forward_params = _forward_params(model)
    if not forward_params:
        return
    unresolved = [key for key in shapes if key not in forward_params]
    if unresolved:
        raise OVRuntimeError(
            "PyTorch model input name/shape mismatch: --input-shape names %s "
            "do not match forward parameters %s" % (unresolved, forward_params))
    missing = [name for name in _required_forward_params(model)
               if name not in shapes]
    if missing:
        raise OVRuntimeError(
            "PyTorch model requires missing input(s) %s; forward parameters are %s"
            % (missing, forward_params))


def _shape_value(value):
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        if value[0] == value[1] and isinstance(value[0], int) and value[0] > 0:
            return value[0]
    if isinstance(value, dict):
        for key in ("height", "width", "shortest_edge"):
            if isinstance(value.get(key), int) and value[key] > 0:
                return value[key]
    return None


def _hf_default_shapes(model_dir: Path):
    """Derive a default single-image input shape from HuggingFace config."""
    config = {}
    for name in ("config.json", "preprocessor_config.json"):
        path = model_dir / name
        if not path.is_file():
            continue
        try:
            loaded = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(loaded, dict):
            config.update({key: value for key, value in loaded.items()
                           if value is not None})
    channels = config.get("num_channels")
    if not isinstance(channels, int) or channels <= 0:
        channels = 3
    size = None
    for key in ("image_size", "size", "crop_size"):
        size = _shape_value(config.get(key))
        if size is not None:
            break
    if size is None:
        return {}
    return {"pixel_values": [1, channels, size, size]}


def _build_example_input(model, input_shapes, torch):
    shapes = {}
    for name, dims in (input_shapes or {}).items():
        shapes[str(name)] = [int(dim) for dim in dims]
    if not shapes:
        return None, shapes
    tensors = {name: torch.zeros(*shape, dtype=torch.float32)
               for name, shape in shapes.items()}
    if len(tensors) == 1:
        return next(iter(tensors.values())), shapes
    order = _forward_params(model)
    ordered = []
    remaining = dict(tensors)
    for name in order:
        if name in remaining:
            ordered.append(remaining.pop(name))
    ordered.extend(remaining.values())
    return tuple(ordered), shapes


def _align_input_names(model, shapes):
    if not shapes:
        return
    keys = list(shapes)
    matched = []
    for key in keys:
        if any(key in set(port.get_names()) for port in model.inputs):
            matched.append(key)
    unresolved = [key for key in keys if key not in matched]
    if not unresolved:
        return
    unmatched_ports = []
    for port in model.inputs:
        names = set(port.get_names())
        if not any(key in names for key in matched):
            unmatched_ports.append(port)
    if len(unresolved) != len(unmatched_ports):
        available = []
        for port in model.inputs:
            available.extend(sorted(port.get_names()))
        raise OVRuntimeError(
            "PyTorch model input name/shape mismatch: --input-shape names %s do "
            "not match converted model inputs %s" % (unresolved, available))
    for port, key in zip(unmatched_ports, unresolved):
        try:
            port.get_tensor().set_names({key})
        except Exception:
            pass


def _convert_with_example(model, example_input, shapes, torch):
    adapter = _adapter_module(model, torch)
    try:
        ov_model = ov.convert_model(adapter, example_input=example_input)
    except Exception as error:
        raise OVRuntimeError(
            "Unable to convert PyTorch model to OpenVINO: %s" % error)
    _align_input_names(ov_model, shapes)
    return ov_model


def _convert_without_example(model):
    try:
        ov_model = ov.convert_model(model)
    except Exception as error:
        raise OVRuntimeError(
            "Unable to convert PyTorch model to OpenVINO without example inputs; "
            "pass --input-shape NAME=DIM[,DIM...] or use a HuggingFace model "
            "directory with config.json: %s" % error)
    return ov_model


def _reshape_from_defaults(ov_model, shapes):
    """Apply HuggingFace-derived shapes when the user did not override them.

    Dynamic leading batch is preserved so ``--batch N`` can still reshape the
    model later; spatial/channel dimensions become static so generic random
    input generation works without an explicit ``--input-shape``.
    """
    if not shapes or len(ov_model.inputs) != 1:
        return
    name, dims = next(iter(shapes.items()))
    if len(dims) == 0:
        return
    target = list(dims)
    target[0] = -1
    try:
        ov_model.reshape({ov_model.input(0).get_any_name(): target})
    except Exception:
        pass


def load_native_torch(path):
    """Load the original PyTorch module for native baseline execution.

    Returns ``(model, torch, metadata, default_shapes)`` without converting the
    module to OpenVINO.
    """
    path = Path(path)
    torch = _import_torch()
    model_dir = hf_model_dir(path)
    default_shapes = {}
    if model_dir is not None:
        model, metadata = _load_hf_model(model_dir, torch)
        default_shapes = _hf_default_shapes(model_dir)
    elif path.is_dir():
        raise OVRuntimeError(
            "Unsupported PyTorch model directory %s: expected a HuggingFace "
            "checkpoint containing config.json" % path)
    elif path.suffix.lower() in _WEIGHT_SUFFIXES:
        raise OVRuntimeError(
            "HuggingFace weight file %s requires a sibling config.json" % path)
    else:
        model, metadata = _load_torch_file(path, torch)
    return model, torch, metadata, default_shapes


def torch_forward_params(model):
    return _forward_params(model)


def unwrap_torch_output(output, torch):
    return _unwrap_output(output, torch)


def default_input_shapes(path):
    """HuggingFace config-derived default input shapes for *path*, if any."""
    model_dir = hf_model_dir(path)
    return _hf_default_shapes(model_dir) if model_dir is not None else {}


def load_torch_model(path, input_shapes=None, dynamic_shape=False):
    """Load a PyTorch model file/directory and convert it to OpenVINO."""
    path = Path(path)
    shapes = {str(name): [int(dim) for dim in dims]
              for name, dims in (input_shapes or {}).items()}
    model, torch, metadata, default_shapes = load_native_torch(path)
    validate_torch_input_names(model, shapes)
    forward_params = _forward_params(model)
    if len(shapes) == 1 and len(forward_params) > 1:
        single_name = next(iter(shapes))
        if single_name != forward_params[0]:
            raise OVRuntimeError(
                "PyTorch conversion with a single --input-shape requires the "
                "first forward parameter %s (got %s); specify all model inputs"
                % (forward_params[0], single_name))

    effective_shapes = shapes or default_shapes
    example_input, effective_shapes = _build_example_input(
        model, effective_shapes, torch)
    if example_input is not None:
        ov_model = _convert_with_example(
            model, example_input, effective_shapes, torch)
        if not shapes and not dynamic_shape:
            _reshape_from_defaults(ov_model, default_shapes)
    else:
        ov_model = _convert_without_example(model)
        _align_input_names(ov_model, effective_shapes)

    if len(ov_model.inputs) == 0 or len(ov_model.outputs) == 0:
        raise OVRuntimeError("Converted PyTorch model has no inputs or outputs")
    return ov_model
