"""Size measurements: bytes on disk, bytes by tensor type, and the estimate from a parameter count."""

import json
import math
import struct
from pathlib import Path

import onnx


def estimate_weight_bytes(parameters, bits):
    """Raw weight storage: parameter count x bits / 8, rounded up to a whole byte."""
    return math.ceil(parameters * bits / 8)


def file_bytes(path):
    """Size of a file on disk, in bytes."""
    return Path(path).stat().st_size


def onnx_tensor_bytes(path):
    """Stored tensors of an ONNX file, grouped by data type.

    Returns {dtype name: {"tensors": n, "elements": n, "bytes": n}}.
    """
    model = onnx.load(str(path), load_external_data=False)
    out = {}
    for init in model.graph.initializer:
        name = onnx.TensorProto.DataType.Name(init.data_type)
        elements = math.prod(init.dims) if len(init.dims) else 1
        width = onnx.helper.tensor_dtype_to_np_dtype(init.data_type).itemsize
        row = out.setdefault(name, {"tensors": 0, "elements": 0, "bytes": 0})
        row["tensors"] += 1
        row["elements"] += elements
        row["bytes"] += elements * width
    return out


def onnx_node_counts(path):
    """Nodes of an ONNX graph counted by operator type: {op_type: count}."""
    model = onnx.load(str(path), load_external_data=False)
    counts = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts


def operator_rows(old, new, only=None):
    """[(operator, old count, new count)] for the table of two graphs.

    With `only` (a list of operator names) exactly those, in that order. Otherwise every operator whose
    count changed, plus MatMul, sorted by name.
    """
    names = list(only) if only else sorted({op for op in {*old, *new} if old.get(op, 0) != new.get(op, 0)} | {"MatMul"})
    return [(op, old.get(op, 0), new.get(op, 0)) for op in names]


def safetensors_files(path):
    """The .safetensors files at `path`: the file itself, or the ones inside a folder (sorted). [] when none."""
    path = Path(path)
    return [path] if path.is_file() else sorted(path.glob("*.safetensors"))


def safetensors_tensors(files):
    """Every tensor of the files, from their JSON headers only (no tensor data is read, no torch needed).

    Returns [{"name", "dtype", "elements", "bytes", "role"}].
    """
    tensors = []
    for path in files:
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            low, high = info["data_offsets"]
            tensors.append({"name": name, "dtype": info["dtype"], "elements": math.prod(info["shape"]),
                            "bytes": high - low, "role": tensor_role(name)})
    return tensors


def tensor_role(name):
    """embedding, packed codes, scales, or the rest, from the tensor's name (GPTQ and compressed-tensors layouts)."""
    if "embed_tokens" in name or name.endswith("embeddings.weight"):
        return "embedding"
    if name.endswith(("weight_packed", "qweight")):
        return "packed codes"
    if name.endswith(("weight_scale", ".scales")):
        return "scales"
    return "the rest"


def group_tensors(tensors, key):
    """{key value: {"tensors": n, "elements": n, "bytes": n}} for key 'dtype' or 'role'."""
    out = {}
    for t in tensors:
        row = out.setdefault(t[key], {"tensors": 0, "elements": 0, "bytes": 0})
        row["tensors"] += 1
        row["elements"] += t["elements"]
        row["bytes"] += t["bytes"]
    return out
