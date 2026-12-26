"""What the file says: every row is class `stored`, read from a header, a tensor table or the graph."""

import json
import math
import struct
from pathlib import Path

import onnx

from quantkit.audit import row, table_sha256
from quantkit.measure.gguf_info import bits_per_weight, by_type, read_gguf, unaligned_rows
from quantkit.measure.size import onnx_node_counts, onnx_tensor_bytes, safetensors_files, safetensors_tensors

DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
               "F8_E4M3": 1, "F8_E5M2": 1}


def _stored(section, item, value, source):
    return row(section, item, value, "stored", source)


# ---- GGUF ------------------------------------------------------------------------------------------------------------

def gguf_table_sha256(info):
    return table_sha256([f"{t['name']}|{t['type']}|{t['elements']}" for t in info["tensors"]])


def gguf_rows(path):
    info = read_gguf(path)
    src = f"GGUF tensor table of {Path(path).name}"
    rows = []
    types = by_type(info["tensors"])
    for type_name, entry in types.items():
        rows.append(_stored("dtype", f"tensors stored as {type_name}", entry["tensors"], src))
    rows.append(_stored("dtype", "tensors in the file", len(info["tensors"]), src))
    whole, _ = bits_per_weight(info)
    rows.append(_stored("dtype", "bits per weight, whole file", f"{whole:.2f}", src))
    for type_name, entry in types.items():
        rows.append(_stored("packing", f"bits per weight of {type_name} tensors",
                            f"{entry['bytes'] * 8 / entry['elements']:.4f}", src))
    count, _ = unaligned_rows(info["tensors"])
    rows.append(_stored("packing", "tensors in a 32-value type because their rows are not a multiple of 256", count, src))
    return rows


# ---- safetensors: a folder, or the header saved as text -------------------------------------------------------------

def tensors_from_header(header):
    """[{"name", "dtype", "shape", "elements", "bytes"}] from a safetensors header dict."""
    out = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        low, high = info["data_offsets"]
        out.append({"name": name, "dtype": info["dtype"], "shape": info["shape"],
                    "elements": math.prod(info["shape"]), "bytes": high - low})
    return out


def read_header(path):
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(length))


def safetensors_table_sha256(tensors):
    return table_sha256([f"{t['name']}|{t['dtype']}|{list(t['shape'])}" for t in tensors])


def suffix_of(name):
    return name.rsplit(".", 1)[-1]


def _config_rows(config, source):
    rows = []
    if not config:
        return rows
    rows.append(_stored("dtype", "quantization_config: quant_method", config.get("quant_method"), source))
    rows.append(_stored("dtype", "quantization_config: format", config.get("format"), source))
    for group, spec in (config.get("config_groups") or {}).items():
        for part in ("weights", "input_activations"):
            entry = spec.get(part)
            if not entry:
                rows.append(_stored("dtype", f"quantization_config: {part}", "none (not quantized)", source))
                continue
            if part == "input_activations":
                kind = "dynamic" if entry.get("dynamic") else "static"
                rows.append(_stored("dtype", "quantization_config: input_activations",
                                    f"{kind}, {entry.get('strategy')}, {entry.get('num_bits')}-bit {entry.get('type')}",
                                    source))
            for key in ("num_bits", "type", "strategy", "group_size", "scale_dtype"):
                if entry.get(key) is not None:
                    rows.append(_stored("packing" if key in ("group_size", "scale_dtype") else "dtype",
                                        f"quantization_config: {part} {key}", entry[key], source))
    rows.append(_stored("dtype", "quantization_config: ignore", ", ".join(config.get("ignore") or []) or "none", source))
    return rows


def _tensor_rows(tensors, config, source):
    rows = []
    groups = {}
    for t in tensors:
        key = (suffix_of(t["name"]), t["dtype"])
        groups[key] = groups.get(key, 0) + 1
    for (suffix, dtype), count in sorted(groups.items(), key=lambda kv: (-kv[1], kv[0])):
        rows.append(_stored("dtype", f"{suffix} stored as {dtype}", count, source))
    packed = [t for t in tensors if suffix_of(t["name"]) == "weight_packed"]
    if packed:
        sample = next((t for t in packed if "layers.12.self_attn.q_proj" in t["name"]), packed[0])
        rows.append(_stored("packing", sample["name"], f"{sample['dtype']} {sample['shape']}", source))
        bits = 4
        for spec in ((config or {}).get("config_groups") or {}).values():
            bits = (spec.get("weights") or {}).get("num_bits", bits)
        rows.append(_stored("packing", "elements per byte in weight_packed", 8 // bits, source))
    quantized = [t for t in tensors if suffix_of(t["name"]) in ("weight_packed", "weight_scale", "weight_global_scale")
                 or (suffix_of(t["name"]) == "weight" and t["dtype"].startswith("F8"))]
    if quantized:
        values = 0
        for t in tensors:
            if suffix_of(t["name"]) == "weight_packed":
                values += t["elements"] * 2
            elif suffix_of(t["name"]) == "weight" and t["dtype"].startswith("F8"):
                values += t["elements"]
        spent = sum(t["bytes"] for t in quantized)
        if values:
            rows.append(_stored("packing", "bits per value in the quantized layers, scales included",
                                f"{spent * 8 / values:.4g}" if spent * 8 / values != round(spent * 8 / values, 2) else
                                f"{spent * 8 / values:.2f}", source))
    return rows


def folder_rows(path):
    path = Path(path)
    files = safetensors_files(path)
    if not files:
        raise ValueError(f"no .safetensors file in {path}")
    tensors = []
    for f in files:
        tensors += tensors_from_header(read_header(f))
    config = None
    config_file = path / "config.json" if path.is_dir() else None
    if config_file and config_file.is_file():
        config = json.loads(config_file.read_text()).get("quantization_config")
    source = f"safetensors header of {path.name}"
    return _tensor_rows(tensors, config, source) + _config_rows(config, f"config.json of {path.name}")


def header_rows(path):
    """Rows from a saved header file (supplied/headers/*.json): the same rows a built checkpoint would give."""
    saved = json.loads(Path(path).read_text())
    if isinstance(saved.get("header"), dict):          # wrapped: {"header": ..., "quantization_config": ...}
        header, config = saved["header"], saved.get("quantization_config")
    else:                                               # the plain safetensors header a capture saves as header.json
        header, config = saved, None
    source = f"saved safetensors header ({Path(path).name})"
    return _tensor_rows(tensors_from_header(header), config, source) + _config_rows(config, source)


def folder_table(path):
    tensors = []
    for f in safetensors_files(Path(path)):
        tensors += tensors_from_header(read_header(f))
    return tensors


# ---- ONNX ------------------------------------------------------------------------------------------------------------

FLOAT8_TYPES = {"FLOAT8E4M3FN", "FLOAT8E4M3FNUZ", "FLOAT8E5M2", "FLOAT8E5M2FNUZ"}
DEQUANT_OPS = {"DequantizeLinear", "Cast"}


def float8_consumers(model):
    """Operators other than DequantizeLinear or Cast that read a float8 initializer directly."""
    names = {i.name for i in model.graph.initializer
             if onnx.TensorProto.DataType.Name(i.data_type) in FLOAT8_TYPES}
    return sorted({n.op_type for n in model.graph.node if n.op_type not in DEQUANT_OPS and names & set(n.input)})


def onnx_rows(path):
    path = Path(path)
    src = f"initializers and graph of {path.name}"
    model = onnx.load(str(path), load_external_data=False)
    counts = onnx_node_counts(path)
    rows = [_stored("operators", f"operator {op}", n, src) for op, n in sorted(counts.items())]
    rows.append(_stored("operators", "operators in the file", sum(counts.values()), src))
    for dtype, entry in sorted(onnx_tensor_bytes(path).items(), key=lambda kv: -kv[1]["bytes"]):
        rows.append(_stored("dtype", f"initializers stored as {dtype}", f"{entry['tensors']} tensors, {entry['bytes']} bytes", src))
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    rows.append(_stored("dtype", "opset", opset, src))
    direct = float8_consumers(model)
    if any(onnx.TensorProto.DataType.Name(i.data_type) in FLOAT8_TYPES for i in model.graph.initializer):
        rows.append(_stored("operators", "operators that read a float8 initializer directly",
                            ", ".join(direct) if direct else "none", src))
    return rows
