"""Compare an INT8 QDQ file with its float source, tensor by tensor (the engine of `qk diff-layers`).

The helpers come from onnxruntime.quantization.qdq_loss_debug. Only the float-against-INT8 error
(`xmodel_err`) is used: the helper's other number (`qdq_err`, a tensor before and after its own
QuantizeLinear) counts a folded Relu as error and cannot be compared across files.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationDataReader
from onnxruntime.quantization import qdq_loss_debug as debug

from quantkit.pins import KitError

COMPUTE = ("Conv", "Gemm", "MatMul")
MODEL_OUTPUT = "(model output)"
NO_PAIRS = "no QuantizeLinear/DequantizeLinear pairs found: qk diff-layers compares a QDQ file with its float source"
CAP_DB = 200.0                     # an exact match has no finite SQNR; records keep a number


def has_quantize_pairs(model):
    ops = {n.op_type for n in model.graph.node}
    return "QuantizeLinear" in ops and "DequantizeLinear" in ops


def graph_order(float_model):
    """(tensor names in graph order, {tensor: the first Conv, Gemm or MatMul that reads it}).

    The model input comes first, then the outputs of the nodes in the order the file lists them. The reader is
    found by walking forward through the nodes in between (Relu, MaxPool, Flatten); the last tensor has none.
    """
    consumers = {}
    for node in float_model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def reader(tensor):
        for node in consumers.get(tensor, []):
            if node.op_type in COMPUTE:
                return node.name
            found = reader(node.output[0]) if node.output else None
            if found:
                return found
        return None

    stored = {t.name for t in float_model.graph.initializer}
    inputs = [i.name for i in float_model.graph.input if i.name not in stored]
    order = inputs + [out for node in float_model.graph.node for out in node.output]
    return order, {t: reader(t) or MODEL_OUTPUT for t in order}


def float_layers(model):
    """Names of the Conv, Gemm and MatMul nodes whose weight is not produced by a DequantizeLinear.

    None for a file with no QuantizeLinear/DequantizeLinear pairs (a float file or a dynamic one).
    """
    if not has_quantize_pairs(model):
        return None
    made_by = {out: node for node in model.graph.node for out in node.output}
    stored = {t.name for t in model.graph.initializer}
    left = []
    for node in model.graph.node:
        if node.op_type in COMPUTE and len(node.input) > 1:
            weight = node.input[1]
            if weight in stored or (weight in made_by and made_by[weight].op_type != "DequantizeLinear"):
                left.append(node.name)
    return left


def activation_ranges(model):
    """{tensor: the largest value its QuantizeLinear can store} for tensors with one scale and one zero point."""
    stored = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    top = {}
    for node in model.graph.node:
        if node.op_type != "QuantizeLinear" or len(node.input) < 3:
            continue
        scale, zero = stored.get(node.input[1]), stored.get(node.input[2])
        if scale is None or zero is None or scale.size != 1:
            continue
        highest = 127 if zero.dtype == np.int8 else 255
        top[node.input[0]] = float(scale.reshape(-1)[0]) * (highest - int(zero.reshape(-1)[0]))
    return top


class _OneAtATime(CalibrationDataReader):
    def __init__(self, name, images):
        self.name, self.images, self.position = name, images, 0

    def get_next(self):
        if self.position == len(self.images):
            return None
        self.position += 1
        return {self.name: self.images[self.position - 1:self.position]}


def _db(value):
    return float(min(value, CAP_DB)) if np.isfinite(value) else CAP_DB


def _logits(path, name, images):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return session.run(None, {name: images})[0]


def compare_files(float_path, quantized_path, images, labels, classes, threshold=20.0, by_class=False):
    """Run both files on `images` (float32, 0 to 1) and return the comparison as a dict.

    rows: one per tensor in graph order with sqnr, float_max, range_max and clipped (share of the INT8 file's own
    values above its range, or None). weights: {name: dB}. classes: {class name: dB} of the output, with by_class.
    """
    float_model, quantized = onnx.load(str(float_path)), onnx.load(str(quantized_path))
    if not has_quantize_pairs(quantized):
        raise KitError(NO_PAIRS)
    order, read_by = graph_order(float_model)
    name = order[0]
    with tempfile.TemporaryDirectory() as folder:
        # the helpers write a file beside each model they are given, so they get private copies
        float_copy, quantized_copy = f"{folder}/float-copy.onnx", f"{folder}/quantized-copy.onnx"
        shutil.copy(float_path, float_copy)
        shutil.copy(quantized_path, quantized_copy)
        debug.modify_model_output_intermediate_tensors(float_copy, f"{folder}/float.onnx")
        debug.modify_model_output_intermediate_tensors(quantized_copy, f"{folder}/quantized.onnx")
        from_float = debug.collect_activations(f"{folder}/float.onnx", _OneAtATime(name, images))
        from_quantized = debug.collect_activations(f"{folder}/quantized.onnx", _OneAtATime(name, images))
        weights = debug.compute_weight_error(debug.create_weight_matching(float_copy, quantized_copy))
    matching = debug.create_activation_matching(from_quantized, from_float)
    error = debug.compute_activation_error(matching)
    top = activation_ranges(quantized)
    rows = []
    for tensor in order:
        if tensor not in error:
            continue
        values = np.concatenate([v.ravel() for v in from_float[tensor]])
        limit = top.get(tensor)
        clipped = None
        if limit is not None and "pre_qdq" in matching.get(tensor, {}):
            before = np.concatenate([v.ravel() for v in matching[tensor]["pre_qdq"]])
            clipped = float((before > limit).mean())
        rows.append({"tensor": tensor, "read_by": read_by[tensor], "sqnr": _db(error[tensor]["xmodel_err"]),
                     "float_max": float(values.max()), "range_max": limit, "clipped": clipped})
    first = next((r["tensor"] for r in rows if r["sqnr"] < threshold), None)
    result = {"rows": rows, "first_below": first, "threshold": threshold,
              "read_by": None if first is None else read_by[first],
              "float_layers": float_layers(quantized),
              "weights": {k: _db(v) for k, v in weights.items() if k.endswith("weight")}, "classes": {}}
    if by_class:
        a, b = _logits(float_path, name, images), _logits(quantized_path, name, images)
        for c in sorted(set(int(v) for v in labels)):
            p, q = a[labels == c].astype(np.float64), b[labels == c].astype(np.float64)
            noise = ((p - q) ** 2).mean()
            result["classes"][classes[c]] = CAP_DB if noise == 0 else _db(10 * np.log10((p ** 2).mean() / noise))
    return result


def format_comparison(result, float_name, quantized_name, count, per_class):
    """The printed table, as text lines."""
    lines = [f"{quantized_name} against {float_name}: {count} tuning images ({per_class} per class), "
             "SQNR in dB, higher is better", ""]
    width = max([22] + [len(r["tensor"]) + 2 for r in result["rows"]])
    reader_width = max([15] + [len(r["read_by"]) + 2 for r in result["rows"]])
    lines[1] = f"  {'tensor':<{width}}{'read by':<{reader_width}}{'SQNR':>7}{'float max':>10}{'range max':>10}{'clipped':>9}"
    for r in result["rows"]:
        top = f"{r['range_max']:10.3f}" if r["range_max"] is not None else f"{'-':>10}"
        clip = f"{100 * r['clipped']:8.1f}%" if r["clipped"] is not None else f"{'-':>9}"
        mark = "  <- first below threshold" if r["tensor"] == result["first_below"] else ""
        lines.append(f"  {r['tensor']:<{width}}{r['read_by']:<{reader_width}}{r['sqnr']:7.2f}"
                     f"{r['float_max']:10.3f}{top}{clip}{mark}")
    left = result["float_layers"]
    lines.append(f"  layers left in float: {', '.join(left) if left else 'none'}")
    lines.append("  weights: " + ", ".join(f"{k} {v:.2f}" for k, v in result["weights"].items()))
    if result["classes"]:
        lines.append("  output SQNR by class: " + ", ".join(f"{k} {v:.1f}" for k, v in result["classes"].items()))
        lines.append(f"  lowest: {min(result['classes'], key=result['classes'].get)}")
    limit = f"{result['threshold']:g}"
    if result["first_below"]:
        lines.append(f"FAIL  first tensor below {limit} dB: {result['first_below']} (read by {result['read_by']})")
    else:
        lines.append(f"PASS  every tensor at or above {limit} dB")
    return lines


def float_layers_of(path):
    """float_layers for a file on disk; None when it is not there or is not a QDQ file."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return float_layers(onnx.load(str(path)))
    except Exception:
        return None
