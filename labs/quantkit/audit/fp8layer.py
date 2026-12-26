"""The one-layer FP8 ONNX file of the module 12 break: built from a small TOML spec, then audited like any ONNX file.

    weights = "m12/supplied/layer12.npz"   # an .npz file
    key     = "q_proj"                     # the array inside it, [outputs, inputs]
    store   = "float8e4m3fn"
    scale   = "per-tensor"
    layout  = "direct" or "qdq"
    opset   = 19

`direct`: MatMul reads the float8 weight and a float8 input, so the arithmetic would stay in 8 bits.
`qdq`:    a DequantizeLinear node widens the float8 weight to float32, then MatMul runs in float32.
"""

import tomllib
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from quantkit.pins import KitError

STORES = {"float8e4m3fn": (TensorProto.FLOAT8E4M3FN, ml_dtypes.float8_e4m3fn, 448.0),
          "float8e5m2": (TensorProto.FLOAT8E5M2, ml_dtypes.float8_e5m2, 57344.0)}
LAYOUTS = ("direct", "qdq")
BATCH = 4


def load_spec(path, root):
    path = Path(path)
    try:
        spec = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise KitError(f"{path.name} is not valid TOML: {e}")
    for key in ("weights", "key", "store", "scale", "layout", "opset"):
        if key not in spec:
            raise KitError(f"{path.name} needs a line `{key} = ...`")
    if spec["store"] not in STORES:
        raise KitError(f"{path.name}: store must be one of {', '.join(STORES)} (got '{spec['store']}')")
    if spec["scale"] != "per-tensor":
        raise KitError(f"{path.name}: scale must be \"per-tensor\" (got '{spec['scale']}')")
    if spec["layout"] not in LAYOUTS:
        raise KitError(f"{path.name}: layout must be \"direct\" or \"qdq\" (got '{spec['layout']}')")
    weights = Path(root) / spec["weights"]
    if not weights.is_file():
        raise KitError(f"{path.name}: weights file not found: {spec['weights']}")
    return spec, weights


def build(spec, weights_path, out_path):
    """Write the ONNX file; returns (the stored weight decoded back to float32 as [inputs, outputs], the fixed input)."""
    with np.load(weights_path) as found:
        if spec["key"] not in found.files:
            raise KitError(f"{Path(weights_path).name} has no array '{spec['key']}' (it has: {', '.join(sorted(found.files))})")
        w = np.asarray(found[spec["key"]], dtype=np.float32)
    elem, dtype, top = STORES[spec["store"]]
    scale = np.float32(np.abs(w).max() / top)
    wq = (w.T / scale).astype(dtype)                           # ONNX MatMul reads [inputs, outputs]
    n_in, n_out = wq.shape
    if spec["layout"] == "qdq":
        nodes = [helper.make_node("DequantizeLinear", ["Wq", "scale"], ["W"], name="dq_w"),
                 helper.make_node("MatMul", ["x", "W"], ["y"], name="mm")]
        inits = [numpy_helper.from_array(wq, "Wq"), numpy_helper.from_array(np.array(scale, np.float32), "scale")]
        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [BATCH, n_in])]
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [BATCH, n_out])]
    else:
        nodes = [helper.make_node("MatMul", ["a", "b"], ["y"], name="mm_fp8")]
        inits = [numpy_helper.from_array(wq, "b")]
        inputs = [helper.make_tensor_value_info("a", elem, [BATCH, n_in])]
        outputs = [helper.make_tensor_value_info("y", elem, [BATCH, n_out])]
    model = helper.make_model(helper.make_graph(nodes, "fp8_layer", inputs, outputs, initializer=inits),
                              opset_imports=[helper.make_opsetid("", int(spec["opset"]))])
    model.ir_version = 11
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return wq.astype(np.float32) * scale, np.random.default_rng(451).normal(0, 1, (BATCH, n_in)).astype(np.float32)
