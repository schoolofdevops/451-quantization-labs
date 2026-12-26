"""Predict weight storage from a parameter count, then compare with the file on disk."""

import math
from pathlib import Path

import onnx

MODELS = Path(".cache/models/classifier/onnx")
BITS = {"model.onnx": 32, "model_int8.onnx": 8}

for name, bits in BITS.items():
    model = onnx.load(str(MODELS / name))
    parameters = sum(math.prod(tensor.dims) for tensor in model.graph.initializer)
    predicted = parameters * bits // 8
    on_disk = (MODELS / name).stat().st_size
    print(f"{name:<16} parameters {parameters}  predicted {predicted}  on disk {on_disk}  gap {on_disk - predicted}")
