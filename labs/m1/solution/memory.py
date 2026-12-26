"""A first attempt at measuring memory: both models in one process."""

import resource
from pathlib import Path

import onnxruntime as ort

MODELS = Path(".cache/models/classifier/onnx")

for name in ["model.onnx", "model_int8.onnx"]:
    session = ort.InferenceSession(str(MODELS / name), providers=["CPUExecutionProvider"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"{name:<16} peak so far {peak}")
    del session
