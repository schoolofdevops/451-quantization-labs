"""Run the sentiment classifier on five sentences at one precision."""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODELS = Path(".cache/models/classifier")
FILES = {"fp32": "onnx/model.onnx", "int8": "onnx/model_int8.onnx"}
precision = sys.argv[1] if len(sys.argv) > 1 else "fp32"

tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json")).compile()
session = ort.InferenceSession(str(MODELS / FILES[precision]), providers=["CPUExecutionProvider"])

print(f"precision: {precision}")
for sentence in Path("m1/starter/sentences.txt").read_text().splitlines():
    ids = np.array([list(tokenizer.encode(sentence).ids)], dtype=np.int64)
    logits = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
    positive = float(np.exp(logits[1]) / np.exp(logits).sum())
    label = "POSITIVE" if positive > 0.5 else "NEGATIVE"
    print(f"{label:<8} {positive:.4f}  {sentence}")
