"""Load a compressed-tensors checkpoint on the CPU, run one forward pass, and write what happened as a `ckpt-trace/1` file.

Usage (in the llm-compressor environment):  .cache/llmc-0.16.0/.venv/bin/python m12/widen.py <checkpoint folder> <out.json>

`qk audit <checkpoint folder> --device cpu --run --module m12` starts this script for you; you do not edit it.
It records the dtype of every parameter and buffer and their total bytes right after the load and again after one forward
pass of a fixed 5-token prompt, the operators the PyTorch profiler counted during a second pass, and the top-1 token.
"""

import collections
import json
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
torch.mps.is_available = lambda: False             # the lab runs on the CPU on every machine
torch.accelerator.is_available = lambda: False

PROMPT = "The capital of France is"
NAME = lambda dtype: str(dtype).replace("torch.", "")


def snapshot(model):
    dtypes, total = collections.Counter(), 0
    for _, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        dtypes[NAME(tensor.dtype)] += 1
        total += tensor.numel() * tensor.element_size()
    layer = dict(model.named_modules())["model.layers.0.mlp.down_proj"]
    return {"dtypes": dict(dtypes), "bytes": total,
            "down_proj0": {n: NAME(p.dtype) for n, p in layer.named_parameters()}}


def main(folder, out):
    from importlib.metadata import version
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM, AutoTokenizer
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(folder)
    ids = tokenizer(PROMPT, return_tensors="pt")
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16)
    after_load = snapshot(model)
    with torch.no_grad():
        logits = model(**ids).logits
        after_forward = snapshot(model)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            model(**ids)
    operators = {e.key: int(e.count) for e in prof.key_averages()}
    trace = {"schema": "ckpt-trace/1", "checkpoint": Path(folder).name, "prompt_tokens": int(ids["input_ids"].shape[1]),
             "top1": tokenizer.decode(int(logits[0, -1].argmax())), "wall_s": round(time.time() - started, 1),
             "versions": {"torch": torch.__version__, "compressed_tensors": version("compressed-tensors"),
                          "transformers": version("transformers")},
             "after_load": after_load, "after_forward": after_forward, "operators": operators}
    Path(out).write_text(json.dumps(trace, indent=1) + "\n")
    print(f"widen: {trace['checkpoint']}  {after_load['bytes']} bytes after load, {after_forward['bytes']} after one forward pass")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: widen.py <checkpoint folder> <out.json>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])
