"""Build the FP8_DYNAMIC checkpoint of the course model with llm-compressor (module 12).

Usage (run by m12/setup.sh in the llm-compressor environment):
    .cache/llmc-0.16.0/.venv/bin/python shared/models/build_fp8_dynamic.py <checkpoint folder> <out folder> [--expect-sha256 HEX]

Quantizes every Linear layer except lm_head to float8 E4M3 with one scale per output channel and dynamic per-token
activation scales (the FP8_DYNAMIC scheme). No calibration data is used: the scheme needs none. The result is saved in the
compressed-tensors format together with the tokenizer.
Prints the load, quantize and save times and the sha256 of the safetensors file. When <out folder> already holds a
model.safetensors with the expected sha256, nothing is built.
Exit codes: 0 done, 2 could not do it.
"""

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv):
    parser = argparse.ArgumentParser(prog="build_fp8_dynamic.py", add_help=True)
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--expect-sha256", default=None)
    if len(argv) < 2:
        print("usage: build_fp8_dynamic.py <checkpoint folder> <out folder> [--expect-sha256 HEX]", file=sys.stderr)
        return 2
    args = parser.parse_args(argv)
    out = Path(args.out)
    model_file = out / "model.safetensors"
    if args.expect_sha256 and model_file.is_file():
        digest = sha256_of(model_file)
        if digest == args.expect_sha256:
            print(f"{out.name}  {model_file.stat().st_size} bytes  sha256 {digest[:12]}  (already in place)")
            return 0
    source = Path(args.checkpoint)
    if not source.is_dir():
        print(f"build_fp8_dynamic: checkpoint folder not found: {source}", file=sys.stderr)
        return 2

    import torch
    torch.mps.is_available = lambda: False            # the build runs on the CPU on every machine
    torch.accelerator.is_available = lambda: False
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.utils import load_context
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    with load_context():
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(source)
    t1 = time.time()
    oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]))
    t2 = time.time()
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out, save_compressed=True)
    tokenizer.save_pretrained(out)
    t3 = time.time()
    digest = sha256_of(model_file)
    print(f"{out.name}  {model_file.stat().st_size} bytes  sha256 {digest[:12]}  "
          f"(load {t1 - t0:.1f} s, quantize {t2 - t1:.1f} s, save {t3 - t2:.1f} s)")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
