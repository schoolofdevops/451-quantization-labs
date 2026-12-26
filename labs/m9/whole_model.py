"""GPTQ (or round to nearest, or AWQ) on every linear layer of the whole model, on the CPU, with llm-compressor.

Usage (from the labs folder, with the llm-compressor environment's Python):
  .cache/llmc-0.16.0/.venv/bin/python -I m9/whole_model.py --method gptq --samples 32 --out m9/work/gptq-inv32

Quantizes the 168 linear layers of the pinned checkpoint to 4 bits (symmetric, group size 128) and keeps lm_head. The
calibration text is the course's invoice set (seed 9001, with the answer, at most 256 tokens). float32, seed 451, no
shuffling. llm-compressor picks an Apple GPU by itself on a Mac; by default (`--device cpu`) two lines hide every
accelerator so each machine runs on the CPU. Writes the compressed checkpoint to --out. Exit codes: 0 done, 2 could not do it.

Two options for the GPU capture (planning/modules/m9/GPU-CAPTURE.md); the defaults keep the command above unchanged:
  --device cpu|cuda     `cuda` hides nothing, refuses to run without CUDA and prints PEAK_GPU_BYTES after the run
  --calib invoice|wiki  `wiki` calibrates on 200-word chunks of .cache/text/wiki.train.raw (seed 9002) instead
"""

import argparse
import importlib.util
import json
import random
import shutil
import sys
import time
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
WIKI_TEXT = LABS / ".cache" / "text" / "wiki.train.raw"


class SetupError(Exception):
    """Something this run needs is missing (exit code 2)."""


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="whole_model.py")
    parser.add_argument("--method", choices=["rtn", "gptq", "awq"], required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--calib", choices=["invoice", "wiki"], default="invoice")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def select_device(torch, device):
    """cpu: hide every accelerator. cuda: hide nothing, and refuse when CUDA is not there."""
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SetupError("--device cuda needs CUDA and torch.cuda.is_available() is false")
        return
    torch.mps.is_available = lambda: False                 # hide the Apple GPU: llm-compressor would pick it
    torch.accelerator.is_available = lambda: False         # hide any other accelerator


def calibration_texts(calibration, calib, samples, wiki_text=WIKI_TEXT):
    if calib == "wiki":
        if not Path(wiki_text).is_file():
            raise SetupError("the WikiText-2 train text is missing; run "
                             "`uv run python shared/data/get_wikitext.py wiki.train.raw` from the labs folder")
        return calibration.wiki_set(Path(wiki_text).read_text(), samples, calibration.SEEDS["wiki"])
    return calibration.invoice_set(samples, calibration.SEEDS["invoice"], with_answer=True)


def recipe_record(args):
    """What recipe.json holds. With the default options it is the record the lab has always written."""
    record = {"method": args.method, "samples": args.samples, "max_length": args.max_length, "seed": 451,
              "dtype": "float32", "device": args.device, "group_size": 128}
    if args.calib != "invoice":
        record["calib"] = args.calib
    return record


def peak_gpu_line(torch, device):
    return f"PEAK_GPU_BYTES {torch.cuda.max_memory_allocated()}" if device == "cuda" else None


def main(argv):
    args = parse_args(argv)

    import numpy as np
    import torch
    try:
        select_device(torch, args.device)
    except SetupError as e:
        print(f"whole_model: {e}", file=sys.stderr)
        return 2
    random.seed(451)
    np.random.seed(451)
    torch.manual_seed(451)
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from llmcompressor.utils import load_context
    from llmcompressor.utils.dev import get_main_device
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = importlib.util.spec_from_file_location("calibration", LABS / "shared" / "data" / "calibration.py")
    calibration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calibration)
    checkpoint = LABS / ".cache" / "models" / "qwen2.5-0.5b-instruct"
    if not (checkpoint / "model.safetensors").is_file():
        print("whole_model: the checkpoint is missing; run bash m9/setup.sh first", file=sys.stderr)
        return 2
    print("MAIN_DEVICE", get_main_device(), "threads", torch.get_num_threads())
    try:
        texts = calibration_texts(calibration, args.calib, args.samples)
    except SetupError as e:
        print(f"whole_model: {e}", file=sys.stderr)
        return 2
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    data = Dataset.from_dict({"text": texts}).map(
        lambda row: tokenizer(row["text"], padding=False, max_length=args.max_length, truncation=True,
                              add_special_tokens=False), remove_columns=["text"])
    with load_context():
        model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
    ignore = ["lm_head"]
    plain = QuantizationModifier(ignore=ignore, config_groups={"group_0": QuantizationScheme(
        targets=["Linear"], weights=QuantizationArgs(num_bits=4, type="int", symmetric=True, strategy="group",
                                                     group_size=128, observer="memoryless_minmax"))})
    recipe = {"rtn": plain,
              "gptq": GPTQModifier(scheme="W4A16", targets="Linear", ignore=ignore),
              "awq": [AWQModifier(duo_scaling="both"),
                      QuantizationModifier(scheme="W4A16", targets="Linear", ignore=ignore)]}[args.method]
    started = time.time()
    oneshot(model=model, dataset=data, recipe=recipe, max_seq_length=args.max_length,
            num_calibration_samples=args.samples, shuffle_calibration_samples=False,
            pipeline="independent" if args.method == "rtn" else "sequential")
    seconds = time.time() - started
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out, save_compressed=True)
    tokenizer.save_pretrained(out)
    (out / "recipe.json").write_text(json.dumps(recipe_record(args), indent=2))
    print(f"QUANT method={args.method} samples={args.samples} seconds={seconds:.0f} out={out}")
    peak = peak_gpu_line(torch, args.device)
    if peak:
        print(peak)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
