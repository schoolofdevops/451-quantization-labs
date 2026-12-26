"""Time batch 1 on the float file and on a converted file inside the torch environment. Called by `qk arms speed`.

Loads `float/model.pt` and `qat-seed<N>/model.pt` from a width folder, rebuilds the converted model from the recipe copy
in the run folder (`deploy_config`), runs it with warm-up, times each call, and prints the five most expensive operators of
the converted model. The last line is `RESULT <json>` for the kit. A run whose `run.json` says `prepared` is refused.
Exit codes: 0 done, 2 could not do it.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import logging
import warnings

sys.dont_write_bytecode = True                    # importing the recipe must not leave a __pycache__ in a run folder
logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile
from torchao.quantization import quantize_

import torch_common as common


def time_calls(model, x, warmup, repetitions):
    """Milliseconds per call for `repetitions` calls after `warmup` calls, as one dict of statistics."""
    samples = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        for _ in range(repetitions):
            started = time.perf_counter()
            model(x)
            samples.append((time.perf_counter() - started) * 1000)
    ordered = sorted(samples)
    return {"n": len(samples), "median": statistics.median(samples), "p95": ordered[int(0.95 * (len(ordered) - 1))],
            "min": ordered[0], "max": ordered[-1], "stdev": statistics.stdev(samples), "mean": statistics.mean(samples)}


def _silence_stderr():
    """The profiler writes progress lines to the C-level stderr; send them away for the call."""
    import os
    saved = os.dup(2)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    return saved


def _restore_stderr(saved):
    import os
    os.dup2(saved, 2)
    os.close(saved)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=200)
    args = parser.parse_args(argv)
    folder = Path(args.runs)
    converted = folder / f"qat-seed{args.seed}"
    run = json.loads((converted / "run.json").read_text())
    if run["state"] != "converted":
        print(f"{converted.name} is {run['state']}: a fake-quantized model is not a deployable artifact")
        return 2
    try:
        torch.set_num_threads(args.threads)
        recipe = common.load_recipe(converted / "recipe.py")
        test, _ = common.test_images()
        x = test[:1]
        floating = common.build_cnn()
        floating.load_state_dict(torch.load(folder / "float" / "model.pt"))
        floating.eval()
        quantized = common.build_cnn()
        quantize_(quantized, recipe.deploy_config(run["bits"]), filter_fn=lambda m, name: isinstance(m, nn.Linear))
        quantized.load_state_dict(torch.load(converted / "model.pt"), assign=True)
        quantized.eval()
        weight = quantized[7].weight
        print(f"converted layer 7 weight: {type(weight).__name__}")
        stats_float = time_calls(floating, x, args.warmup, args.repetitions)
        stats_quant = time_calls(quantized, x, args.warmup, args.repetitions)
        with torch.no_grad():
            same = bool((common.predict(quantized, test).astype("int64") ==
                         __import__("numpy").load(converted / "pred.npy").astype("int64")).all())
            features = quantized[:7](x)
        if not same:
            raise RuntimeError("the reloaded converted model does not give the predictions saved by the run")
        print("reloaded converted model gives the saved predictions: yes")
        silence = _silence_stderr()
        try:
            with profile(activities=[ProfilerActivity.CPU]) as profiled:
                with torch.no_grad():
                    quantized[7:](features)
        finally:
            _restore_stderr(silence)
        top = [e.key for e in sorted(profiled.key_averages(), key=lambda e: -e.self_cpu_time_total)[:5]]
    except Exception as e:
        print(f"timing failed: {type(e).__name__}: {e}")
        return 2
    print(f"batch 1, {args.threads} thread(s), {args.warmup} warm-up calls, {args.repetitions} timed calls each")
    print(f"float32      median {stats_float['median']:.3f} ms")
    print(f"converted    median {stats_quant['median']:.3f} ms")
    print("five most expensive operators of the two linear layers of the converted model:")
    for name in top:
        print(f"  {name}")
    print("RESULT " + json.dumps({"float": stats_float, "converted": stats_quant, "operators": top}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
