"""Matched arms as data: read the run folders a torch environment wrote, check that the arms are comparable, score them.

A run folder holds `run.json` (schema run/1) and `pred.npy`, one predicted class per test image. This module never
imports torch. Only `qk measure quality --runs` reads the test labels.
"""

import json
import re
from pathlib import Path

import numpy as np

from quantkit.pins import KitError
from quantkit.schemas import validate

QUANTIZED = ("ptq", "ftptq", "qat")
TRAINED = ("float-ft", "ftptq", "qat")
TEST_COUNT = 10000
NOTE = "torchao convert, int8 container, float matmul"
PER_SEED = ("updates", "examples", "batch", "lr", "optimizer")
NOUN = {"updates": "updates", "examples": "examples", "batch": "batch size", "lr": "learning rate",
        "optimizer": "optimizer"}
ARM_NAMES = {"ptq": "A", "ftptq": "B", "qat": "C", "float": "float", "float-ft": "float-ft"}


class Mismatch(Exception):
    """The runs are not comparable (exit code 1)."""


def precision(run):
    """The precision label of a run: fp32, fp32-ft, or w<bits>a<act bits>-<arm>."""
    if run["arm"] == "float":
        return "fp32"
    if run["arm"] == "float-ft":
        return "fp32-ft"
    return f"w{run['bits']}a{run['act_bits']}-{run['arm']}"


def width_of(folder):
    """The weight width a runs folder is for: `w2` means 2."""
    m = re.fullmatch(r"w(\d+)", Path(folder).name)
    return int(m.group(1)) if m else None


def slice_of(run, width):
    parts = []
    if width is not None:
        parts.append(f"width:{width}")
    if run["seed"] is not None:
        parts.append(f"seed:{run['seed']}")
    return "/".join(parts) or None


def artifact_name(folder, run_folder):
    width = width_of(folder)
    return f"w{width}/{run_folder.name}" if width is not None else run_folder.name


def load_runs(folder):
    """[(folder, run dict)] for every run folder directly under `folder`, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise KitError(f"folder not found: {folder}")
    runs = []
    for run_json in sorted(folder.glob("*/run.json")):
        run = json.loads(run_json.read_text())
        problems = validate("run", run)
        if problems:
            raise KitError(f"{run_json.parent.name}/run.json is not a valid run record: {problems[0]}")
        runs.append((run_json.parent, run))
    if not runs:
        raise KitError(f"no run folders (with a run.json) in {folder}: run `qk arms run` first")
    return runs


def check_matched(runs):
    """Raise Mismatch naming the first difference, or return."""
    runs = [run for _, run in runs]
    first = runs[0]
    for run in runs[1:]:
        if run["start_weights_sha256"] != first["start_weights_sha256"]:
            raise Mismatch(f"arms are not matched: {_label(run)} and {_label(first)} do not start from the same "
                           "start weights")
    quantized = [run for run in runs if run["arm"] in QUANTIZED]
    for key, noun in (("bits", "weight bits"), ("granularity", "granularity"), ("act_bits", "activation bits")):
        for run in quantized[1:]:
            if run[key] != quantized[0][key]:
                raise Mismatch(f"arms are not matched: {_label(quantized[0])} has {quantized[0][key]} {noun}, "
                               f"{_label(run)} has {run[key]}")
    seeds = sorted({run["seed"] for run in runs if run["seed"] is not None})
    for seed in seeds:
        by_arm = {run["arm"]: run for run in runs if run["seed"] == seed}
        b, c = by_arm.get("ftptq"), by_arm.get("qat")
        others = [r for r in (by_arm.get("float-ft"),) if r]
        if b and c:
            for key in PER_SEED:
                if b[key] != c[key]:
                    raise Mismatch(f"arms are not matched: ftptq seed {seed} has {b[key]} {NOUN[key]}, "
                                   f"qat seed {seed} has {c[key]}")
            if b["data_order_sha256"] != c["data_order_sha256"]:
                raise Mismatch(f"arms are not matched: ftptq seed {seed} and qat seed {seed} do not see the same "
                               "batches in the same order")
            for other in others:
                if other["data_order_sha256"] != b["data_order_sha256"]:
                    raise Mismatch(f"arms are not matched: float-ft seed {seed} and ftptq seed {seed} do not see "
                                   "the same batches in the same order")
    for run in quantized:
        if run["state"] != "converted":
            raise Mismatch(f"{_label(run)} is {run['state']}, not converted: a fake-quantized model is not a "
                           "deployable artifact; convert it, then score the converted model")


def _label(run):
    return run["arm"] + (f" seed {run['seed']}" if run["seed"] is not None else "")


def check_predictions(folder, run, pinned_sha):
    """The prediction array of one run, after the checks that say it is for these test images."""
    if run["test_images_sha256"] != pinned_sha:
        raise KitError(f"{folder.name}: the predictions are for other test images than the pinned test file")
    if run["prediction_count"] != TEST_COUNT:
        raise KitError(f"{folder.name}: {run['prediction_count']} predictions, the test split has {TEST_COUNT}")
    path = folder / "pred.npy"
    if not path.is_file():
        raise KitError(f"{folder.name}: pred.npy is missing")
    pred = np.load(path)
    if pred.shape != (TEST_COUNT,):
        raise KitError(f"{folder.name}: pred.npy holds {pred.size} predictions, the test split has {TEST_COUNT}")
    return pred


def summarize(values):
    values = [float(v) for v in values]
    mean = sum(values) / len(values)
    stdev = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": mean, "min": min(values), "max": max(values), "stdev": stdev}


TORCH_ENV = ".cache/torchao-0.18.0"
SCRUBBED = ("HOME", "PATH", "TERM", "LANG")


def torch_python(root):
    """The torch environment's Python, or a KitError that says how to build it."""
    env = Path(root) / TORCH_ENV
    python = env / ".venv" / "bin" / "python"
    if not (env / ".ready").is_file() or not python.exists():
        raise KitError("the torch environment is not built: run bash m10/setup.sh first")
    return python


def ready_info(root):
    """What `.ready` says about the torch environment: versions, engine, platform."""
    torch_python(root)
    return json.loads((Path(root) / TORCH_ENV / ".ready").read_text())


def scrubbed_env():
    import os
    return {k: os.environ[k] for k in SCRUBBED if k in os.environ}


def stream(command, cwd, hide="RESULT "):
    """Run a child with a scrubbed environment, print its output line by line, return (exit code, lines).

    A line that starts with `hide` is returned but not printed: it is for the kit, not for the reader."""
    import subprocess
    process = subprocess.Popen(command, cwd=cwd, env=scrubbed_env(), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        if not line.startswith(hide):
            print(line, end="", flush=True)
        lines.append(line.rstrip("\n"))
    return process.wait(), lines


def parse_seeds(text):
    try:
        seeds = [int(s) for s in text.split(",")]
    except ValueError:
        raise KitError(f"--seeds must be whole numbers separated by commas, got '{text}'")
    if not seeds or any(s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise KitError(f"--seeds must be distinct whole numbers, got '{text}'")
    return seeds
