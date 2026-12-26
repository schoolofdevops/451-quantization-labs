"""The manifest names everything a measurement depends on: model, data, runtime, device, protocol."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from quantkit.arms import ready_info
from quantkit.measure.gguf_info import read_gguf, total_elements
from quantkit.measure.llama import llama_version
from quantkit.pins import KitError, load_pins

SEED = 451
LOAD_MODES = ("none", "mmap")


def _cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.machine() or "unknown"


def _ram_bytes():
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_manifest(labs_root, *, module, model_key, data_key, runtime, parameters=None, test_split=None,
                   test_count=None, provider=None, device_id=None, device_class="cpu", threads=1, batch=1,
                   warmup=20, repetitions=200, calibration_split=None, calibration_count=None,
                   calibration_selection=None, sequence_lengths=None, tuning_split=None,
                   tuning_count=None, tuning_selection=None, context=None, temperature=None, max_tokens=None,
                   load_mode=None, from_gguf=None):
    """A field that does not apply is null: `parameters` when no whole model is run, `test` without a test split."""
    if (test_split is None) != (test_count is None):
        raise KitError("give both the test split and its count, or neither")
    given = [calibration_split, calibration_count, calibration_selection]
    if any(v is not None for v in given) and any(v is None for v in given):
        raise KitError("give the calibration split, count and selection together, or none of them")
    if calibration_selection not in (None, "balanced", "narrow", "random"):
        raise KitError(f"calibration selection must be balanced, narrow or random, got '{calibration_selection}'")
    given = [tuning_split, tuning_count, tuning_selection]
    if any(v is not None for v in given) and any(v is None for v in given):
        raise KitError("give the tuning split, count and selection together, or none of them")
    if tuning_selection not in (None, "balanced", "narrow", "random"):
        raise KitError(f"tuning selection must be balanced, narrow or random, got '{tuning_selection}'")
    if sequence_lengths is not None and (not sequence_lengths or any(n < 1 for n in sequence_lengths)):
        raise KitError("sequence lengths must be whole numbers of tokens, one or more")
    wanted = [context, temperature, max_tokens, load_mode, from_gguf]
    if runtime != "llama.cpp" and any(v is not None for v in wanted):
        raise KitError("--context, --temperature, --max-tokens, --load-mode and --from-gguf describe a llama.cpp "
                       "run: use --runtime llama.cpp")
    if load_mode not in (None, *LOAD_MODES):
        raise KitError(f"load mode must be none or mmap, got '{load_mode}'")
    llama = decoding = None
    if runtime == "llama.cpp":
        llama = llama_version()
        template_sha = None
        if from_gguf is not None:
            info = read_gguf(from_gguf)
            parameters = total_elements(info["tensors"])
            template_sha = info["chat_template_sha256"]
        decoding = {"temperature": 0.0 if temperature is None else float(temperature), "seed": SEED,
                    "top_k": None, "top_p": None, "max_tokens": 96 if max_tokens is None else max_tokens,
                    "context": 2048 if context is None else context,
                    "load_mode": "none" if load_mode is None else load_mode,
                    "chat_template": "from-gguf", "chat_template_sha256": template_sha}
    pins = load_pins(labs_root)
    if model_key not in pins["models"]:
        known = ", ".join(sorted(pins["models"])) or "none"
        raise KitError(f"model '{model_key}' is not in pins.json (known: {known})")
    model = pins["models"][model_key]
    calibration = None if calibration_split is None else {
        "split": calibration_split, "count": calibration_count, "selection": calibration_selection}
    tuning = None if tuning_split is None else {
        "split": tuning_split, "count": tuning_count, "selection": tuning_selection}
    dataset = pins.get("datasets", {}).get(data_key, {})
    if runtime == "torchao":
        found = ready_info(labs_root)
        versions = found["versions"]
        runtime_block = {"name": "torchao", "version": versions["torchao"], "provider": found.get("engine"),
                         "packages": {k: v for k, v in versions.items() if k != "torchao"}}
    elif llama:
        runtime_block = {"name": runtime, "version": llama["version"], "provider": provider, "build": llama["build"],
                         "packages": None}
    else:
        runtime_block = {"name": runtime, "version": _version(runtime), "provider": provider, "packages": None}
    return {
        "schema": "manifest/1",
        "module": module,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {"key": model_key, "repo": model["repo"], "revision": model["revision"],
                  "parameters": parameters},
        "data": {"key": data_key, "revision": dataset.get("revision"), "calibration": calibration, "tuning": tuning,
                 "test": None if test_split is None else {"split": test_split, "count": test_count}},
        "runtime": runtime_block,
        "device": {"id": device_id or platform.node() or "unnamed", "class": device_class, "cpu": _cpu_name(),
                   "arch": platform.machine() or "unknown",
                   "cores": os.cpu_count() or 1, "ram_bytes": _ram_bytes(), "accelerator": None,
                   "os": f"{platform.system()} {platform.release()}"},
        "protocol": {"threads": threads, "batch": batch, "sequence_lengths": None if sequence_lengths is None else list(sequence_lengths), "warmup": warmup,
                     "repetitions": repetitions, "seed": SEED},
        "decoding": decoding,
    }


def manifest_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(work, manifest):
    """Write work/manifest.json and a byte-identical copy as work/manifests/<sha256>.json; returns the sha256."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    digest = hashlib.sha256(data).hexdigest()
    (work / "manifest.json").write_bytes(data)
    (work / "manifests").mkdir(exist_ok=True)
    (work / "manifests" / f"{digest}.json").write_bytes(data)
    return digest


def history_problems(work):
    """One line for each copy in work/manifests/ whose sha256 is not its file name."""
    folder = Path(work) / "manifests"
    found = sorted(folder.glob("*.json")) if folder.is_dir() else []
    return [f"manifests/{p.name}: not a kit copy (its sha256 is {manifest_sha256(p)[:12]}, not {p.stem[:12]})"
            for p in found if manifest_sha256(p) != p.stem]


def load_history(work):
    """{sha256: manifest} for every kit copy in work/manifests/ (a copy whose sha256 differs from its name is ignored)."""
    folder = Path(work) / "manifests"
    found = sorted(folder.glob("*.json")) if folder.is_dir() else []
    return {p.stem: json.loads(p.read_text()) for p in found if manifest_sha256(p) == p.stem}
