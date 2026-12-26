"""Run an artifact on this machine, or read a supplied trace, and turn what is seen into audit rows."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

from quantkit.audit import row, sha256_file
from quantkit.audit import executed, sources, stored
from quantkit.measure.gguf_info import by_type, read_gguf
from quantkit.measure.llama import llama_version, require_program, scrubbed_env
from quantkit.measure.size import onnx_node_counts, safetensors_files
from quantkit.pins import KitError

PROMPT = "The capital of France is"
SENTENCE = "The quick brown fox jumps over the lazy dog."
LEVELS = {"none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
          "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}
ORDER = ("none", "basic", "all")
LLMC_PYTHON = ".cache/llmc-0.16.0/.venv/bin/python"


# ---- llama.cpp -------------------------------------------------------------------------------------------------------

def gguf_command(program, gguf, prompt_tokens):
    if prompt_tokens:
        prompt = " ".join([SENTENCE] * (prompt_tokens // 10))
        tail = ["-n", "1", "-c", "512"]
    else:
        prompt, tail = PROMPT, ["-n", "8"]
    return [program, "-m", str(gguf), "-p", prompt] + tail + ["-dev", "none", "-lm", "none", "-t", "4", "--temp", "0",
                                                              "-lv", "5", "-no-cnv"]


def run_llama(gguf, prompt_tokens=None):
    """(log text, version info). GGML_SCHED_DEBUG is set by name, only when the placement is asked for."""
    program = require_program("llama-completion")
    env = scrubbed_env()
    if prompt_tokens:
        env["GGML_SCHED_DEBUG"] = "2"
    version = llama_version()
    done = subprocess.run(gguf_command(program, gguf, prompt_tokens), capture_output=True, text=True, env=env,
                          timeout=900)
    if done.returncode != 0:
        last = next((l for l in reversed((done.stdout + done.stderr).splitlines()) if l.strip()), "no output")
        raise KitError(f"llama-completion failed with exit code {done.returncode}: {last.strip()}")
    return done.stdout + "\n" + done.stderr, version


def gguf_audit(path, log_text, version=None, prompt_tokens=None, from_trace=False):
    """(artifact, runtime, rows) for a GGUF file. `log_text` comes from a run or from a supplied trace."""
    path = Path(path)
    info = read_gguf(path)
    counts = {t: e["tensors"] for t, e in by_type(info["tensors"]).items()}
    rows = (stored.gguf_rows(path) + sources.gguf_rows(counts) + executed.llama_log_rows(log_text)
            + executed.sched_rows(log_text))
    if prompt_tokens:
        m = re.search(r"prompt eval time =.*?/\s+(\d+) tokens", log_text)
        if m:
            rows.append(row("execution", "prompt tokens evaluated", m.group(1), "log", "llama.cpp timing lines"))
    artifact = {"name": path.name, "kind": "gguf", "sha256": sha256_file(path),
                "tensor_table_sha256": stored.gguf_table_sha256(info)}
    runtime = {"name": "llama.cpp", "version": version["version"] if version else None,
               "build": version["build"] if version else None,
               "flags": [] if from_trace else ["-dev none", "-lm none", "-t 4", "--temp 0", "-lv 5"]}
    return artifact, runtime, rows


# ---- ONNX Runtime ----------------------------------------------------------------------------------------------------

def fixed_feeds(session):
    rng = np.random.default_rng(451)
    feeds = {}
    for i in session.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        feeds[i.name] = rng.normal(0, 1, shape).astype(np.float32) if "float" in i.type else np.ones(shape, dtype=np.int64)
    return feeds


def refusal(path, e):
    """The runtime's own first line, with the folder of the file taken out so the message reads the same everywhere."""
    first = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return KitError("onnxruntime refused: " + first.replace(str(Path(path).resolve().parent) + "/", ""))


def profile_once(path, level, directory):
    """(profile events, operator counts of the saved optimized graph or None, outputs). KitError if the runtime refuses."""
    plain = ort.SessionOptions()
    plain.log_severity_level = 4
    try:                                    # a refusal is found before profiling starts, so the runtime prints nothing else
        ort.InferenceSession(str(path), plain, providers=["CPUExecutionProvider"])
    except Exception as e:
        raise refusal(path, e)
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(Path(directory) / f"profile-{level}")
    options.graph_optimization_level = LEVELS[level]
    options.log_severity_level = 3
    optimized = Path(directory) / f"optimized-{level}.onnx"
    options.optimized_model_filepath = str(optimized)
    try:
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        outputs = session.run(None, fixed_feeds(session))
    except Exception as e:
        raise refusal(path, e)
    events = json.loads(Path(session.end_profiling()).read_text())
    return events, (onnx_node_counts(optimized) if optimized.is_file() else None), outputs


def onnx_audit(path, levels):
    path = Path(path)
    levels = sorted(set(levels), key=ORDER.index)
    rows = stored.onnx_rows(path)
    with tempfile.TemporaryDirectory() as scratch:
        for level in levels:
            events, optimized, _ = profile_once(path, level, scratch)
            rows += executed.ort_profile_rows(events, level, optimized, signal_level=(level == levels[-1]))
    artifact = {"name": path.name, "kind": "onnx", "sha256": sha256_file(path), "tensor_table_sha256": None}
    runtime = {"name": "onnxruntime", "version": ort.__version__, "build": None,
               "flags": ["CPUExecutionProvider"] + [f"optimization {l}" for l in levels]}
    return artifact, runtime, rows


def spec_audit(spec_path, root, work):
    from quantkit.audit import fp8layer
    spec, weights = fp8layer.load_spec(spec_path, root)
    onnx_path = Path(work) / "fp8-layer.onnx"
    decoded, x = fp8layer.build(spec, weights, onnx_path)
    with tempfile.TemporaryDirectory() as scratch:
        events, optimized, outputs = profile_once(onnx_path, "all", scratch)
    rows = stored.onnx_rows(onnx_path)
    rows.append(row("dtype", "file bytes", f"{onnx_path.stat().st_size} (float32 weights alone would be {decoded.size * 4})",
                    "stored", f"{onnx_path.name} built from {Path(spec_path).name}"))
    rows += executed.ort_profile_rows(events, "all", optimized, signal_level=True)
    difference = float(np.abs(outputs[0] - x @ decoded).max())
    rows.append(row("execution", "largest difference from numpy's float32 matmul of the decoded weight",
                    f"{difference:.1e}", "profiler", "the run's output against numpy"))
    artifact = {"name": Path(spec_path).name, "kind": "onnx-spec", "sha256": sha256_file(onnx_path),
                "tensor_table_sha256": None}
    runtime = {"name": "onnxruntime", "version": ort.__version__, "build": None,
               "flags": ["CPUExecutionProvider", "optimization all", f"layout {spec['layout']}"]}
    return artifact, runtime, rows


# ---- compressed-tensors checkpoint folder ----------------------------------------------------------------------------

def folder_artifact(folder):
    files = safetensors_files(Path(folder))
    return {"name": Path(folder).name, "kind": "safetensors-folder",
            "sha256": sha256_file(files[0]) if len(files) == 1 else None,
            "tensor_table_sha256": stored.safetensors_table_sha256(stored.folder_table(folder))}


def run_widen(root, folder):
    python = Path(root) / LLMC_PYTHON
    if not python.is_file() or not (Path(root) / ".cache" / "llmc-0.16.0" / ".ready").is_file():
        raise KitError("the llm-compressor environment is not built: run bash m12/setup.sh")
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "trace.json"
        done = subprocess.run([str(python), "-I", str(Path(root) / "m12" / "widen.py"), str(folder), str(out)],
                              capture_output=True, text=True, env=scrubbed_env(), cwd=str(root), timeout=1800)
        if done.returncode != 0 or not out.is_file():
            last = next((l for l in reversed((done.stdout + done.stderr).splitlines()) if l.strip()), "no output")
            raise KitError(f"m12/widen.py failed with exit code {done.returncode}: {last.strip()}")
        return executed.read_ckpt_trace(out)


def ckpt_audit(root, folder):
    trace = run_widen(root, folder)
    rows = stored.folder_rows(folder) + executed.ckpt_trace_rows(trace)
    runtime = {"name": "torch", "version": trace["versions"].get("torch"), "build": None,
               "flags": ["transformers load, CPU", f"{trace['prompt_tokens']}-token forward pass"]
               + [f"{k} {v}" for k, v in sorted(trace["versions"].items()) if k != "torch"]}
    return folder_artifact(folder), runtime, rows


# ---- supplied traces -------------------------------------------------------------------------------------------------

def check_sums(folder):
    """Check every file listed in SHA256SUMS. Returns the number of files; KitError names the first that differs."""
    sums = Path(folder) / "SHA256SUMS"
    if not sums.is_file():
        raise KitError(f"{folder}: no SHA256SUMS file")
    count = 0
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        target = Path(folder) / name.strip().lstrip("*")
        if not target.is_file():
            raise KitError(f"{target}: listed in SHA256SUMS but missing")
        if sha256_file(target) != digest:
            raise KitError(f"{target}: does not match SHA256SUMS (the file was changed after it was captured)")
        count += 1
    return count


def trace_root(folder):
    """(the folder that holds SHA256SUMS and manifest.json, the run name): the trace folder itself, or its parent."""
    folder = Path(folder)
    if (folder / "SHA256SUMS").is_file():
        return folder, None
    if (folder.parent / "SHA256SUMS").is_file():
        return folder.parent, folder.name
    return folder, None


def read_manifest(root_folder):
    path = Path(root_folder) / "manifest.json"
    if not path.is_file():
        raise KitError(f"{root_folder}: no manifest.json")
    return json.loads(path.read_text())


def compare_artifact(local_sha, local_table, manifest):
    """('file' | 'table', message); KitError when neither the file nor the tensor table matches the trace's."""
    claimed = manifest.get("artifact") or {}
    if claimed.get("sha256") and claimed["sha256"] == local_sha:
        return "file", "the artifact's sha256 matches the one the trace was recorded on"
    if claimed.get("tensor_table_sha256") and claimed["tensor_table_sha256"] == local_table:
        return "table", ("the file hashes differ but the tensor table matches (names, types and sizes): the trace "
                         "was recorded on the same model in the same quantization")
    raise KitError("neither the file nor the tensor table matches the one the trace was recorded on: rebuild the "
                   "file with the setup script, then run this again")
