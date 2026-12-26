"""Run and read the llama.cpp programs: version, speed (llama-bench), perplexity and the chat server.

Programs are started with a scrubbed environment (HOME, PATH, TERM and LANG only) so nothing else in the
caller's environment reaches them or their logs.
"""

import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from quantkit.measure.latency import summarize
from quantkit.pins import KitError

MIB = 1024 * 1024
_VERSION = re.compile(r"version:\s*(\S+)\s*\((build \d+, commit \w+)\)")


def scrubbed_env():
    """HOME, PATH, TERM and LANG from the caller's environment, nothing else."""
    return {k: os.environ[k] for k in ("HOME", "PATH", "TERM", "LANG") if k in os.environ}


def require_program(name):
    """The path of a llama.cpp program, or a KitError that names it."""
    found = shutil.which(name)
    if found is None:
        raise KitError(f"{name} not found on PATH: install llama.cpp (see the Environment page)")
    return found


def parse_llama_version(text):
    """{"version": "1.2.0", "build": "build 13368, commit 7b923e60a"} from `llama-cli --version`, or None."""
    m = _VERSION.search(text)
    return {"version": m.group(1), "build": m.group(2)} if m else None


def llama_version(program="llama-cli"):
    """The installed llama.cpp version, from `<program> --version` (the program prints it on stderr)."""
    path = require_program(program)
    run = subprocess.run([path, "--version"], capture_output=True, text=True, env=scrubbed_env(), timeout=60)
    found = parse_llama_version(run.stdout + "\n" + run.stderr)
    if found is None:
        raise KitError(f"could not read a version from `{program} --version`")
    return found


# ---- llama-bench ---------------------------------------------------------------------------------------

def bench_command(program, gguf, threads, prompt=128, gen=32, repetitions=3):
    """The `llama-bench` command line: CPU only (`-dev none`), JSON output."""
    return [program, "-m", str(gguf), "-p", str(prompt), "-n", str(gen), "-t", str(threads), "-dev", "none",
            "-r", str(repetitions), "-o", "json"]


def _json_list(text):
    try:
        data = json.loads(text)
    except ValueError:
        start = text.find("[")
        if start < 0:
            raise KitError("llama-bench printed no JSON")
        try:
            data = json.loads(text[start:])
        except ValueError:
            raise KitError("llama-bench printed JSON that could not be read")
    if not isinstance(data, list):
        raise KitError("llama-bench printed JSON that is not a list of tests")
    return data


def parse_bench(text, prompt=128, gen=32):
    """[{"metric", "slice", "value", "stats", "mean", "stddev", "info"}] for the prompt test then the generation test.

    The value is the median of `samples_ts` when the build prints it (stats then holds the spread); otherwise the
    mean `avg_ts` with `stats` None, and `mean` is True.
    """
    rows = _json_list(text)
    out = []
    for metric, slice_, test in (("prompt_tokens_per_s", f"prompt:{prompt}", lambda r: r.get("n_prompt") == prompt and not r.get("n_gen")),
                                 ("gen_tokens_per_s", f"gen:{gen}", lambda r: r.get("n_gen") == gen and not r.get("n_prompt"))):
        row = next((r for r in rows if isinstance(r, dict) and test(r)), None)
        if row is None or "avg_ts" not in row:
            raise KitError(f"llama-bench output has no {slice_} test")
        samples = row.get("samples_ts")
        info = {k: row.get(k) for k in ("cpu_info", "backends", "build_commit", "build_number", "n_threads")}
        if samples:
            stats = summarize(samples)
            out.append({"metric": metric, "slice": slice_, "value": stats["median"], "stats": stats, "mean": False,
                        "stddev": stats["stdev"], "info": info})
        else:
            out.append({"metric": metric, "slice": slice_, "value": float(row["avg_ts"]), "stats": None, "mean": True,
                        "stddev": float(row.get("stddev_ts") or 0.0), "info": info})
    return out


def run_bench(gguf, threads, prompt=128, gen=32, repetitions=3):
    program = require_program("llama-bench")
    run = subprocess.run(bench_command(program, gguf, threads, prompt, gen, repetitions), capture_output=True,
                         text=True, env=scrubbed_env(), timeout=3600)
    if run.returncode != 0:
        raise KitError(f"llama-bench failed with exit code {run.returncode}; nothing was recorded")
    return parse_bench(run.stdout, prompt, gen)


# ---- llama-perplexity ----------------------------------------------------------------------------------

_FINAL = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")


def parse_perplexity(text):
    """(perplexity, uncertainty) from the `Final estimate` line of llama-perplexity, or None."""
    m = _FINAL.search(text)
    return (float(m.group(1)), float(m.group(2))) if m else None


def run_perplexity(gguf, text_file, threads, context=512, chunks=40):
    program = require_program("llama-perplexity")
    command = [program, "-m", str(gguf), "-f", str(text_file), "-c", str(context), "--chunks", str(chunks),
               "-t", str(threads), "-dev", "none"]
    run = subprocess.run(command, capture_output=True, text=True, env=scrubbed_env(), timeout=3600)
    if run.returncode != 0:
        raise KitError(f"llama-perplexity failed with exit code {run.returncode}; nothing was recorded")
    found = parse_perplexity(run.stdout + "\n" + run.stderr)
    if found is None:
        raise KitError("llama-perplexity printed no `Final estimate` line; nothing was recorded")
    return found


# ---- llama-server ---------------------------------------------------------------------------------------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_command(program, gguf, context, threads, temperature, seed, port, *, slots=1, k_type=None, v_type=None,
                   flash_attn=None, unified=False, metrics=False, log_verbosity=None, host=None):
    """The `llama-server` command line: CPU only, the sampling settings from the manifest.

    With the defaults it is the module 8 command: one slot (`-np 1`), no cache flags. The keywords add, in this
    order: `-ctk`, `-ctv` (cache types), `-fa` (flash attention: on, off or auto), `-kvu` (one cache pool shared by
    the slots), `--metrics`, `-lv` (log verbosity), then `--port` and, when given, `--host`.
    """
    command = [program, "-m", str(gguf), "-c", str(context), "-t", str(threads), "-dev", "none", "--temp",
               str(temperature), "--seed", str(seed), "-np", str(slots)]
    if k_type is not None:
        command += ["-ctk", k_type]
    if v_type is not None:
        command += ["-ctv", v_type]
    if flash_attn is not None:
        command += ["-fa", flash_attn]
    if unified:
        command += ["-kvu"]
    if metrics:
        command += ["--metrics"]
    if log_verbosity is not None:
        command += ["-lv", str(log_verbosity)]
    command += ["--port", str(port)]
    if host is not None:
        command += ["--host", host]
    return command


@contextlib.contextmanager
def serve(gguf, context, threads, temperature, seed, startup_timeout=300, **server_options):
    """Start llama-server on a free port, wait for /health, yield the port, and always stop the process.

    `server_options` are the keywords of `server_command` (slots, cache types, and so on).
    """
    program = require_program("llama-server")
    port = free_port()
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen(server_command(program, gguf, context, threads, temperature, seed, port, **server_options),
                            env=scrubbed_env(), stdout=subprocess.DEVNULL, stderr=log)
    try:
        deadline = time.monotonic() + startup_timeout
        while True:
            if proc.poll() is not None:
                log.seek(0)
                last = next((l for l in reversed(log.read().decode(errors="replace").splitlines()) if l.strip()), "")
                raise KitError(f"llama-server stopped before it was ready (exit code {proc.returncode})"
                               + (f": {last.strip()}" if last else ""))
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).close()
                break
            except (urllib.error.URLError, OSError):
                pass
            if time.monotonic() > deadline:
                raise KitError(f"llama-server was not ready after {startup_timeout} s")
            time.sleep(0.1)
        yield port
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()


def chat(port, system, user, temperature, seed, max_tokens, timeout=600):
    """One chat completion with the prompt cache off. Returns the reply text; raises KitError on an HTTP error."""
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature, "seed": seed, "max_tokens": max_tokens, "cache_prompt": False}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        raise KitError(f"llama-server answered HTTP {e.code}")
    except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as e:
        raise KitError(f"llama-server did not give a reply ({e})")


# ---- llama-completion and its log ----------------------------------------------------------------------

MEASURE_PROMPT = "Hi"


def completion_command(program, gguf, context, threads, k_type, v_type, flash_attn, seed):
    """One short run of `llama-completion`: CPU only, the model read into the process (`-lm none`), one prompt token
    of output, the given cache types, and verbose logs (`-lv 4`) so the runtime prints its memory report."""
    return [program, "-m", str(gguf), "-p", MEASURE_PROMPT, "-n", "1", "-c", str(context), "-t", str(threads),
            "-dev", "none", "-lm", "none", "-ctk", k_type, "-ctv", v_type, "-fa", flash_attn, "-lv", "4", "-no-cnv",
            "--temp", "0", "--seed", str(seed)]


_KV = re.compile(r"llama_kv_cache: size =\s+([\d.]+) MiB \(\s*(\d+) cells,\s+(\d+) layers,\s+\d+/(\d+) seqs\), "
                 r"K \((\w+)\):\s+([\d.]+) MiB, V \((\w+)\):\s+([\d.]+) MiB")
_COMPUTE = re.compile(r"compute buffer size =\s+([\d.]+) MiB")
_HOST = re.compile(r"\|\s+- Host\s+\|\s+(\d+) =\s+(\d+) \+\s+(\d+) \+\s+(\d+)")
_REPACK = re.compile(r"\|\s+- CPU_REPACK\s+\|\s+(\d+) =\s+(\d+)")
_ERROR = re.compile(r"^\s*\S+\s+E\s+(.*)$")


def parse_kv_line(text):
    """The first `llama_kv_cache: size = ...` line as bytes, cells, layers, seqs and the two types, or None."""
    m = _KV.search(text)
    if not m:
        return None
    return {"bytes": float(m.group(1)) * MIB, "cells": int(m.group(2)), "layers": int(m.group(3)),
            "seqs": int(m.group(4)), "k_type": m.group(5), "v_type": m.group(7),
            "k_bytes": float(m.group(6)) * MIB, "v_bytes": float(m.group(8)) * MIB}


def parse_compute_buffer(text):
    """The last `compute buffer size` line, in bytes, or None."""
    found = _COMPUTE.findall(text)
    return round(float(found[-1]) * MIB) if found else None


def parse_breakdown(text):
    """The last `memory breakdown` rows: {"model_mib", "context_mib", "compute_mib", "repack_mib", "total_mib"} or None.

    `repack_mib` is the weights the runtime rewrote for faster CPU kernels (`CPU_REPACK`); 0 when there is none.
    """
    hosts = _HOST.findall(text)
    if not hosts:
        return None
    total, model, context, compute = (int(v) for v in hosts[-1])
    repack = _REPACK.findall(text)
    return {"model_mib": model, "context_mib": context, "compute_mib": compute,
            "repack_mib": int(repack[-1][1]) if repack else 0, "total_mib": total}


def parse_refusal(text):
    """The first error line's message without its tag, or None. The first one names the cause; the last is generic."""
    for line in text.splitlines():
        m = _ERROR.match(line)
        if m:
            words = m.group(1).split()
            for n, word in enumerate(words):
                if word.endswith(":"):
                    return " ".join(words[n + 1:]) or m.group(1)
            return m.group(1)
    return None
