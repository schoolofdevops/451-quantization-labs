"""Latency of one ONNX file under the measurement protocol: warm-up, repetitions, median, load apart."""

import collections
import json
import os
import tempfile
import time

import numpy as np
import onnxruntime as ort


OPT_LEVELS = {"none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
              "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}


def _options(threads, profile=False, folder=None, opt_level=None):
    options = ort.SessionOptions()
    if opt_level:
        options.graph_optimization_level = OPT_LEVELS[opt_level]
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = os.path.join(folder, "profile")
    return options


TOKEN_DTYPES = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(int32)": np.int32}
FILL_TOKEN, CLS_TOKEN, SEP_TOKEN = 2023, 101, 102
DEFAULT_TOKENS = 16


def make_input(session, sequence_length=None):
    """One input for every model input: batch 1, every other unnamed or dynamic dimension 1.

    A text model (it has `input_ids`) gets INT64 token ids of `sequence_length` tokens: [CLS] 101, one
    ordinary token id repeated, [SEP] 102; `attention_mask` is ones and every other input is zeros.
    """
    inputs = session.get_inputs()
    text = any(i.name == "input_ids" for i in inputs)
    feed = {}
    for meta in inputs:
        dims = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
        if text and len(dims) == 2:
            dims[1] = sequence_length or DEFAULT_TOKENS
        dtype = TOKEN_DTYPES.get(meta.type)
        if dtype is None:
            raise ValueError(f"cannot make an input of type {meta.type}")
        if text and meta.name == "input_ids":
            array = np.full(dims, FILL_TOKEN, dtype=dtype)
            array[:, 0], array[:, -1] = CLS_TOKEN, SEP_TOKEN
        elif text and meta.name == "attention_mask":
            array = np.ones(dims, dtype=dtype)
        else:
            array = np.zeros(dims, dtype=dtype)
        feed[meta.name] = array
    return feed


def summarize(times_ms):
    t = np.asarray(times_ms, dtype=np.float64)
    return {"n": int(len(t)), "median": float(np.median(t)),
            "p95": float(np.percentile(t, 95)) if len(t) >= 100 else None,
            "min": float(t.min()), "max": float(t.max()), "stdev": float(t.std())}


def _time(session, feed, warmup, repetitions):
    for _ in range(warmup):
        session.run(None, feed)
    times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1e3)
    return summarize(times)


def _session(path, threads, provider, opt_level=None):
    start = time.perf_counter()
    session = ort.InferenceSession(str(path), _options(threads, opt_level=opt_level), providers=[provider])
    return session, (time.perf_counter() - start) * 1e3


def measure_latency(path, threads, warmup, repetitions, provider="CPUExecutionProvider", opt_level=None):
    """Returns (load_ms, stats). One session; the first runs are discarded. `opt_level`: none, basic or all (None: the default, all)."""
    session, load_ms = _session(path, threads, provider, opt_level)
    return load_ms, _time(session, make_input(session), warmup, repetitions)


def measure_latency_by_length(path, threads, warmup, repetitions, lengths, provider="CPUExecutionProvider"):
    """Returns (load_ms, {length: stats}) for a text model: one session, each length timed on its own."""
    session, load_ms = _session(path, threads, provider)
    return load_ms, {n: _time(session, make_input(session, n), warmup, repetitions) for n in lengths}


def profile_kernels(path, threads, runs=20, provider="CPUExecutionProvider"):
    """Kernels the runtime executed per inference: {kernel name: runs per inference}.

    These are the kernel names, which can differ from the node names in the file (a Conv node can run
    as QLinearConv). The profile file is written in a temporary folder and deleted.
    """
    with tempfile.TemporaryDirectory() as folder:
        session = ort.InferenceSession(str(path), _options(threads, True, folder), providers=[provider])
        feed = make_input(session)
        for _ in range(runs):
            session.run(None, feed)
        events = json.load(open(session.end_profiling()))
    counts = collections.Counter(e["args"]["op_name"] for e in events
                                 if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"))
    return {name: count / runs for name, count in sorted(counts.items())}
