"""What the runtime did: parsers for logs, profiles and traces. They match patterns, never whole lines, because the
text of a log is specific to a build."""

import re
from collections import Counter

from quantkit.audit import row

TS = r"(?:\d+\.\d+\.\d+\.\d+ [A-Z] )?"
BUFFER = re.compile(TS + r"load_tensors:\s+(\w+) model buffer size\s*=\s*([0-9.]+) MiB")
REPACK = re.compile(r"repack: repack tensor \S+ with (\w+)")
CANNOT = re.compile(r"\(and (\d+) others\) cannot be used with preferred buffer type (\w+)")
OFFLOAD = re.compile(r"load_tensors: (offloaded \d+/\d+ layers to \w+)")
KERNEL = re.compile(r"compiling pipeline: base = '(kernel_mul_mv\w*?_(\w+?)_f32\w*)'")
NODE = re.compile(r"node #\s*\d+ \(\s*MUL_MAT\):\s+\S+\s+\(\s*\S+\) \[\s*(\w+)\s*\]")

LOW_PRECISION_OPS = {"QLinearConv", "QGemm", "QLinearMatMul", "MatMulInteger", "MatMulIntegerToFloat", "ConvInteger",
                     "DynamicQuantizeMatMul", "MatMulNBits", "QLinearAdd", "QLinearAveragePool"}
LOW_PRECISION_DTYPES = {"float8_e4m3fn", "float8_e5m2", "uint8", "int8"}


def _log(item, value, source, signal=None):
    return row("execution", item, value, "log", source, signal)


def llama_log_rows(text):
    """Rows from a `llama-completion -lv 5` log (buffers, repack layouts, Metal kernels)."""
    rows = []
    src = "llama.cpp -lv 5 log"
    buffers = {}
    for name, mib in BUFFER.findall(text):
        if float(mib) > 0:
            buffers[name] = mib
    for name, mib in buffers.items():
        rows.append(_log(f"buffer {name}", f"{mib} MiB", src))
    layouts = Counter(REPACK.findall(text))
    for layout, count in sorted(layouts.items()):
        rows.append(_log(f"repack layout {layout}", f"{count} tensors", src, "low-precision"))
    cannot = [int(n) + 1 for n, _ in CANNOT.findall(text)]
    if cannot:
        rows.append(_log("tensors the loader says cannot use CPU_REPACK", max(cannot), src))
    kernels = {}
    for base, kind in KERNEL.findall(text):
        kernels.setdefault(kind, set()).add(base)
    for kind, names in sorted(kernels.items(), key=lambda kv: (kv[0].startswith(("ext_", "mma_")), kv[0])):
        rows.append(_log(f"Metal matmul kernels for {kind}", ", ".join(sorted(names)), src, "low-precision"))
    offload = OFFLOAD.search(text)
    if offload:
        rows.append(_log("the loader's offload line (text, not placement)", offload.group(1), src))
    return rows


def sched_rows(text):
    """MUL_MAT nodes by backend in the last graph of a `GGML_SCHED_DEBUG=2` dump."""
    graphs = re.split(r"(?=## SPLIT #0)", text)[1:]
    if not graphs:
        return []
    counts = Counter(NODE.findall(graphs[-1]))
    if not counts:
        return []
    value = ", ".join(f"{b} {n}" for b, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return [_log("MUL_MAT nodes by backend, last graph", value, "llama.cpp GGML_SCHED_DEBUG=2 dump")]


def ort_profile_rows(events, level, optimized_ops=None, signal_level=True):
    """Rows from the node events of an ONNX Runtime profile (`signal_level`: this level carries the verdict)."""
    src = f"ONNX Runtime profile, optimization {level}"
    nodes = [e for e in events if e.get("cat") == "Node" and str(e.get("name", "")).endswith("_kernel_time")]
    ops = Counter(e["args"]["op_name"] for e in nodes)
    providers = sorted({e["args"]["provider"] for e in nodes})
    rows = [row("execution", f"opt {level}: node events", len(nodes), "profiler", src)]
    for op, count in sorted(ops.items(), key=lambda kv: (-kv[1], kv[0])):
        rows.append(row("execution", f"opt {level}: executed {op}", count, "profiler", src))
    rows.append(row("execution", f"opt {level}: providers", ", ".join(providers), "profiler", src))
    if optimized_ops is not None:
        rows.append(row("execution", f"opt {level}: saved optimized graph matches the profile",
                        "yes" if dict(optimized_ops) == dict(ops) else f"no (profile {sum(ops.values())} nodes, graph "
                        f"{sum(optimized_ops.values())})", "profiler", src))
    integer = sorted(set(ops) & LOW_PRECISION_OPS)
    signal = None
    if signal_level:
        signal = "low-precision" if integer else "fallback"
    value = ", ".join(integer) if integer else ", ".join(sorted(ops))
    label = "integer kernels: " if integer else "no integer kernel; ran: "
    rows.append(row("execution", f"opt {level}: kernels for the quantized layers", label + value, "profiler", src, signal))
    return rows


TOP_OPERATORS = 6
MATRIX_OPERATORS = ("aten::mm", "aten::addmm", "aten::linear", "aten::matmul")


def ckpt_trace_rows(trace):
    """Rows from a `ckpt-trace/1` file written by m12/widen.py."""
    src = f"torch run of {trace['checkpoint']} ({trace['prompt_tokens']}-token forward pass)"
    rows = []
    for stage, key in (("after load", "after_load"), ("after one forward pass", "after_forward")):
        snap = trace[key]
        for dtype, count in sorted(snap["dtypes"].items(), key=lambda kv: -kv[1]):
            rows.append(row("execution", f"parameters {stage}: {dtype}", count, "log", src))
        rows.append(row("execution", f"parameter bytes {stage}", snap["bytes"], "log", src))
        rows.append(row("execution", f"layers.0.mlp.down_proj {stage}",
                        ", ".join(f"{k} {v}" for k, v in sorted(snap["down_proj0"].items())), "log", src))
    before, after = trace["after_load"]["dtypes"], trace["after_forward"]["dtypes"]
    narrow_before = sorted(set(before) & LOW_PRECISION_DTYPES)
    narrow_after = sorted(set(after) & LOW_PRECISION_DTYPES)
    widened = bool(narrow_before) and not narrow_after
    rows.append(row("execution", "weights after one forward pass",
                    ("none of " + ", ".join(narrow_before) + " is left; the weights are "
                     + ", ".join(sorted(set(after) - {"float32"}))) if widened else
                    "still held as " + (", ".join(narrow_after) or "the stored type"),
                    "log", src, "fallback" if widened else "low-precision"))
    ops = sorted(trace["operators"].items(), key=lambda kv: (-kv[1], kv[0]))
    shown = {op for op, _ in ops[:TOP_OPERATORS]} | {op for op in MATRIX_OPERATORS if op in trace["operators"]}
    rows.append(row("execution", "operator kinds in the profile", len(ops), "profiler", src))
    for op, count in ops:
        if op in shown:
            rows.append(row("execution", f"operator {op}", count, "profiler", src))
    rows.append(row("execution", "top-1 token of the forward pass", repr(trace["top1"]), "log", src))
    return rows


VLLM_HEADER = re.compile(r"Backends selected for (.+?):\s*$")
VLLM_ROW = re.compile(r"^\s{1,4}(attention|linear|moe)\s*\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*$")
VLLM_FALLBACK = re.compile(r"Set VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback"
                           r"|falling back to the slow and unoptimized emulation backend"
                           r"|Weight-only FP4 compression will be used")
VLLM_FAILURE = re.compile(r"^\w*(?:Error|Exception)\b")
# A log line as vLLM 0.35.0 prints it: `(EngineCore pid=4234) INFO 12-25 14:16:59 [utils.py:415] text`. Every row of the
# backends table is such a line; the documentation's example prints the rows without the prefix.
VLLM_PREFIX = re.compile(r"^(?:\([^)]*\)\s+)?(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+\S+\s+\S+\s+\[[^\]]+\]\s?")
VLLM_GENERIC_FAILURE = re.compile(r"^RuntimeError: Engine core initialization failed")


def _unprefixed(line):
    return VLLM_PREFIX.sub("", line, count=1)


def vllm_rows(text, started=True):
    """Rows from a vLLM startup log: the "Backends selected" table, fallback warnings, a startup failure.

    Reconciled with the real logs of one L4 run (vLLM 0.35.0, 2026-12-25): table rows and warnings carry the log prefix,
    a linear or moe row whose kernel is not `unquantized` is a low-precision kernel row, and the warnings that say a
    kernel runs activations unquantized, falls back to emulation, or uses weight-only FP4 are fallback rows."""
    rows = []
    src = "vLLM startup log"
    inside = False
    for raw in text.splitlines():
        line = _unprefixed(raw)
        if VLLM_HEADER.search(line):
            inside = True
            continue
        if inside:
            m = VLLM_ROW.match(line)
            if m:
                kind, count, backend, modules = m.groups()
                signal = "low-precision" if kind in ("linear", "moe") and not backend.startswith("unquantized") else None
                rows.append(_log(f"backend for {kind} layers ({modules})", f"{count} layers: {backend}", src, signal))
                continue
            if not line.strip().startswith("layer"):
                inside = False
        if VLLM_FALLBACK.search(line):
            rows.append(_log("activation fallback warning" if "fallback." in line else "fallback warning", line.strip(), src, "fallback"))
    if not started:
        lines = [_unprefixed(l).strip() for l in text.splitlines()]
        failures = [i for i, l in enumerate(lines) if VLLM_FAILURE.match(l)]
        specific = [i for i in failures if not VLLM_GENERIC_FAILURE.match(lines[i])]
        pick = (specific or failures or [None])[0]
        if pick is not None:
            message = lines[pick]
            if message.endswith("Reasons:") and pick + 1 < len(lines):
                message += " " + lines[pick + 1]
            rows.append(_log("startup failure", message, src, "refused"))
    return rows


def read_ckpt_trace(path):
    """A `ckpt-trace/1` file, checked against its schema."""
    import json
    from quantkit.pins import KitError
    from quantkit.schemas import validate
    trace = json.loads(open(path).read())
    problems = validate("ckpt-trace", trace)
    if problems:
        raise KitError("m12/widen.py wrote a trace that is not valid: " + "; ".join(problems))
    return trace
