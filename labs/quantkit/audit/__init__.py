"""`qk audit`: what an artifact stores, how it is packed, which operators run it, and what the runtime showed.

An audit is a list of rows. Every row says where it came from in one of four classes:

  stored       read from the file: a header, a tensor table, initializers, an operator list
  profiler     the runtime's own profile or operator table (ONNX Runtime profile JSON, the torch profiler)
  log          the runtime's own log lines (buffers, repack layouts, kernel names, scheduler placement)
  source-only  a statement in source code or documentation that no run on this device showed

A row may carry a `signal` (`low-precision`, `fallback` or `refused`) when it is the row a verdict rests on.
"""

import hashlib

CLASSES = ("stored", "profiler", "log", "source-only")
VERDICTS = ("runs-low-precision", "runs-fallback", "does-not-run", "unknown")
DEVICES = ("cpu", "apple-m4-gpu", "nvidia-l4", "nvidia-rtx-pro-6000")
RULE = ("does-not-run when a row shows the runtime refused the artifact; runs-fallback when a row shows a wider type "
        "than the stored one for the quantized layers; runs-low-precision when a profiler or log row names a "
        "low-precision kernel or layout for them; unknown when only stored and source-only rows say anything")


def row(section, item, value, cls, source, signal=None):
    out = {"section": section, "item": item, "value": str(value), "class": cls, "source": source}
    if signal:
        out["signal"] = signal
    return out


def suggest(rows):
    """(verdict, the sentence naming the rows it rests on)."""
    signals = {}
    for r in rows:
        if r.get("signal"):
            signals.setdefault(r["signal"], []).append(r)
    for signal, verdict in (("refused", "does-not-run"), ("fallback", "runs-fallback"),
                            ("low-precision", "runs-low-precision")):
        if signals.get(signal):
            first = signals[signal][0]
            return verdict, f"{verdict}: rests on the {first['class']} row '{first['item']}' ({first['value']})"
    return "unknown", "unknown: only stored and source-only rows say anything about what ran"


def build_audit(artifact, device, runtime, source, rows):
    verdict, rule = suggest(rows)
    return {"schema": "audit/1", "artifact": artifact, "device": device, "runtime": runtime, "source": source,
            "rows": rows, "suggested_verdict": verdict, "verdict_rule": rule}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def table_sha256(lines):
    """Hash of a tensor table: one line per tensor, sorted (names, types and shapes, never values)."""
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()
