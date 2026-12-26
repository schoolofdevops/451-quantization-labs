"""Read and validate a thresholds file (TOML). Everything here refuses with a KitError (exit 2) and writes nothing."""

import math
import tomllib
from pathlib import Path

from quantkit.paths import BRIEFS
from quantkit.pins import KitError
from quantkit.trace import P95_MIN_REQUESTS

RULES = ("at_most", "at_least", "drop_at_most", "reduction_at_least")
SPEED_METRICS = ("prompt_tokens_per_s", "gen_tokens_per_s", "latency_ms", "encode_ms", "ttft_ms", "itl_ms",
                 "throughput_rps", "throughput_tokens_per_s")
TIMING_METRICS = ("ttft_ms", "itl_ms", "latency_ms", "encode_ms")
METRICS = ("file_bytes", "bits_per_weight", "peak_rss_bytes", "exact_field", "accuracy", "recall_at_5",
           "needle_found", "perplexity", "index_bytes", *SPEED_METRICS)
UNITS = {"exact_field": "fields", "accuracy": "images", "recall_at_5": "queries", "needle_found": "prompts"}
EPS = 1e-9


def read_spec(path):
    """The TOML file as a dict; KitError when it cannot be read."""
    try:
        return tomllib.loads(Path(path).read_text())
    except OSError as e:
        raise KitError(f"cannot read thresholds file {path}: {e.strerror}")
    except tomllib.TOMLDecodeError as e:
        raise KitError(f"{Path(path).name} is not valid TOML: {e}")


def trace_facts(manifest, labs_root):
    """{"min_requests", "needles"} read from a supplied-trace brief's trace manifest (source.folder, relative to the
    labs folder), or None for a local brief or a folder that is not there."""
    import json
    source = manifest.get("source") or {}
    if source.get("kind") != "supplied-trace":
        return None
    path = Path(labs_root) / source["folder"] / "manifest.json"
    if not path.is_file():
        return None
    trace = json.loads(path.read_text())
    cells = trace.get("cells", {})
    needle = trace.get("needle", {})
    return {"min_requests": min((c["requests"] for c in cells.values()), default=0),
            "needles": next((v["of"] for v in needle.values()), None)}


def _resolution(metric, manifest, trace):
    """(one unit as a fraction, number of units, unit word) for a fraction metric, or (None, None, None)."""
    if metric == "exact_field":
        count = ((manifest.get("data") or {}).get("test") or {}).get("count")
        return (1 / (count * 4), count * 4, "fields") if count else (None, None, None)
    if metric in ("accuracy", "recall_at_5"):
        count = ((manifest.get("data") or {}).get("test") or {}).get("count")
        return (1 / count, count, UNITS[metric]) if count else (None, None, None)
    if metric == "needle_found" and trace and trace.get("needles"):
        return 1 / trace["needles"], trace["needles"], "prompts"
    return None, None, None


def _num(x):
    return f"{x:g}" if isinstance(x, float) else str(x)


def build_rule(raw, manifest, trace):
    metric, rule, value = raw.get("metric"), raw.get("rule"), raw.get("value")
    slice_, stat = raw.get("slice"), raw.get("stat")
    if metric not in METRICS:
        raise KitError(f"unknown metric '{metric}': one of {', '.join(METRICS)}")
    if rule not in RULES:
        raise KitError(f"unknown rule '{rule}' for {metric}: one of {', '.join(RULES)}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KitError(f"{metric} {rule}: the value must be a number")
    if slice_ == "unwrapped":
        raise KitError("unwrapped is a diagnostic, not the application's contract: gate on the overall exact_field")
    source = (manifest.get("source") or {}).get("kind", "local")
    if metric in SPEED_METRICS and source == "local":
        raise KitError(f"speed is reported, never gated, on a laptop brief: this machine gave 71.8 then 9.6 "
                       f"tokens/s for one file ({metric} {rule} {_num(value)})")
    if stat is not None:
        if stat != "p95":
            raise KitError(f"stat must be p95 (got '{stat}')")
        if metric not in TIMING_METRICS:
            raise KitError(f"stat p95 applies to a timing metric, not {metric}")
        found = (trace or {}).get("min_requests")
        if found is None or found < P95_MIN_REQUESTS:
            raise KitError(f"a p95 needs at least {P95_MIN_REQUESTS} requests per cell; this trace has "
                           f"{'no readable count' if found is None else found}")
    unit, units, word = _resolution(metric, manifest, trace)
    allows = None
    if unit is not None and rule != "reduction_at_least":
        if 0 < value < unit - EPS:
            raise KitError(f"{metric} {rule} {_num(value)} is finer than one {word[:-1]} on this test set "
                           f"(1/{units} = {unit:.4f}): it allows 0 {word}. Write 0 to allow none, or "
                           f"{math.ceil(unit * 10000) / 10000:g} to allow 1")
        if rule == "at_least":
            allows = f"{math.ceil(value / unit - EPS)} of {units} {word}"
        else:
            allows = f"{math.floor(value / unit + EPS)} of {units} {word}"
    return {"metric": metric, "rule": rule, "value": value, "slice": slice_, "stat": stat, "resolution": unit,
            "allows": allows}


def build_block(spec, manifest, trace=None):
    """The `thresholds` block (without `declared` and `source_sha256`) for a parsed file; KitError on any fault."""
    brief, baseline, alternatives = spec.get("brief"), spec.get("baseline"), spec.get("alternatives")
    if brief not in BRIEFS:
        raise KitError(f"brief must be one of {', '.join(BRIEFS)} (got '{brief}')")
    if not isinstance(baseline, str) or not baseline:
        raise KitError("baseline must name the file the others are compared with")
    if not isinstance(alternatives, list) or not alternatives or not all(isinstance(a, str) for a in alternatives):
        raise KitError("alternatives must list at least one file")
    if baseline in alternatives:
        raise KitError(f"{baseline} is the baseline and cannot also be one of the alternatives")
    raw = spec.get("threshold") or []
    if not raw:
        raise KitError("no [[threshold]] rules: declare at least one")
    rules = [build_rule(r, manifest, trace) for r in raw]
    return {"brief": brief, "baseline": baseline, "alternatives": alternatives, "rules": rules}


def describe(rule):
    """One line: `exact_field drop_at_most 0.0105 (allows 1 of 96 fields)`."""
    where = f" [{rule['slice']}]" if rule.get("slice") else ""
    stat = f" {rule['stat']}" if rule.get("stat") else ""
    verb = "needs" if rule["rule"] == "at_least" else "allows"
    tail = f" ({verb} {rule['allows']})" if rule.get("allows") else ""
    return f"{rule['metric']}{where}{stat} {rule['rule']} {_num(rule['value'])}{tail}"


HOST_CORES_RAM = {"g2-standard-8": (8, 32 * 1024 ** 3)}


def manifest_from_trace(labs_root, folder, module, test_count=24):
    """A manifest for a brief whose evidence was made elsewhere: the device, runtime and model come from the supplied
    capture's manifest.json; this machine is written nowhere. The caller has already checked SHA256SUMS."""
    import hashlib
    import json
    from datetime import datetime, timezone

    folder = Path(folder)
    raw = (folder / "manifest.json").read_bytes()
    trace = json.loads(raw)
    gpu = trace["gpu"]
    machine = trace.get("machine_type", "unknown")
    cores, ram = HOST_CORES_RAM.get(machine, (1, 1))
    absolute = folder.resolve()
    try:
        shown = absolute.relative_to(Path(labs_root).resolve()).as_posix()
    except ValueError:
        shown = absolute.as_posix()
    repo = trace["model"]
    return {
        "schema": "manifest/1", "module": module, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {"key": repo.split("/")[-1].lower(), "repo": repo, "revision": trace["revision"], "parameters": None},
        "data": {"key": "invoices", "revision": None, "calibration": None, "tuning": None,
                 "test": {"split": "all", "count": test_count}},
        "runtime": {"name": "vllm", "version": trace["vllm"], "provider": None, "build": None,
                    "packages": {"torch": trace["torch"], "transformers": trace["transformers"]}},
        "device": {"id": gpu.lower().replace("nvidia ", "nvidia-").replace(" ", "-"), "class": "cuda-gpu",
                   "cpu": f"host of the {machine} machine (not recorded in the capture)", "arch": "x86_64",
                   "cores": cores, "ram_bytes": ram, "accelerator": gpu,
                   "os": f"Linux {trace.get('image', 'unknown image')}, driver {trace['driver']}, CUDA {trace['cuda']}"},
        "protocol": {"threads": 1, "batch": 1, "sequence_lengths": None, "warmup": 0, "repetitions": 1, "seed": 451},
        "decoding": None,
        "source": {"kind": "supplied-trace", "folder": shown, "manifest_sha256": hashlib.sha256(raw).hexdigest()},
    }
