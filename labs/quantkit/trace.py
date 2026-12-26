"""Serving traces: the request sets, a client that streams them through llama-server at a given concurrency, and
the reader that turns a trace into counted statistics.

A `trace/1` file holds every request of one run at one concurrency level, with times in seconds from the start of
the level and the timestamps of every streamed token, so any statistic can be recomputed from it. The reader
prints a request count beside every statistic and reports a 95th percentile only for 100 requests or more.
"""

import hashlib
import json
import math
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from quantkit.measure.llama import llama_version, require_program, serve
from quantkit.pins import KitError

P95_MIN_REQUESTS = 100
SHORT_FILLER_TOKENS = 120
LONG_FILLER_TOKENS = 1200
LONG_SINGLE_FILLER_TOKENS = 3070
INSTRUCTION = "Summarize the following text in one sentence.\n\n"
MAX_TOKENS = 48


def latency_stats(values):
    """{"n", "median", "p95", "min", "max", "stdev"}; p95 (nearest rank) only for P95_MIN_REQUESTS or more values."""
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    p95 = ordered[math.ceil(0.95 * n) - 1] if n >= P95_MIN_REQUESTS else None
    return {"n": n, "median": float(statistics.median(ordered)), "p95": p95, "min": ordered[0], "max": ordered[-1],
            "stdev": float(statistics.pstdev(ordered))}


# ---- the request sets ----------------------------------------------------------------------------------------

def _filler(messages, start, tokens, count_tokens):
    """Whole invoice messages, one after another from message `start`, until the text holds `tokens` tokens."""
    parts, used, i = [], 0, start
    while used < tokens:
        text = messages[i % len(messages)]["text"]
        parts.append(text)
        used += count_tokens(text) + 1
        i += 1
    return "\n".join(parts)


def build_request_sets(messages, count_tokens):
    """The three fixed request sets, built only from the invoice messages (no randomness, no clock).

    `requests-16`: 12 short and 4 long (every fourth), `requests-short-120`: 120 short, `requests-long-3k`: one request
    of about 3,000 tokens, longer than a 2,048-token slot.
    """
    def make(i, kind, start, tokens):
        return {"id": i, "kind": kind, "prompt": INSTRUCTION + _filler(messages, start, tokens, count_tokens),
                "max_tokens": MAX_TOKENS}
    sixteen = [make(i, "long" if i % 4 == 3 else "short", i * 5, LONG_FILLER_TOKENS if i % 4 == 3 else SHORT_FILLER_TOKENS)
               for i in range(16)]
    short = [make(i, "short", i * 3, SHORT_FILLER_TOKENS) for i in range(120)]
    return {"requests-16": sixteen, "requests-short-120": short,
            "requests-long-3k": [make(0, "long", 7, LONG_SINGLE_FILLER_TOKENS)]}


def write_request_sets(folder, sets):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, requests in sets.items():
        path = folder / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in requests))
        paths.append(path)
    return paths


def read_requests(path):
    path = Path(path)
    if not path.is_file():
        raise KitError(f"request file not found: {path}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---- the client ----------------------------------------------------------------------------------------------

def _get(port, path, timeout=30):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout).read().decode()


def read_metrics(port):
    """The Prometheus counters the server prints, as {name: number}; None when /metrics is not there."""
    try:
        text = _get(port, "/metrics")
    except (urllib.error.URLError, OSError):
        return None
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            try:
                out[name] = float(value)
            except ValueError:
                pass
    return out or None


def stream_request(port, request, seed, t0, timeout=1800):
    """One streamed chat completion. Returns the request's trace entry; a rejected request is kept, not raised."""
    body = {"messages": [{"role": "user", "content": request["prompt"]}], "temperature": 0, "seed": seed,
            "max_tokens": request.get("max_tokens", MAX_TOKENS), "stream": True, "cache_prompt": False,
            "stream_options": {"include_usage": True}}
    entry = {"id": request["id"], "kind": request["kind"], "prompt_tokens": None, "output_tokens": None,
             "start_s": None, "first_token_s": None, "end_s": None, "ttft_ms": None, "itl_ms": None,
             "token_gaps_ms": None, "status": "ok", "error": None}
    http = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                  {"Content-Type": "application/json"})
    start = time.monotonic()
    entry["start_s"] = start - t0
    stamps, usage = [], None
    try:
        with urllib.request.urlopen(http, timeout=timeout) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices and choices[0].get("delta", {}).get("content"):
                    stamps.append(time.monotonic())
    except urllib.error.HTTPError as e:
        try:
            message = json.loads(e.read().decode())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = f"HTTP {e.code}"
        entry["status"] = "rejected" if e.code == 400 else "error"
        entry["error"] = f"HTTP {e.code}: {message}"
    except (urllib.error.URLError, OSError, ValueError) as e:
        entry["status"] = "error"
        entry["error"] = str(e)
    entry["end_s"] = time.monotonic() - t0
    if entry["status"] == "ok":
        if not stamps:
            entry["status"], entry["error"] = "error", "the server sent no content"
        else:
            gaps = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
            entry["first_token_s"] = stamps[0] - t0
            entry["ttft_ms"] = (stamps[0] - start) * 1000
            entry["token_gaps_ms"] = gaps
            entry["itl_ms"] = statistics.mean(gaps) if gaps else None
            entry["output_tokens"] = (usage or {}).get("completion_tokens", len(stamps))
    entry["prompt_tokens"] = (usage or {}).get("prompt_tokens")
    return entry


def run_level(port, requests, concurrency, seed):
    """Send every request with at most `concurrency` in flight. Returns (entries in request order, wall seconds, busy slots max)."""
    results = [None] * len(requests)
    nxt, lock, busy = [0], threading.Lock(), []
    t0 = time.monotonic()

    def worker():
        while True:
            with lock:
                i = nxt[0]
                nxt[0] += 1
            if i >= len(requests):
                return
            results[i] = stream_request(port, requests[i], seed, t0)

    stop = threading.Event()

    def watch():
        while not stop.is_set():
            try:
                busy.append(sum(1 for s in json.loads(_get(port, "/slots")) if s.get("is_processing")))
            except (urllib.error.URLError, OSError, ValueError):
                pass
            stop.wait(0.25)

    watcher = threading.Thread(target=watch)
    watcher.start()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    stop.set()
    watcher.join()
    return results, wall, max(busy) if busy else None


def trace_name(requests_path, concurrency, unified):
    stem = Path(requests_path).stem
    suffix = "" if stem == "requests-16" else "-" + (stem[len("requests-"):] if stem.startswith("requests-") else stem)
    return f"cpu-conc{concurrency}{suffix}{'-kvu' if unified else ''}.json"


def run_traces(requests_path, weights, slots, context, k_type, v_type, concurrencies, unified, out_dir, threads,
               temperature, seed, startup_timeout=300):
    """Start llama-server on 127.0.0.1 once, run each concurrency level, write one trace per level. Returns the paths."""
    requests = read_requests(requests_path)
    sha = hashlib.sha256(Path(requests_path).read_bytes()).hexdigest()
    version = llama_version()
    precision = Path(weights).stem[4:] if Path(weights).stem.startswith("llm-") else Path(weights).stem
    written = []
    require_program("llama-server")
    with serve(weights, context, threads, temperature, seed, startup_timeout, slots=slots, k_type=k_type,
               v_type=v_type, unified=unified, metrics=True, host="127.0.0.1") as port:
        slot_list = json.loads(_get(port, "/slots"))
        per_slot = slot_list[0]["n_ctx"] if slot_list else None
        for level in concurrencies:
            before = read_metrics(port)
            entries, wall, busy = run_level(port, requests, level, seed)
            after = read_metrics(port)
            trace = {"schema": "trace/1", "source": "llama.cpp",
                     "runtime": {"name": "llama.cpp", "version": version["version"], "build": version["build"]},
                     "model": Path(weights).name, "precision": precision, "cache": {"k": k_type, "v": v_type},
                     "slots": slots, "context_per_slot": per_slot, "unified": bool(unified), "concurrency": level,
                     "threads": threads, "requests_file": Path(requests_path).name, "requests_sha256": sha,
                     "wall_s": wall, "requests": entries, "busy_slots_max": busy,
                     "server_metrics": {"before": before, "after": after} if before and after else None}
            path = Path(out_dir) / trace_name(requests_path, level, unified)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(trace, indent=1) + "\n")
            written.append((path, trace))
    return written


# ---- the reader ----------------------------------------------------------------------------------------------

def request_set_name(trace):
    """`short-120` for requests-short-120.jsonl, None for the core request file."""
    name = Path(trace.get("requests_file") or "").stem
    if not name or name == "requests-16":
        return None
    return name[len("requests-"):] if name.startswith("requests-") else name


def summarize_trace(trace):
    """{group name: summary} for all requests and for each kind when there is more than one.

    A summary has n (answered requests), rejected, errors, ttft, itl (latency_stats, or None), rps, tokens_per_s.
    """
    wall = trace["wall_s"]

    def one(entries):
        ok = [r for r in entries if r["status"] == "ok"]
        ttft = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
        itl = [r["itl_ms"] for r in ok if r["itl_ms"] is not None]
        return {"requests": len(entries), "n": len(ok), "rejected": sum(r["status"] == "rejected" for r in entries),
                "errors": sum(r["status"] == "error" for r in entries),
                "ttft": latency_stats(ttft) if ttft else None, "itl": latency_stats(itl) if itl else None,
                "rps": len(ok) / wall, "tokens_per_s": sum(r["output_tokens"] or 0 for r in ok) / wall}

    groups = {"all": one(trace["requests"])}
    kinds = list(dict.fromkeys(r["kind"] for r in trace["requests"]))
    if len(kinds) > 1:
        for kind in kinds:
            groups[kind] = one([r for r in trace["requests"] if r["kind"] == kind])
    return groups


def slice_for(trace, group):
    parts = [f"conc:{trace['concurrency']}"]
    if group != "all":
        parts.append(f"kind:{group}")
    elif trace.get("kind_label"):
        parts.append(f"kind:{trace['kind_label']}")
    if trace.get("kv_label"):
        parts.append(f"kv:{trace['kv_label']}")
    name = request_set_name(trace)
    if name:
        parts.append(f"set:{name}" + ("-kvu" if trace.get("unified") else ""))
    elif trace.get("unified"):
        parts.append("set:core-kvu")
    return "/".join(parts)


def format_trace(label, trace, groups, evidence="measured"):
    cache = trace["cache"]
    pair = cache["k"] if cache["k"] == cache["v"] else f"{cache['k']}/{cache['v']}"
    where = (f"slots {trace['slots']} x {trace['context_per_slot']:,} tokens" if trace.get("slots")
             else f"max concurrency {trace['concurrency']}")
    lines = [f"{label}  {trace['runtime']['name']} {trace['runtime'].get('version') or ''}  {trace['model']}  cache {pair}  "
             f"{where}  concurrency {trace['concurrency']}  evidence {evidence}"]
    short = False
    for name, g in groups.items():
        head = f"  {'all requests' if name == 'all' else 'kind ' + name}: {g['requests']} sent, answered {g['n']}, rejected {g['rejected']}"
        if g["errors"]:
            head += f", failed {g['errors']}"
        lines.append(head)
        for title, key in (("time to first token", "ttft"), ("inter-token latency", "itl")):
            s = g[key]
            if s is None:
                lines.append(f"    {title}: no answered request")
                continue
            line = f"    {title}: median {s['median']:.1f} ms (n {s['n']}), max {s['max']:.1f} ms"
            if s["p95"] is not None:
                line += f", p95 {s['p95']:.1f} ms"
            else:
                short = True
            lines.append(line)
        lines.append(f"    throughput: {g['rps']:.3f} requests/s, {g['tokens_per_s']:.1f} output tokens/s "
                     f"(n {g['n']}, wall {trace['wall_s']:.1f} s)")
    if trace.get("busy_slots_max") is not None:
        lines.append(f"  busy slots seen: up to {trace['busy_slots_max']}")
    if short:
        lines.append(f"  p95 not reported: {groups['all']['requests']} requests, at least {P95_MIN_REQUESTS} needed")
    return lines


# ---- vllm bench serve results --------------------------------------------------------------------------------

VLLM_KEYS = ("ttfts", "itls", "output_lens", "input_lens", "duration", "max_concurrency")
_CELL = re.compile(r"kv-(?P<kv>[A-Za-z0-9_]+)_conc-(?P<conc>\d+)_(?P<kind>[a-z]+)\.json$")


def read_vllm_bench(path):
    """A `vllm bench serve --save-result --save-detailed` file as a trace/1 object (source vllm-bench).

    The per-request lists (`ttfts` in seconds, `itls` as one list of gaps in seconds per request, `output_lens`,
    `input_lens`, `errors`) and `duration` come from the file; the cell (cache dtype, concurrency, prompt kind)
    comes from the file name `kv-<dtype>_conc-<n>_<kind>.json` the capture script writes.
    """
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise KitError(f"{path.name} is not a readable JSON file ({e})")
    missing = [k for k in VLLM_KEYS if k not in doc]
    if missing:
        raise KitError(f"{path.name} has no `{'`, `'.join(missing)}` (vllm bench serve needs --save-result and "
                       "--save-detailed)")
    m = _CELL.search(path.name)
    kv = (m.group("kv") if m else doc.get("kv_cache_dtype") or (doc.get("metadata") or {}).get("kv_cache_dtype")) or "unknown"
    kind = m.group("kind") if m else "all"
    errors = doc.get("errors") or [""] * len(doc["ttfts"])
    requests = []
    for i, ttft in enumerate(doc["ttfts"]):
        failed = bool(errors[i]) or ttft is None
        gaps = [g * 1000 for g in doc["itls"][i]] if i < len(doc["itls"]) and doc["itls"][i] else None
        requests.append({"id": i, "kind": kind, "prompt_tokens": doc["input_lens"][i], "output_tokens": doc["output_lens"][i],
                         "start_s": None, "first_token_s": None, "end_s": None,
                         "ttft_ms": None if failed else ttft * 1000, "itl_ms": statistics.mean(gaps) if gaps and not failed else None,
                         "token_gaps_ms": gaps, "status": "error" if failed else "ok", "error": errors[i] or None})
    return {"schema": "trace/1", "source": "vllm-bench",
            "runtime": {"name": "vllm", "version": doc.get("vllm_version") or (doc.get("metadata") or {}).get("vllm_version"),
                        "build": None},
            "model": doc.get("model_id") or "unknown", "precision": "bf16", "cache": {"k": kv, "v": kv},
            "slots": None, "context_per_slot": None, "unified": None,
            "concurrency": int(m.group("conc")) if m else int(doc["max_concurrency"]), "wall_s": float(doc["duration"]),
            "requests": requests, "busy_slots_max": None, "server_metrics": None, "kv_label": kv, "kind_label": kind,
            "requests_file": None}


# ---- a folder of supplied files ----------------------------------------------------------------------------------

def check_sums(folder):
    """Check every file listed in SHA256SUMS. Returns the number checked; KitError names the first mismatch."""
    folder = Path(folder)
    sums = folder / "SHA256SUMS"
    if not sums.is_file():
        raise KitError(f"{folder.name}/SHA256SUMS is missing: download the supplied files again")
    checked = 0
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        target = folder / name
        if not target.is_file():
            raise KitError(f"{name} is listed in SHA256SUMS and missing from {folder.name}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise KitError(f"{name} does not match SHA256SUMS: download the supplied files again")
        checked += 1
    return checked


def manifest_lines(folder):
    """The capture manifest in a few lines: machine, versions, checkpoint, cache types, budget, cells."""
    manifest = json.loads((Path(folder) / "manifest.json").read_text())
    lines = [f"capture: {manifest.get('gpu')}, driver {manifest.get('driver')}, CUDA {manifest.get('cuda')}",
             f"software: vLLM {manifest.get('vllm')}, torch {manifest.get('torch')}",
             f"model: {manifest.get('model')} at revision {manifest.get('revision')}",
             f"cache types: {', '.join(manifest.get('kv_cache_dtypes', []))}; cache budget {manifest.get('cache_budget')}"]
    cells = manifest.get("cells", [])
    if isinstance(cells, dict):      # as scripts/gpu-capture/post/m11.py writes them: {cell name: {...}}
        cells = [{"file": f"bench/{name}.json", "kind": c["kind"], "concurrency": c["concurrency"], "kv": c["cache"],
                  "num_prompts": c["requests"]} for name, c in cells.items()]
    for cell in cells:
        lines.append(f"  cell {cell['file']}: {cell['kind']} prompts, concurrency {cell['concurrency']}, "
                     f"cache {cell['kv']}, {cell['num_prompts']} requests")
    return lines, manifest
