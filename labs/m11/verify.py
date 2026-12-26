"""End-state checks for module 11 (the checks in checks.json and optional.checks.json call this; it is not a lab step).

Usage (from the labs folder):  uv run python m11/verify.py <name>

Each name prints one line starting with `ok <name>` when the relation holds, `skip <name>` when the optional part has
nothing to check yet, or `FAIL <name>: <reason>` (exit code 1).
The checks assert relations with margins well below every value measured. They never assert a speed, a latency or a
throughput value or ordering, never an exact peak resident size, and never the long-context order of the weights step
against the cache step in peak memory (that gap is smaller than the run-to-run spread). Exact values are integers from
the files, the build or the request set.
"""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

WORK = Path("m11/work")
SUPPLIED = Path("m11/supplied/traces/vllm-l4")
MIB = 1024 * 1024
Q8_BYTES, Q4_BYTES = 531073568, 397813280
TOLERANCE_BYTES = 5243                                   # 0.005 MiB, the precision the runtime prints


def fail(name, why):
    print(f"FAIL {name}: {why}")
    sys.exit(1)


def records(work=None):
    path = Path(work or WORK) / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def latest(metric, evidence="measured", work=None):
    """{(artifact name, slice): newest record} for one metric and evidence label."""
    out = {}
    for r in records(work):
        if r["metric"] == metric and r["evidence"] == evidence:
            out[(r["artifact"]["name"], r["slice"])] = r
    return out


def qk(*args):
    done = subprocess.run(["uv", "run", "qk", *args], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


# ---- core ------------------------------------------------------------------------------------------------

def setup():
    for name, size in (("llm-q8_0.gguf", Q8_BYTES), ("llm-q4_k_m.gguf", Q4_BYTES)):
        path = WORK / name
        if not path.is_file() or path.stat().st_size != size:
            fail("setup", f"{path} is missing or not {size:,} bytes: delete m11/work/llm-*.gguf and run bash m11/setup.sh")
        code, out = qk("gguf", str(path))
        for want in ("blocks 24", "kv heads 2", "heads 14", "embedding 896"):
            if want not in out:
                fail("setup", f"qk gguf {path.name} does not print `{want}`")
    for name, count in (("requests-16.jsonl", 16), ("requests-short-120.jsonl", 120), ("requests-long-3k.jsonl", 1)):
        path = WORK / name
        if not path.is_file() or len([l for l in path.read_text().splitlines() if l.strip()]) != count:
            fail("setup", f"{path} should hold {count} request(s); run bash m11/setup.sh")
    print("ok setup  both GGUF files have the pinned sizes and 24 blocks, 2 KV heads, 14 heads, embedding 896; "
          "the request files are in place")


def _impl_agrees(path):
    sys.path.insert(0, str(Path.cwd()))
    from quantkit.estimate import compare_impl
    from quantkit.pins import KitError
    try:
        return compare_impl(path)
    except KitError as e:
        return 1, [str(e)]


def estimator():
    code, lines = _impl_agrees("m11/solution/estimate.py")
    if code != 0 or "60 of 60" not in lines[0]:
        fail("estimator", f"the reference estimator does not agree with the kit: {lines[0]}")
    learner = Path("m11/starter/estimate.py")
    note = "the reference file agrees on 60 of 60 cases"
    if learner.is_file():
        code, lines = _impl_agrees(learner)
        if code != 0 and "not written yet" not in lines[0]:
            fail("estimator", f"your m11/starter/estimate.py: {lines[0]}. The context is stored in cells of 256, "
                              "and K and V each take bytes per element from the block table")
        note = ("your estimate.py agrees on 60 of 60 cases" if code == 0
                else "your estimate.py is not written yet, so the reference file was checked")
    estimated = latest("kv_cache_bytes", "estimated")
    for name in ("llm-q8_0.gguf", "llm-q4_k_m.gguf"):
        for slice_, value in (("ctx:512/k:f16/v:f16", 6291456), ("ctx:32768/k:f16/v:f16", 402653184)):
            r = estimated.get((name, slice_))
            if r is None or r["value"] != value:
                fail("estimator", f"no estimated kv_cache_bytes of {value} for {name} ({slice_}); run `qk estimate "
                                  "memory m11/work/llm-q8_0.gguf m11/work/llm-q4_k_m.gguf --context 512 32768 --cache f16 q8_0 q4_0 "
                                  "--impl m11/starter/estimate.py --module m11`")
    print(f"ok estimator  {note}; estimated records of 6,291,456 and 402,653,184 bytes for both files")


def _rows():
    return [(f, c, n) for f in ("llm-q8_0.gguf", "llm-q4_k_m.gguf") for c in ("f16", "q8_0") for n in (512, 32768)]


def breakdown():
    found = {m: latest(m) for m in ("kv_cache_bytes", "runtime_weights_bytes", "compute_buffer_bytes", "peak_rss_bytes")}
    for file, cache, ctx in _rows():
        slice_ = f"ctx:{ctx}/k:{cache}/v:{cache}"
        for metric, table in found.items():
            r = table.get((file, slice_))
            if r is None:
                fail("breakdown", f"no {metric} record for {file} ({slice_}); run `qk measure cache` with the runs file: "
                                  "all eight rows must succeed in one run")
            if metric == "peak_rss_bytes" and (r["stats"] or {}).get("n") != 3:
                fail("breakdown", f"peak_rss_bytes for {file} ({slice_}) has no stats.n of 3: set repetitions = 3")
    print("ok breakdown  eight rows, each with the reported cache, the weights, the compute buffer and a peak with n 3")


def estimate_matches():
    measured, estimated = latest("kv_cache_bytes"), latest("kv_cache_bytes", "estimated")
    for file, cache, ctx in _rows():
        slice_ = f"ctx:{ctx}/k:{cache}/v:{cache}"
        m, e = measured.get((file, slice_)), estimated.get((file, slice_))
        if m is None or e is None:
            fail("estimate-matches", f"{file} ({slice_}) needs a measured and an estimated kv_cache_bytes record")
        if abs(m["value"] - e["value"]) > TOLERANCE_BYTES:
            fail("estimate-matches", f"{file} ({slice_}): reported {m['value']} bytes, estimated {e['value']}; compare the "
                                     "cells in the runtime's llama_kv_cache line with the context your estimator rounds to")
    print("ok estimate-matches  the reported cache equals the estimate within 0.005 MiB in all eight rows")


def saves_more():
    path = WORK / "report" / "memory.json"
    if not path.is_file():
        fail("saves-more", "report/memory.json is missing; run `qk compare --memory --module m11`")
    rows = {r["context"]: r for r in json.loads(path.read_text())["contexts"]}
    if not {512, 32768} <= set(rows):
        fail("saves-more", "the saving table needs the contexts 512 and 32768")
    short = rows[512]
    gap = short["weights_change"]["peak_rss_saving_bytes"] - short["cache_change"]["peak_rss_saving_bytes"]
    if gap < 50 * MIB:
        fail("saves-more", f"at 512 tokens the weights step should save at least 50 MiB more than the cache step; the gap is "
                           f"{gap / MIB:.1f} MiB")
    small, large = short["cache_change"]["reported_kv_saving_bytes"], rows[32768]["cache_change"]["reported_kv_saving_bytes"]
    if not large > 50 * small > 0:
        fail("saves-more", "the reported cache saving at 32768 tokens should be more than 50 times the saving at 512")
    print(f"ok saves-more  at 512 tokens the weights step saves {gap / MIB:.0f} MiB more than the cache step; the reported "
          f"cache saving grows {large / small:.0f}-fold to 32768 tokens (the long-context order in peak memory is printed, not asserted)")


def break_():
    results = WORK / "results.jsonl"
    before = hashlib.sha256(results.read_bytes()).hexdigest() if results.is_file() else None
    code, out = qk("measure", "cache", "--runs", "m11/fixtures/cache-runs-fa-off.toml", "--module", "m11")
    if code != 2:
        fail("break", f"with flash attention off the run should exit 2, it exited {code}")
    if "llama.cpp refused:" not in out:
        fail("break", "the output has no line starting `llama.cpp refused:`")
    after = hashlib.sha256(results.read_bytes()).hexdigest() if results.is_file() else None
    if before != after:
        fail("break", "results.jsonl changed: a refused run must leave it as it was")
    print("ok break  flash attention off: exit 2, a `llama.cpp refused:` line, results.jsonl unchanged")


def cache_quality():
    scores = latest("exact_field")
    value = {}
    for pair in ("f16/f16", "q8_0/q8_0", "q4_0/q4_0", "q4_0/f16", "f16/q4_0"):
        k, v = pair.split("/")
        r = scores.get(("llm-q4_k_m.gguf", f"k:{k}/v:{v}"))
        if r is None:
            fail("cache-quality", f"no exact_field record for cache {pair}; run both loops of Part C")
        value[pair] = r["value"]
    base = value["f16/f16"]
    if base < 0.80:
        fail("cache-quality", f"the f16 cache scores {base:.3f}, below 0.80: check the weights file and the manifest")
    if abs(value["q8_0/q8_0"] - base) > 0.05:
        fail("cache-quality", f"the q8_0 cache scores {value['q8_0/q8_0']:.3f}, more than 0.05 from the f16 cache's {base:.3f}")
    for pair in ("q4_0/q4_0", "q4_0/f16"):
        if base - value[pair] < 0.50:
            fail("cache-quality", f"the cache {pair} (a q4_0 K cache) scores {value[pair]:.3f}; on this model it should be at "
                                  f"least 0.50 below the f16 cache's {base:.3f}")
    print(f"ok cache-quality  f16 {base:.3f}, q8_0 within 0.05, both q4_0 K caches at least 0.50 below; "
          "the K f16 / V q4_0 record is present")


def trace():
    from quantkit.schemas import validate
    stats = {}
    for r in records():
        if r["metric"] in ("ttft_ms", "itl_ms") and r["slice"] in ("conc:1", "conc:4") and r["evidence"] == "measured":
            stats[(r["metric"], r["slice"])] = r["stats"]
    busy = {}
    for level in (1, 4):
        path = WORK / "traces" / f"cpu-conc{level}.json"
        if not path.is_file():
            fail("trace", f"{path} is missing; run the trace command as the page shows")
        doc = json.loads(path.read_text())
        problems = validate("trace", doc)
        if problems:
            fail("trace", f"{path.name}: {problems[0]}")
        if len(doc["requests"]) != 16 or any(r["status"] != "ok" for r in doc["requests"]):
            fail("trace", f"{path.name} should hold 16 answered requests; a rejected request means the request file or the "
                          "slot settings changed")
        if (doc["slots"], doc["context_per_slot"]) != (4, 2048):
            fail("trace", f"{path.name}: {doc['slots']} slots of {doc['context_per_slot']} tokens, expected 4 of 2048")
        busy[level] = doc["busy_slots_max"]
        for metric in ("ttft_ms", "itl_ms"):
            s = stats.get((metric, f"conc:{level}"))
            if s is None or s["n"] != 16 or s["p95"] is not None:
                fail("trace", f"no {metric} record for conc:{level} with n 16 and p95 null; run `qk trace read` on both traces")
        for metric in ("throughput_rps", "throughput_tokens_per_s"):
            if ("%s" % metric, f"conc:{level}") not in {(r["metric"], r["slice"]) for r in records()}:
                fail("trace", f"no {metric} record for conc:{level}")
    if busy[1] != 1 or not busy[4] or busy[4] <= 1:
        fail("trace", f"busy slots: {busy[1]} at concurrency 1 (expected 1) and {busy[4]} at concurrency 4 (expected more than 1)")
    print(f"ok trace  two traces of 16 answered requests, 4 slots of 2048 tokens; busy slots {busy[1]} and up to {busy[4]}; "
          "every statistic has n 16 and p95 null")


def predictions(*steps):
    path = WORK / "predictions.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.is_file() else []
    seen = {r["step"]: r for r in rows}
    for step in steps:
        if step not in seen or not seen[step]["observed"]:
            fail("predictions", f"{step} has no observed value; run `qk predict {step} --observed \"...\"`")
    print(f"ok predictions  {len(steps)} predictions with their observed values")


def note():
    path = WORK / "report" / "serving-note.md"
    if not path.is_file():
        fail("note", "report/serving-note.md is missing; write it from the template on the page")
    text = path.read_text()
    heads = ["Question", "Memory breakdown", "Which change saves more", "Cache precision and quality", "Serving trace", "Recommendation"]
    sections, current = {}, None
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
        if m:
            current = m.group(1).lower()
            sections[current] = ""
        elif current:
            sections[current] += line.strip()
    for h in heads:
        if not sections.get(h.lower()):
            fail("note", f"the heading '{h}' is missing or has nothing under it")
    memory = json.loads((WORK / "report" / "memory.json").read_text())
    if len(memory.get("cache_quality", [])) < 5 or len(memory.get("contexts", [])) < 2:
        fail("note", "report/memory.json needs the saving table and five cache_quality rows: run `qk compare --memory` and "
                     "`qk compare --cache-quality`")
    print("ok note  six headings with text under each; memory.json holds the saving table and five cache rows")


# ---- optional ----------------------------------------------------------------------------------------------

def _captured():
    return (SUPPLIED / "SHA256SUMS").is_file()


def _skip(name):
    print(f"skip {name}  {SUPPLIED} holds only NOT-CAPTURED.md: the GPU capture has not been made yet")


def opt_gpu_files():
    if not _captured():
        return _skip("opt-gpu-files")
    for line in (SUPPLIED / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        if hashlib.sha256((SUPPLIED / name).read_bytes()).hexdigest() != digest:
            fail("opt-gpu-files", f"{name} does not match SHA256SUMS")
    manifest = json.loads((SUPPLIED / "manifest.json").read_text())
    for key in ("gpu", "driver", "cuda", "vllm", "torch", "revision"):
        if not manifest.get(key):
            fail("opt-gpu-files", f"manifest.json has no {key}")
    if not {"auto", "fp8"} <= set(manifest.get("kv_cache_dtypes", [])):
        fail("opt-gpu-files", "manifest.json should name both cache types, auto and fp8")
    print("ok opt-gpu-files  every file matches SHA256SUMS; the manifest names the GPU, driver, CUDA, vLLM, torch, revision and both cache types")


CAPACITY = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")


def opt_gpu_capacity():
    estimated = [r for r in records() if r["metric"] == "kv_cache_bytes" and r["evidence"] == "estimated"
                 and (r["slice"] or "").startswith("budget:4GiB")]
    if len(estimated) < 2:
        fail("opt-gpu-capacity", "no estimated records for the 4 GiB budget; run `qk estimate memory --config "
                                 "m11/supplied/qwen2.5-7b-instruct.config.json --cache-budget 4GiB --request-tokens 4224 "
                                 "--cache bf16 fp8 --module m11`")
    if not _captured():
        return print("skip opt-gpu-capacity  the 4 GiB estimate is recorded; the capacity lines of the startup logs are "
                     "not captured yet")
    tokens = {}
    for name, label in (("capacity-auto-budget4g.txt", "bf16"), ("capacity-fp8-budget4g.txt", "fp8")):
        found = CAPACITY.search((SUPPLIED / name).read_text()) if (SUPPLIED / name).is_file() else None
        if not found:
            fail("opt-gpu-capacity", f"{name} has no `GPU KV cache size: N tokens` line; read the line the startup log printed")
        tokens[label] = int(found.group(1).replace(",", ""))
    ratio = tokens["fp8"] / tokens["bf16"]
    if not 1.8 <= ratio <= 2.1:
        fail("opt-gpu-capacity", f"the fp8 capacity is {ratio:.2f} times the bf16 one, expected 1.8 to 2.1")
    print(f"ok opt-gpu-capacity  the 4 GiB estimate is recorded; the fp8 cache holds {ratio:.2f} times the bf16 cache's tokens")


def opt_gpu_trace():
    if not _captured():
        return _skip("opt-gpu-trace")
    cells = {(r["slice"], r["artifact"]["name"]): r for r in records()
             if r["metric"] == "ttft_ms" and r["evidence"] == "supplied-trace"}
    if len(cells) < 8:
        fail("opt-gpu-trace", f"{len(cells)} supplied-trace cells found, 8 expected; run `qk trace read "
                              "m11/supplied/traces/vllm-l4 --module m11`")
    for (slice_, _), r in cells.items():
        if r["stats"]["n"] < 100 or not isinstance(r["stats"]["p95"], (int, float)):
            fail("opt-gpu-trace", f"{slice_}: needs at least 100 requests and a numeric p95")
    print("ok opt-gpu-trace  eight supplied-trace cells, each with at least 100 requests and a p95")


def opt_needle():
    found = latest("needle_found")
    got = {}
    for cache in ("f16", "q8_0", "q4_0"):
        r = found.get(("llm-q4_k_m.gguf", f"k:{cache}/v:{cache}/tokens:2000"))
        if r is None or r["stats"]["n"] != 6:
            fail("opt-needle", f"no needle_found record with n 6 for cache {cache} at 2000 tokens; run the optional step")
        got[cache] = round(r["value"] * 6)
    if not got["q4_0"] < got["f16"]:
        fail("opt-needle", f"q4_0 found {got['q4_0']} of 6 and f16 found {got['f16']}: on this model the q4_0 cache should find fewer")
    print(f"ok opt-needle  f16 {got['f16']} of 6, q8_0 {got['q8_0']} of 6, q4_0 {got['q4_0']} of 6 (found counts, not rates)")


def opt_tail():
    long_ = [r for r in records() if r["metric"] == "ttft_ms" and (r["slice"] or "").endswith("set:short-120")]
    if not long_:
        fail("opt-tail", "no ttft_ms record for the 120-request set; run the optional step")
    s = long_[-1]["stats"]
    if s["n"] < 100 or not isinstance(s["p95"], (int, float)) or s["p95"] > s["max"]:
        fail("opt-tail", f"the 120-request record has n {s['n']} and p95 {s['p95']}: p95 must be a number not above the maximum")
    core = [r for r in records() if r["metric"] == "ttft_ms" and r["slice"] == "conc:4"]
    if not core or core[-1]["stats"]["p95"] is not None:
        fail("opt-tail", "the 16-request trace should have p95 null")
    print(f"ok opt-tail  {s['n']} requests: p95 is reported and not above the maximum; the 16-request trace has p95 null")


def opt_slots():
    folder = WORK / "traces"
    plain, kvu = folder / "cpu-conc1-long-3k.json", folder / "cpu-conc1-long-3k-kvu.json"
    if not plain.is_file() or not kvu.is_file():
        fail("opt-slots", "both traces of the 3,000-token request are needed; run the optional step")
    a, b = json.loads(plain.read_text()), json.loads(kvu.read_text())
    rejected = [r for r in a["requests"] if r["status"] == "rejected"]
    if len(rejected) != 1 or "exceeds the available context size" not in (rejected[0]["error"] or ""):
        fail("opt-slots", "without -kvu the long request should be rejected with a message naming the context size")
    if any(r["status"] != "ok" for r in b["requests"]) or not b["unified"]:
        fail("opt-slots", "with -kvu the long request should be accepted")
    if not a["context_per_slot"] < b["context_per_slot"]:
        fail("opt-slots", "the slot should be larger with -kvu than without it")
    print(f"ok opt-slots  rejected with {a['context_per_slot']:,} tokens per slot, accepted with the unified cache "
          f"({b['context_per_slot']:,} tokens)")


CHECKS = {"setup": setup, "estimator": estimator, "breakdown": breakdown, "estimate-matches": estimate_matches,
          "saves-more": saves_more, "break": break_, "cache-quality": cache_quality, "trace": trace,
          "predictions": predictions, "note": note, "opt-gpu-files": opt_gpu_files, "opt-gpu-capacity": opt_gpu_capacity,
          "opt-gpu-trace": opt_gpu_trace, "opt-needle": opt_needle, "opt-tail": opt_tail, "opt-slots": opt_slots}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CHECKS:
        print(f"usage: m11/verify.py <{'|'.join(CHECKS)}>", file=sys.stderr)
        sys.exit(2)
    CHECKS[sys.argv[1]](*sys.argv[2:])
