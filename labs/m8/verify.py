"""End-state checks for module 8 (the checks in checks.json call this; it is not part of the lab steps).

Usage (from the labs folder):  uv run python m8/verify.py <name>

Each name prints one line starting with `ok <name>` when the relation holds, or `FAIL <name>: <reason>`.
The checks assert relations and ranges, not one machine's digits; the few exact values are marked `exact`.
"""

import json
import sys
from pathlib import Path

WORK = Path("m8/work")
FOUR = ("f16", "q8_0", "q5_k_m", "q4_k_m")
REASONS = {"value", "nested", "missing-key", "not-json"}


def latest():
    """The newest result record for each (artifact name, metric, slice)."""
    out = {}
    for line in (WORK / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        out[(r["artifact"]["name"], r["metric"], r["slice"])] = r
    return out


def value(results, precision, metric, slice_=None):
    r = results.get((f"llm-{precision}.gguf", metric, slice_))
    if r is None:
        raise KeyError(f"no {metric} record for llm-{precision}.gguf" + (f" ({slice_})" if slice_ else ""))
    return r


def fail(name, why):
    print(f"FAIL {name}: {why}")
    sys.exit(1)


def sizes():
    from gguf import GGUFReader
    res = latest()
    b = {p: value(res, p, "file_bytes")["value"] for p in FOUR}
    w = {p: value(res, p, "bits_per_weight")["value"] for p in FOUR}
    if not b["q4_k_m"] < b["q5_k_m"] < b["q8_0"] < b["f16"]:
        fail("sizes", f"file sizes are not in the order Q4_K_M < Q5_K_M < Q8_0 < F16: {b}")
    for p, lo, hi in (("f16", 16.0, 16.3), ("q8_0", 8.5, 8.8), ("q5_k_m", 6.5, 7.0), ("q4_k_m", 6.2, 6.7)):
        if not lo <= w[p] <= hi:
            fail("sizes", f"{p} bits per weight {w[p]:.2f} is outside {lo} to {hi}")
    if not 2.0 <= b["f16"] / b["q4_k_m"] <= 3.2:
        fail("sizes", "the F16 file should be 2 to 3.2 times the Q4_K_M file")
    n = len(GGUFReader(str(WORK / "llm-f16.gguf")).tensors)
    if n != 290:
        fail("sizes", f"the F16 file holds {n} tensors, expected 290")
    print(f"ok sizes  Q4_K_M < Q5_K_M < Q8_0 < F16; bits per weight within range; 290 tensors")


def fallback():
    from gguf import GGUFReader
    from gguf.constants import GGMLQuantizationType as T
    types = {}
    for t in GGUFReader(str(WORK / "llm-q4_k_m.gguf")).tensors:
        if t.tensor_type in (T.Q5_0, T.Q4_0, T.Q4_K, T.Q6_K, T.Q8_0) and t.name.endswith('.weight'):
            types.setdefault(int(t.shape[0]), set()).add(t.tensor_type.name)
    if "Q5_0" not in types.get(896, set()) and "Q4_0" not in types.get(896, set()):
        fail("fallback", f"no matrix with 896-value rows fell back to a legacy type: {types.get(896)}")
    if "Q4_K" not in {n for names in types.values() for n in names}:
        fail("fallback", "no Q4_K tensor in the Q4_K_M file")
    print(f"ok fallback  896-value rows hold {sorted(types[896])}; Q4_K present elsewhere")


def f16_identity():
    import hashlib
    pin = json.loads(Path("pins.json").read_text())["models"]["qwen2.5-0.5b-instruct"]["gguf"]["f16"]
    h = hashlib.sha256((WORK / "llm-f16.gguf").read_bytes()).hexdigest()
    if h != pin:
        fail("f16-identity", f"sha256 {h[:12]} differs from the pinned {pin[:12]}")
    print(f"ok f16-identity  exact: sha256 {h[:12]} matches pins.json")


def memory_and_speed():
    res = latest()
    rss = {p: value(res, p, "peak_rss_bytes")["value"] for p in FOUR}
    size = {p: value(res, p, "file_bytes")["value"] for p in FOUR}
    for p in FOUR:
        if rss[p] <= size[p]:
            fail("memory", f"{p}: peak memory {rss[p]} is not above the file size {size[p]}")
    if not rss["f16"] > rss["q4_k_m"]:
        fail("memory", "F16 should use more peak memory than Q4_K_M")
    for p in FOUR:
        for metric in ("prompt_tokens_per_s", "gen_tokens_per_s"):
            r = value(res, p, metric, "prompt:128" if metric.startswith("prompt") else "gen:32")
            if r["value"] <= 0 or r["stats"]["n"] != 3 or r["evidence"] != "measured":
                fail("speed", f"{p} {metric}: need a positive value, n 3, evidence measured")
    print("ok memory-speed  peak memory above file size and F16 above Q4_K_M; four speed pairs with n 3")


def extraction():
    res = latest()
    f16 = value(res, "f16", "exact_field")["value"]
    if not 0.85 <= f16 <= 0.97:
        fail("extraction", f"the F16 score {f16:.4f} is outside 0.85 to 0.97")
    for p in FOUR:
        value(res, p, "exact_field")
        for key in ("invoice", "amount", "currency", "due_date"):
            value(res, p, "exact_field", f"field:{key}")
        lines = [json.loads(l) for l in (WORK / "replies" / f"llm-{p}.jsonl").read_text().splitlines()]
        if len(lines) != 24:
            fail("extraction", f"llm-{p}.jsonl holds {len(lines)} records, expected 24")
        for r in lines:
            wrong = not all(r["flags"].values())
            if wrong and r.get("reason") not in REASONS:
                fail("extraction", f"{p} record {r['id']} fails without one of the four reasons")
            if not wrong and r.get("reason"):
                fail("extraction", f"{p} record {r['id']} is correct but carries a reason")
    print(f"ok extraction  F16 {f16:.4f} in range; four files with 24 records, a reason on every failing record")


def comparison():
    c = json.loads((WORK / "report" / "comparison.json").read_text())
    names = [c["baseline"]["name"] if isinstance(c["baseline"], dict) else c["baseline"]] + \
            [x["name"] if isinstance(x, dict) else x for x in c["candidates"]]
    if len(names) != 4:
        fail("comparison", f"the comparison holds {len(names)} files, expected 4")
    fe = c.get("failure_example")
    if not fe or fe["reason"] == "value":
        fail("comparison", "no failure_example, or its reason is `value`; pick a record whose structure changed")
    texts = {json.loads(l)["text"] for l in Path("shared/data/invoices.jsonl").read_text().splitlines()}
    if fe["input"] not in texts:
        fail("comparison", "the failure example's input is not one of the 24 messages")
    print(f"ok comparison  four files; failure_example reason `{fe['reason']}` on one of the 24 messages")


def optional_perplexity():
    res = latest()
    f16 = value(res, "f16", "perplexity")["value"]
    if not 13.0 <= f16 <= 14.5:
        fail("perplexity", f"the F16 perplexity {f16} is outside 13.0 to 14.5")
    for p in FOUR:
        value(res, p, "perplexity")
    print(f"ok perplexity  four records; F16 {f16:.2f} in range")


def optional_lowbit():
    res = latest()
    b3, b2 = value(res, "q3_k_m", "file_bytes")["value"], value(res, "q2_k", "file_bytes")["value"]
    b4 = value(res, "q4_k_m", "file_bytes")["value"]
    if not b2 < b3 < b4:
        fail("lowbit", "file sizes should fall in the order Q2_K < Q3_K_M < Q4_K_M")
    q2 = value(res, "q2_k", "exact_field")["value"]
    q3 = value(res, "q3_k_m", "exact_field")["value"]
    q4 = value(res, "q4_k_m", "exact_field")["value"]
    if not (q2 < 0.5 and q2 < q3 < q4):
        fail("lowbit", f"scores should fall Q4_K_M > Q3_K_M > Q2_K, with Q2_K below 0.5: {q4:.3f} {q3:.3f} {q2:.3f}")
    print(f"ok lowbit  sizes fall and scores fall: Q4_K_M {q4:.3f}, Q3_K_M {q3:.3f}, Q2_K {q2:.3f}")


CHECKS = {"sizes": sizes, "fallback": fallback, "f16-identity": f16_identity, "memory-speed": memory_and_speed,
          "extraction": extraction, "comparison": comparison, "perplexity": optional_perplexity,
          "lowbit": optional_lowbit}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        sys.exit(f"usage: verify.py <{'|'.join(CHECKS)}>")
    try:
        CHECKS[sys.argv[1]]()
    except (KeyError, OSError, ValueError) as e:
        fail(sys.argv[1], f"{type(e).__name__}: {e}")
