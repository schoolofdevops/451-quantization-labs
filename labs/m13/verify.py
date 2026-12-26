"""End-state checks for module 13 (the checks in checks.json and optional.checks.json call this; it is not a lab step).

Usage (from the labs folder):  uv run python m13/verify.py <name>

Each name prints one line starting with `ok <name>` when the relation holds, `skip <name>` when the optional part has
nothing to check yet, or `FAIL <name>: <reason>` (exit code 1).
Never asserted: any speed or order of speeds, any exact peak-memory value, which alternative passes the memory rule, whether
Q4_K_M passes the quality rule (platform-dependent), or the decision itself (`ship` and `keep-baseline` are both accepted when
they are consistent with the checks). Exact values are only file sizes of the pinned recipe, the deterministic score of
committed replies, and arithmetic on the manifest.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
WORK = Path("m13/work")
SUPPLIED = Path("m13/supplied")
FIXTURES = Path("m13/fixtures")
SIZES = {"f16": 994156608, "q8_0": 531073568, "q4_k_m": 397813280, "q3_k_m": 355471904}
FILES = {t: f"llm-{t}.gguf" for t in SIZES}
REASONS = ("value", "nested", "missing-key", "not-json", "wrong-class")
PLACEHOLDERS = {"", "todo", "none", "none.", "n/a", "-"}
MANIFEST_SHA = "87621b787895ca91562ed52e37919036719f70f69cf46a65165ed90077b20405"
SPEED_METRICS = {"prompt_tokens_per_s", "gen_tokens_per_s", "latency_ms", "encode_ms", "ttft_ms", "itl_ms",
                 "throughput_rps", "throughput_tokens_per_s"}


def fail(name, why):
    print(f"FAIL {name}: {why}")
    sys.exit(1)


def qk(*args, cwd=None, labs=None):
    cmd = ["uv", "run"] + (["--project", str(labs)] if labs else []) + ["qk", *args]
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    return done.returncode, done.stdout + done.stderr


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    path = Path(path)
    if not path.is_file():
        fail(name, f"{path} is missing")
    return json.loads(path.read_text())


def records(folder):
    path = Path(folder) / "results.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.is_file() else []


def latest(recs, name, metric, slice_=None):
    found = None
    for r in recs:
        if r["artifact"]["name"] == name and r["metric"] == metric and r["slice"] == slice_:
            found = r
    return found


def validate(kind, doc, name):
    from quantkit.schemas import validate as v
    problems = v(kind, doc)
    if problems:
        fail(name, f"{kind} file is not valid: {problems[0]}")


def sections(folder):
    """The text of each `## heading` of decision.md."""
    text = (Path(folder) / "report" / "decision.md").read_text()
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    return {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


# ---- core ------------------------------------------------------------------------------------------------

def setup():
    for t, size in SIZES.items():
        f = WORK / FILES[t]
        if not f.is_file() or f.stat().st_size != size:
            fail("setup", f"{f} is missing or not {size:,} bytes: run bash m13/setup.sh. A different size means the file "
                          "was converted from a folder with another name")
    print("ok setup  four GGUF files have their pinned sizes")


def declared():
    m = load(WORK / "manifest.json", "declared")
    th = m.get("thresholds")
    if not th:
        fail("declared", "manifest.json has no thresholds block: run qk decide --declare m13/starter/thresholds.toml --module m13")
    if th["brief"] != "structured-extraction" or th["baseline"] != FILES["f16"] or len(th["alternatives"]) < 2:
        fail("declared", "thresholds must name brief structured-extraction, baseline llm-f16.gguf and at least two alternatives")
    rules = {r["metric"]: r for r in th["rules"]}
    for metric, rule in (("file_bytes", "reduction_at_least"), ("peak_rss_bytes", "at_most"), ("exact_field", "drop_at_most")):
        if metric not in rules or rules[metric]["rule"] != rule:
            fail("declared", f"missing rule: {metric} {rule}")
    v = rules["exact_field"]["value"]
    if v != 0 and v < 1 / 96 - 1e-9:
        fail("declared", f"exact_field drop_at_most {v} is finer than one field (1/96)")
    digest = sha(WORK / "manifest.json")
    bad = [r for r in records(WORK) if r["manifest_sha256"] != digest]
    if bad:
        fail("declared", f"{len(bad)} records were measured under another manifest: start a new work folder and declare first")
    print(f"ok declared  thresholds in manifest {digest[:12]}, every record carries it")


def granularity():
    before = sha(WORK / "manifest.json")
    code, out = qk("decide", "--declare", str(FIXTURES / "thresholds-one-point.toml"), "--module", "m13")
    if code != 2 or "finer than one field" not in out:
        fail("granularity", f"expected exit 2 with 'finer than one field', got exit {code}")
    if sha(WORK / "manifest.json") != before:
        fail("granularity", "manifest.json changed on a refused declaration")
    print("ok granularity  0.01 refused, manifest unchanged")


def measured():
    recs = records(WORK)
    digest = sha(WORK / "manifest.json")
    shas = {}
    for t, name in FILES.items():
        for metric in ("file_bytes", "bits_per_weight", "peak_rss_bytes", "prompt_tokens_per_s", "gen_tokens_per_s",
                       "exact_field"):
            r = latest(recs, name, metric, {"prompt_tokens_per_s": "prompt:128", "gen_tokens_per_s": "gen:32"}.get(metric))
            if r is None:
                fail("measured", f"no {metric} record for {name}: run the Part B loops")
            if r["manifest_sha256"] != digest:
                fail("measured", f"{metric} of {name} was measured under another manifest")
            if metric.endswith("_per_s"):
                s = r.get("stats") or {}
                if s.get("n", 0) < 3 or "min" not in s or "max" not in s:
                    fail("measured", f"{metric} of {name} needs stats with n >= 3, min and max")
        if latest(recs, name, "exact_field", "unwrapped") is None:
            fail("measured", f"no unwrapped slice for {name}")
        n = sum(1 for r in recs if r["artifact"]["name"] == name and r["metric"] == "exact_field"
                and (r["slice"] or "").startswith("template:"))
        if n < 6:
            fail("measured", f"{name} has {n} template slices, expected 6")
        names = {r["artifact"].get("sha256") for r in recs if r["artifact"]["name"] == name}
        if len(names) != 1 or None in names:
            fail("measured", f"{name} must carry one non-null file sha256 on every record, found {sorted(map(str, names))}")
        shas[t] = names.pop()
    print("ok measured  four files x size, bits, memory, speed, extraction, one sha256 each")


def compare():
    c = load(WORK / "report" / "comparison.json", "compare")
    recs = records(WORK)
    if c.get("baseline") != FILES["f16"] or sorted(c.get("candidates", [])) != sorted(v for k, v in FILES.items() if k != "f16"):
        fail("compare", "comparison.json must have baseline llm-f16.gguf and the three other files as candidates")
    keys = {"artifact", "metric", "slice", "value", "delta_vs_baseline", "evidence"}
    for row in c["rows"]:
        if set(row) != keys:
            fail("compare", f"row keys are {sorted(row)}, expected the six keys and no 'mixed'")
        r = latest(recs, row["artifact"], row["metric"], row["slice"])
        if r is None or r["value"] != row["value"]:
            fail("compare", f"row {row['artifact']} {row['metric']} {row['slice']} differs from the latest record: run qk compare again")
    fe = c.get("failure_example")
    if not fe or fe.get("reason") not in REASONS[:4]:
        fail("compare", "failure_example is missing or its reason is not one of value, nested, missing-key, not-json")
    print("ok compare  file form, rows equal the latest records, failure example present")


def gates():
    recs = records(WORK)
    f16 = latest(recs, FILES["f16"], "file_bytes")["value"]
    q8 = latest(recs, FILES["q8_0"], "file_bytes")["value"]
    if not 1 - q8 / f16 < 0.5:
        fail("gates", f"Q8_0 reduction {1 - q8 / f16:.4f} should be below 0.5")
    m = load(WORK / "manifest.json", "gates")
    rules = m["thresholds"]["rules"]
    if any(r["metric"] in SPEED_METRICS for r in rules):
        fail("gates", "no threshold may name a speed metric in a laptop brief")
    base = latest(recs, FILES["f16"], "exact_field")["value"]
    q3 = latest(recs, FILES["q3_k_m"], "exact_field")["value"]
    limit = next(r["value"] for r in rules if r["metric"] == "exact_field")
    if not base - q3 > limit:
        fail("gates", f"Q3_K_M dropped {base - q3:.4f}, within the declared {limit}: check the rule gates the overall exact_field, not unwrapped")
    if any(r.get("slice") == "unwrapped" for r in rules):
        fail("gates", "a rule gates the unwrapped diagnostic")
    md = (WORK / "report" / "decision.md")
    if not md.is_file() or "reported, never gated" not in md.read_text():
        fail("gates", "report/decision.md is missing or has no 'reported, never gated' speed rows: run qk decide --draft --module m13")
    print("ok gates  Q8_0 fails size, Q3_K_M fails quality, no speed rule, speed rows reported")


def colleague_break():
    before = {p: sha(p) for p in sorted((WORK / "report").glob("*")) if p.is_file()}
    code, out = qk("decide", "--module", "m13", "--decision-file", str(FIXTURES / "decision-ship-q3.md"))
    if code != 1 or "fails exact_field" not in out or "diagnostic, not the gated metric" not in out:
        fail("colleague-break", f"expected exit 1 naming 'fails exact_field' and the diagnostic, got exit {code}")
    after = {p: sha(p) for p in sorted((WORK / "report").glob("*")) if p.is_file()}
    if before != after:
        fail("colleague-break", "report/ changed: --decision-file must never write")
    print("ok colleague-break  shipping llm-q3_k_m.gguf exits 1 and report/ is unchanged")


def tamper():
    manifest = load(WORK / "manifest.json", "tamper")
    digest = sha(WORK / "manifest.json")
    recs = records(WORK)
    if not recs or any(r["manifest_sha256"] != digest for r in recs):
        fail("tamper", "manifest.json is not the one every record was measured under: put the threshold back to the value you declared")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copy(LABS / "pins.json", root / "pins.json")
        copy = root / "m13" / "work"
        shutil.copytree(WORK, copy, ignore=shutil.ignore_patterns("*.gguf"))
        edited = json.loads((copy / "manifest.json").read_text())
        for r in edited["thresholds"]["rules"]:
            if r["metric"] == "exact_field":
                r["value"] = 0.4
        (copy / "manifest.json").write_text(json.dumps(edited, indent=2) + "\n")
        code, out = qk("decide", "--module", "m13", cwd=root, labs=LABS)
        if code != 2 or "thresholds changed after" not in out:
            fail("tamper", f"expected exit 2 with 'thresholds changed after' on the edited copy, got exit {code}")
    print("ok tamper  an edited threshold is refused in a copy; your manifest has the declared bytes")


def decision():
    d = load(WORK / "report" / "decision.json", "decision")
    validate("decision", d, "decision")
    if d["decision"] not in ("ship", "keep-baseline"):
        fail("decision", f"decision is {d['decision']}: write ship or keep-baseline")
    if not d["declared_before_results"] or d.get("mixed_manifests"):
        fail("decision", "declared_before_results must be true and mixed_manifests false")
    rb = (d.get("rollback_condition") or "").strip()
    if rb.lower() in PLACEHOLDERS:
        fail("decision", "the rollback condition is a placeholder")
    if d["decision"] == "ship":
        if FILES["f16"] not in rb:
            fail("decision", "the rollback condition must name llm-f16.gguf, the file you go back to")
        mine = [c for c in d["checks"] if c["artifact"] == d["chosen"]]
        if not mine or any(c["status"] != "pass" for c in mine):
            fail("decision", f"{d['chosen']} does not pass every check in the record")
    if not d.get("failure_example") or not d.get("worst_slice"):
        fail("decision", "failure_example and worst_slice must be present")
    before = {p: sha(p) for p in (WORK / "report").glob("decision.*")}
    code, out = qk("decide", "--module", "m13")
    if code != 0:
        fail("decision", f"qk decide exits {code} on your folder: {out.strip().splitlines()[-1] if out.strip() else ''}")
    d2 = load(WORK / "report" / "decision.json", "decision")
    for k in ("decision", "chosen", "checks"):
        if d[k] != d2[k]:
            fail("decision", f"decision.json {k} differs from what the kit computes: do not edit it by hand")
    print(f"ok decision  {d['decision']} {d.get('chosen') or ''}".rstrip())


def predictions(*steps):
    steps = steps or ("m13-q8-half", "m13-survivor")
    path = WORK / "predictions.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.is_file() else []
    seen = {r["step"]: r for r in rows}
    for step in steps:
        if step not in seen or not seen[step].get("observed"):
            fail("predictions", f"{step} has no observed value; run `qk predict {step} --observed \"...\"`")
    print(f"ok predictions  {len(steps)} predictions with their observed values")


def work_complete():
    code, out = qk("check", "m13")
    if code != 0:
        first = next((l for l in out.splitlines() if l.startswith("FAIL")), out.strip().splitlines()[-1] if out.strip() else "no output")
        fail("work-complete", f"`qk check m13` exits {code}: {first}")
    print("ok work-complete  qk check m13 exits 0")


# ---- optional ----------------------------------------------------------------------------------------------

def _brief(name):
    return WORK / "briefs" / name


def opt_endpoint_manifest():
    folder = SUPPLIED / "endpoint" / "l4-7b"
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        if not (folder / rel).is_file() or sha(folder / rel) != digest:
            fail("opt-endpoint-manifest", f"{folder / rel} does not match SHA256SUMS: copy m13/supplied/endpoint/ again from the labs repository")
    if sha(folder / "manifest.json") != MANIFEST_SHA:
        fail("opt-endpoint-manifest", "the capture's manifest.json is not the committed one")
    b = _brief("shared-endpoint")
    if not b.is_dir():
        print("skip opt-endpoint-manifest  m13/work/briefs/shared-endpoint does not exist yet; the capture files match their SHA256SUMS")
        return
    m = load(b / "manifest.json", "opt-endpoint-manifest")
    dev = m["device"]
    if m.get("source", {}).get("kind") != "supplied-trace" or dev["class"] != "cuda-gpu" or "L4" not in str(dev.get("accelerator")):
        fail("opt-endpoint-manifest", "the brief manifest must come from the trace (source supplied-trace, NVIDIA L4): use --from-trace")
    if "apple" in json.dumps(dev).lower():
        fail("opt-endpoint-manifest", "an Apple string in the device: this machine's CPU must not be written")
    if not any(r["metric"] == "ttft_ms" and r.get("stat") == "p95" for r in m.get("thresholds", {}).get("rules", [])):
        fail("opt-endpoint-manifest", "no ttft_ms p95 rule: declare m13/starter/endpoint-thresholds.toml")
    print("ok opt-endpoint-manifest  capture matches SHA256SUMS; brief manifest describes the L4")


def opt_endpoint_quality():
    b = _brief("shared-endpoint")
    recs = records(b)
    if not recs:
        print("skip opt-endpoint-quality  no records in the shared-endpoint brief yet")
        return
    want = {"qwen2.5-7b-kv-auto": (94 / 96, 1.0), "qwen2.5-7b-kv-fp8": (0.0, 0.0)}
    for name, (fe, nf) in want.items():
        r = latest(recs, name, "exact_field")
        if r is None or abs(r["value"] - fe) > 1e-9:
            fail("opt-endpoint-quality", f"{name} exact_field is {r and r['value']}, expected {fe}: run o1a-4 with the same artifact names")
        r = latest(recs, name, "needle_found")
        if r is None or r["value"] != nf or r["stats"]["n"] != 6:
            fail("opt-endpoint-quality", f"{name} needle_found should be {nf} with stats.n 6")
        cells = [x for x in recs if x["artifact"]["name"] == name and x["metric"] == "ttft_ms"]
        if len({x["slice"] for x in cells}) != 4 or any(x["stats"]["n"] != 120 for x in cells):
            fail("opt-endpoint-quality", f"{name} needs four bench cells with stats.n 120: run o1a-3")
    print("ok opt-endpoint-quality  auto 94/96 and 6/6 needles; fp8 0/96 and 0/6; 120 requests per cell")


def opt_endpoint_decision():
    b = _brief("shared-endpoint")
    if not (b / "report" / "decision.json").is_file():
        print("skip opt-endpoint-decision  no decision in the shared-endpoint brief yet")
        return
    d = load(b / "report" / "decision.json", "opt-endpoint-decision")
    validate("decision", d, "opt-endpoint-decision")
    if d["decision"] != "keep-baseline" or "nearest rank" not in d["percentile_rule"] or d["failure_example"]["reason"] != "not-json":
        fail("opt-endpoint-decision", "expected keep-baseline, percentile rule 'nearest rank' and a not-json failure example: fp8 broke every reply")
    code, out = qk("decide", "--module", "m13", "--brief", "shared-endpoint")
    if code != 0:
        fail("opt-endpoint-decision", f"qk decide --brief shared-endpoint exits {code}")
    print("ok opt-endpoint-decision  keep-baseline, consistent")


def opt_visual():
    b = _brief("visual-classifier")
    if not (b / "report" / "decision.json").is_file():
        print("skip opt-visual  no decision in the visual-classifier brief yet")
        return
    d = load(b / "report" / "decision.json", "opt-visual")
    validate("decision", d, "opt-visual")
    narrow = [c for c in d["checks"] if c["artifact"] == "cnn-int8-narrow.onnx" and d["thresholds"][c["threshold"]]["metric"] == "accuracy"]
    if not narrow or narrow[0]["status"] != "fail":
        fail("opt-visual", "cnn-int8-narrow.onnx should fail the accuracy rule (about 5 points lost)")
    ws = d["worst_slice"]
    if not ws or (isinstance(ws, dict) and "artifact" not in ws and not ws):
        fail("opt-visual", "worst_slice is missing")
    if d["failure_example"]["reason"] != "wrong-class":
        fail("opt-visual", "failure_example.reason should be wrong-class")
    code, out = qk("decide", "--module", "m13", "--brief", "visual-classifier")
    if code != 0:
        fail("opt-visual", f"qk decide --brief visual-classifier exits {code}")
    print("ok opt-visual  narrow fails accuracy, worst slice disclosed, wrong-class example")


def opt_peer():
    code, out = qk("decide", "--verify", str(SUPPLIED / "peer" / "submission-a"))
    if code != 1:
        fail("opt-peer", f"qk decide --verify on the practice submission should exit 1 (findings), got {code}")
    review = WORK / "report" / "review.md"
    if not review.is_file():
        print("skip opt-peer  m13/work/report/review.md does not exist yet; the practice submission has findings")
        return
    text = review.read_text()
    if "TODO" in text:
        fail("opt-peer", "review.md still has TODO")
    for h in ("Fair controls", "Task quality and slices", "Runtime evidence", "Reproducibility and decision"):
        m = re.search(rf"^## {re.escape(h)}\s*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
        if not m:
            fail("opt-peer", f"review.md has no '## {h}' heading")
        s = re.search(r"^Score:\s*(\d+)\s*/\s*25", m.group(1), flags=re.M)
        if not s or int(s.group(1)) > 25:
            fail("opt-peer", f"'{h}' needs 'Score: <0 to 25> / 25'")
        e = re.search(r"^Evidence:\s*(\S.*)$", m.group(1), flags=re.M)
        if not e:
            fail("opt-peer", f"'{h}' needs a non-empty 'Evidence:' line")
    print("ok opt-peer  verify output has findings; review.md complete")


CHECKS = {"setup": setup, "declared": declared, "granularity": granularity, "measured": measured, "compare": compare,
          "gates": gates, "colleague-break": colleague_break, "tamper": tamper, "decision": decision,
          "predictions": predictions, "work-complete": work_complete,
          "opt-endpoint-manifest": opt_endpoint_manifest, "opt-endpoint-quality": opt_endpoint_quality,
          "opt-endpoint-decision": opt_endpoint_decision, "opt-visual": opt_visual, "opt-peer": opt_peer}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CHECKS:
        print(f"usage: m13/verify.py <{'|'.join(CHECKS)}>", file=sys.stderr)
        sys.exit(2)
    CHECKS[sys.argv[1]](*sys.argv[2:])
