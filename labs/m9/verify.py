"""End-state checks for module 9 (the checks in checks.json and optional.checks.json call this; it is not a lab step).

Usage (from the labs folder):  uv run python m9/verify.py <name>

Each name prints one line starting with `ok <name>` when the relation holds, or `FAIL <name>: <reason>`.
The checks assert relations and ranges, not one machine's digits; the few exact values are marked `exact`.
No time or speed value is asserted anywhere.
"""

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

WORK = Path("m9/work")
LAYER = "layer12.q_proj"
DOWN = "layer12.down_proj"
INVOICE, WIKI = "output:tuning-invoice", "output:tuning-wiki"


def fail(name, why):
    print(f"FAIL {name}: {why}")
    sys.exit(1)


def latest():
    """The newest record for each (artifact name, precision, metric, slice)."""
    path = WORK / "results.jsonl"
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        out[(r["artifact"]["name"], r["artifact"]["precision"], r["metric"], r["slice"])] = r
    return out


def get(name, res, precision, metric, slice_=None, layer=LAYER):
    r = res.get((layer, precision, metric, slice_))
    if r is None:
        fail(name, f"no {metric} record for {precision}" + (f" ({slice_})" if slice_ else "") + f" on {layer}")
    return r


def load(path):
    spec = importlib.util.spec_from_file_location("learner_methods", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup():
    from quantkit.pins import load_pins
    labs = Path(".")
    model = labs / ".cache/models/qwen2.5-0.5b-instruct/model.safetensors"
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    if not sha.startswith("fdf756fa"):                                           # exact: a pinned download
        fail("setup", f"model.safetensors sha256 starts {sha[:8]}, expected fdf756fa")
    text = labs / ".cache/text/wiki.train.raw"
    want = load_pins(labs)["datasets"]["wikitext-2-train"]["files"]["wiki.train.raw"]
    if not text.is_file() or hashlib.sha256(text.read_bytes()).hexdigest() != want:    # exact: a pinned download
        fail("setup", "wiki.train.raw is missing or does not match its sha256 in pins.json")
    with np.load("m9/supplied/layer-acts.npz") as a:
        if a["W"].shape != (896, 896):                                           # exact: the model's dimensions
            fail("setup", f"W is {a['W'].shape}, expected (896, 896)")
        for key in ("x_invoice", "x_wiki", "x_tuning_invoice", "x_tuning_wiki"):
            n, d = a[key].shape
            if d != 896 or not 1000 <= n <= 4096:
                fail("setup", f"{key} is {a[key].shape}: expected 896 columns and 1,000 to 4,096 rows")
    print("ok setup  checkpoint and text match their pins; layer-acts.npz holds W 896 x 896 and four input sets")


def two_input():
    from quantkit.ref import methods
    mod = load("m9/solution/methods.py")
    x, w = methods.two_input()
    rtn = np.round(w)
    gptq = mod.gptq(w, x, group_size=2, damp=0.0, step=1.0)
    if rtn.tolist() != [[0.0, 0.0]] or gptq.tolist() != [[0.0, 1.0]]:             # exact: integer results
        fail("two-input", f"RTN gave {rtn.tolist()} and GPTQ {gptq.tolist()}, expected [[0, 0]] and [[0, 1]]")
    m_rtn, m_gptq = methods.output_mse(w, rtn, x), methods.output_mse(w, gptq, x)
    variance = float(np.var(x @ w[0]))
    if not m_gptq < m_rtn / 5:
        fail("two-input", f"GPTQ output MSE {m_gptq:.4f} is not below one fifth of RTN's {m_rtn:.4f}")
    if abs(m_rtn - variance) / variance > 0.01:
        fail("two-input", f"RTN output MSE {m_rtn:.4f} is not within 1% of the output variance {variance:.4f}")
    print(f"ok two-input  RTN {rtn[0].tolist()}, GPTQ {gptq[0].tolist()}; output MSE {m_gptq:.4f} against {m_rtn:.4f}")


def methods_invoice():
    n, res = "methods-invoice", latest()
    for p in ("w4-rtn", "w4-gptq", "w4-awq"):
        for slice_ in ("fit:invoice", f"fit:invoice/{INVOICE}", f"fit:invoice/{WIKI}"):
            r = get(n, res, p, "weight_mse" if slice_ == "fit:invoice" else "sqnr_db", slice_)
            if r["evidence"] != "simulated":
                fail(n, f"{p} {slice_} has evidence {r['evidence']}, expected simulated")
    v = lambda p, m, s: get(n, res, p, m, s)["value"]
    if not v("w4-gptq", "weight_mse", "fit:invoice") > v("w4-rtn", "weight_mse", "fit:invoice"):
        fail(n, "GPTQ's weight error is not larger than RTN's")
    gain = v("w4-gptq", "sqnr_db", f"fit:invoice/{INVOICE}") - v("w4-rtn", "sqnr_db", f"fit:invoice/{INVOICE}")
    if gain < 5:
        fail(n, f"GPTQ is only {gain:.2f} dB above RTN on held-out invoice prompts (at least 5 expected)")
    if not v("w4-gptq", "sqnr_db", f"fit:invoice/{WIKI}") < v("w4-rtn", "sqnr_db", f"fit:invoice/{WIKI}"):
        fail(n, "GPTQ fitted on invoice text is not below RTN on held-out wiki text")
    awq = v("w4-awq", "sqnr_db", f"fit:invoice/{INVOICE}") - v("w4-rtn", "sqnr_db", f"fit:invoice/{INVOICE}")
    if awq < -0.5:
        fail(n, f"AWQ is {-awq:.2f} dB below RTN on held-out invoice prompts (at most 0.5 expected)")
    rtn = v("w4-rtn", "sqnr_db", f"fit:invoice/{INVOICE}")
    if not 17 <= rtn <= 23:
        fail(n, f"RTN's held-out invoice SQNR is {rtn:.2f} dB, outside 17 to 23")
    print(f"ok methods-invoice  GPTQ {gain:+.2f} dB over RTN on held-out invoice prompts, weight error larger; "
          f"below RTN on wiki; AWQ {awq:+.2f} dB; RTN {rtn:.2f} dB")


def float_check():
    n = "float-check"
    from quantkit.ref import methods
    rng = np.random.default_rng(3)
    w = rng.normal(size=(8, 64)); x = rng.normal(size=(100, 64)) * np.where(np.arange(64) % 9 == 0, 20, 1)
    s = methods.awq_scales(x, 0.5)
    _, rel = methods.equivalence(w, x, s, load("m9/solution/methods.py").apply_scale)
    if not rel < 1e-9:
        fail(n, f"the solution's apply_scale gives a relative difference of {rel:.1e}, expected below 1e-9")
    before = sum(1 for k in latest() if k[1] == "w4-awq")
    run = subprocess.run(["uv", "run", "qk", "ref", "methods", "m9/supplied/layer-acts.npz", "--fit", "invoice",
                          "--methods", "awq", "--impl", "m9/fixtures/apply_scale_broken.py", "--module", "m9"],
                         capture_output=True, text=True)
    if run.returncode != 1:                                                       # exact: the contract's exit code
        fail(n, f"the broken scaling exited {run.returncode}, expected 1")
    if "float check failed" not in run.stdout:
        fail(n, "the broken scaling did not print 'float check failed'")
    if sum(1 for k in latest() if k[1] == "w4-awq") != before:
        fail(n, "the broken scaling wrote an AWQ record")
    print(f"ok float-check  correct scaling {rel:.1e}; the broken fixture exits 1 with 'float check failed' and writes nothing")


def methods_wiki():
    n, res = "methods-wiki", latest()
    for p in ("w4-rtn", "w4-gptq", "w4-awq"):
        get(n, res, p, "weight_mse", "fit:wiki")
        for t in (INVOICE, WIKI):
            get(n, res, p, "sqnr_db", f"fit:wiki/{t}")
    v = lambda p, s, m="sqnr_db": get(n, res, p, m, s)["value"]
    drop = v("w4-gptq", f"fit:invoice/{INVOICE}") - v("w4-gptq", f"fit:wiki/{INVOICE}")
    if drop < 5:
        fail(n, f"GPTQ fitted on wiki text is only {drop:.2f} dB below the invoice-fitted one (at least 5 expected)")
    for tail in (INVOICE, WIKI):                       # exact: RTN reads no activations
        if v("w4-rtn", f"fit:invoice/{tail}") != v("w4-rtn", f"fit:wiki/{tail}"):
            fail(n, f"RTN's {tail} record differs between the two fits")
    if v("w4-rtn", "fit:invoice", "weight_mse") != v("w4-rtn", "fit:wiki", "weight_mse"):
        fail(n, "RTN's weight error differs between the two fits")
    print(f"ok methods-wiki  GPTQ fitted on wiki text is {drop:.2f} dB below the invoice-fitted one on invoice prompts; RTN identical")


def ratio_of(record):
    return float(re.search(r"activation ratio ([0-9.]+)", record["note"]).group(1))


def smooth():
    n, res = "smooth", latest()
    base = get(n, res, "w8a8", "sqnr_db", None)
    sm = get(n, res, "w8a8-smooth", "sqnr_db", "alpha:0.5")
    if not sm["value"] > base["value"]:
        fail(n, f"smoothed SQNR {sm['value']:.2f} is not above the unsmoothed {base['value']:.2f}")
    if not ratio_of(sm) < ratio_of(base) / 2:
        fail(n, f"activation ratio {ratio_of(sm)} is not below half of {ratio_of(base)}")
    print(f"ok smooth  W8A8 {base['value']:.2f} to {sm['value']:.2f} dB; activation ratio {ratio_of(base)} to {ratio_of(sm)}")


def comparison_note():
    n = "comparison-note"
    run = subprocess.run(["uv", "run", "qk", "compare", "--layer", LAYER, "--module", "m9"],
                         capture_output=True, text=True)
    if run.returncode != 0:
        fail(n, f"qk compare --layer exited {run.returncode}: {run.stderr.strip()}")
    rows = json.loads((WORK / "report/comparison.json").read_text())["rows"]
    pairs = {(r["precision"], r["fit"]) for r in rows}
    want = {(p, f"fit:{f}") for p in ("w4-rtn", "w4-gptq", "w4-awq") for f in ("invoice", "wiki")}
    if want - pairs or {r["evidence"] for r in rows} != {"simulated"}:
        fail(n, "comparison.json does not hold three methods x two fits, all simulated")
    note = (WORK / "report/method-note.md").read_text()
    sections = {}
    current = None
    for line in note.splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
        if m:
            current = m.group(1).lower()
            sections[current] = ""
        elif current:
            sections[current] += line.strip()
    for h in ("question", "layer and data", "results", "calibration", "recommendation"):
        if h not in sections:
            fail(n, f"method-note.md has no heading '{h}'")
    if not sections["recommendation"]:
        fail(n, "nothing is written under Recommendation")
    print("ok comparison-note  six rows per output slice, all simulated; method-note.md has five headings and a recommendation")


def predictions(*steps):
    done = {}
    path = WORK / "predictions.jsonl"
    for line in path.read_text().splitlines() if path.is_file() else []:
        r = json.loads(line)
        done[r["step"]] = r
    for step in steps:
        if not (done.get(step) or {}).get("observed"):
            fail("predictions", f"{step} has no observed value")
    print("ok predictions  " + ", ".join(steps))


# ---- optional sections ---------------------------------------------------------------------------------------------

def opt_smooth_sweep():
    n, res = "opt-smooth-sweep", latest()
    for layer in (LAYER, DOWN):
        base = get(n, res, "w8a8", "sqnr_db", None, layer)
        ratios, values = [ratio_of(base)], []
        for a in ("0.3", "0.5", "0.7", "0.8"):
            r = get(n, res, "w8a8-smooth", "sqnr_db", f"alpha:{a}", layer)
            ratios.append(ratio_of(r))
            values.append(r["value"])
        if any(b >= a for a, b in zip(ratios, ratios[1:])):
            fail(n, f"{layer}: the activation ratio does not fall at every step: {ratios}")
        if max(values) <= base["value"]:
            fail(n, f"{layer}: no alpha beats no smoothing")
    predictions("m9-smooth-alpha")
    print("ok opt-smooth-sweep  ratio falls at every alpha on both layers; some alpha beats no smoothing on each")


def opt_whole_model():
    n, res = "opt-whole-model", latest()
    if not (WORK / "gptq-inv32").is_dir():
        fail(n, "m9/work/gptq-inv32 does not exist")
    size = res.get(("gptq-inv32", "w4-gptq", "file_bytes", None))
    q4 = res.get(("llm-q4_k_m.gguf", "q4_k_m", "file_bytes", None))
    if size is None or q4 is None or not size["value"] > q4["value"]:
        fail(n, "the GPTQ checkpoint is not recorded as larger than the Q4_K_M file")
    gptq = res.get(("llm-gptq-inv32.gguf", "w4-gptq", "exact_field", None))
    base = res.get(("llm-q4_k_m.gguf", "q4_k_m", "exact_field", None))
    if gptq is None or base is None:
        fail(n, "exact_field records for the GPTQ file and the Q4_K_M file are missing")
    if not 0.80 <= gptq["value"] <= 1.0:
        fail(n, f"GPTQ scores {gptq['value']:.4f}, outside 0.80 to 1.0")
    if not 0.85 <= base["value"] <= 0.97:
        fail(n, f"Q4_K_M scores {base['value']:.4f}, outside 0.85 to 0.97")
    manifest = json.loads((WORK / "manifest.json").read_text())
    if manifest["device"]["class"] != "cpu":
        fail(n, "the manifest's device class is not cpu")
    predictions("m9-whole-vs-q4")
    print(f"ok opt-whole-model  GPTQ {gptq['value']:.4f}, Q4_K_M {base['value']:.4f}; checkpoint larger than the GGUF file")


GPU_RESULTS = Path("m9/supplied/gpu")
GPU_MANIFEST_KEYS = ("gpu", "driver", "cuda", "torch", "llm_compressor")


def opt_gpu_results():
    if not (GPU_RESULTS / "SHA256SUMS").is_file():
        return print(f"skip opt-gpu-results  {GPU_RESULTS} is not there: copy m9/supplied/gpu again from the labs repository")
    for line in (GPU_RESULTS / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        target = GPU_RESULTS / name
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            fail("opt-gpu-results", f"{name} does not match SHA256SUMS")
    manifest = json.loads((GPU_RESULTS / "manifest.json").read_text())
    for key in GPU_MANIFEST_KEYS:
        if not manifest.get(key):
            fail("opt-gpu-results", f"manifest.json has no {key}")
    path = WORK / "report" / "comparison-supplied.json"
    if not path.is_file():
        fail("opt-gpu-results", "report/comparison-supplied.json is missing; run qk compare --records "
                                "m9/supplied/gpu/results.jsonl --module m9")
    rows = json.loads(path.read_text())["rows"]
    if {r["evidence"] for r in rows} != {"supplied-trace"}:
        fail("opt-gpu-results", "comparison-supplied.json must hold only evidence supplied-trace")
    for prefix in ("rtn", "gptq-", "awq-"):
        if not any(r["artifact"].startswith(prefix) for r in rows):
            fail("opt-gpu-results", f"no row for a run named {prefix}*")
    print(f"ok opt-gpu-results  every file matches SHA256SUMS; the manifest names the GPU, driver, CUDA, torch and "
          f"llm-compressor; {len(rows)} supplied-trace rows cover rtn, gptq and awq")


CHECKS = {"setup": setup, "two-input": two_input, "methods-invoice": methods_invoice, "float-check": float_check,
          "methods-wiki": methods_wiki, "smooth": smooth, "comparison-note": comparison_note,
          "opt-smooth-sweep": opt_smooth_sweep, "opt-whole-model": opt_whole_model,
          "opt-gpu-results": opt_gpu_results}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name == "predictions":
        predictions(*sys.argv[2:])
    elif name in CHECKS:
        CHECKS[name]()
    else:
        sys.exit(f"usage: verify.py <{'|'.join(['predictions', *CHECKS])}>")
