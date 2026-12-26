"""End-state checks for module 10 (the checks in checks.json and optional.checks.json call this; it is not a lab step).

Usage (from the labs folder):  uv run python m10/verify.py <name>

Each name prints one line starting with `ok <name>` when the relation holds, or `FAIL <name>: <reason>`.
The checks assert relations with margins below every value measured, never exact accuracies, never a timing and never
the order of arm A against arm B (it changes with the seed). Exact values: pinned versions, hashes, counts, exit codes.
"""

import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

WORK = Path("m10/work")
RUNS = WORK / "runs"
SEEDS = (1, 2, 3, 4, 5)


def fail(name, why):
    print(f"FAIL {name}: {why}")
    sys.exit(1)


def records():
    path = WORK / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def latest(metric, width=None):
    """{(precision, slice): record} newest first-wins for one metric."""
    out = {}
    for r in records():
        if r["metric"] != metric:
            continue
        if width is not None and (r["slice"] or "").split("/")[0] != f"width:{width}":
            continue
        out[(r["artifact"]["precision"], r["slice"], r["artifact"]["name"])] = r
    return out


def accuracy(name, width):
    """{arm: [values]} and {arm: evidence set} for one width."""
    values, evidence = {}, {}
    for (precision, _, _), r in latest("accuracy", width).items():
        arm = "float" if precision == "fp32" else "float-ft" if precision == "fp32-ft" else precision.split("-")[-1]
        values.setdefault(arm, []).append(r["value"])
        evidence.setdefault(arm, set()).add(r["evidence"])
    return values, evidence


def run_jsons(name, width):
    folder = RUNS / f"w{width}"
    wanted = ["float", "ptq"] + [f"{arm}-seed{s}" for arm in ("float-ft", "ftptq", "qat") for s in SEEDS]
    missing = [w for w in wanted if not (folder / w / "run.json").is_file()]
    if missing:
        fail(name, f"w{width} has no run for {', '.join(missing)}; run qk arms run --bits {width} --seeds 1,2,3,4,5")
    return {w: json.loads((folder / w / "run.json").read_text()) for w in wanted}


def setup():
    ready = json.loads(Path(".cache/torchao-0.18.0/.ready").read_text())
    versions = ready["versions"]
    if (versions.get("torch"), versions.get("torchao")) != ("2.16.0", "0.18.0"):                    # exact: pinned
        fail("setup", f"the torch environment has torch {versions.get('torch')} and torchao {versions.get('torchao')}; "
                      "delete .cache/torchao-0.18.0 and run bash m10/setup.sh again")
    with np.load("m10/supplied/cnn-fp32.npz") as found:
        names = sorted(k for k in found.files if k != "meta")
        count = sum(int(found[k].size) for k in names)
        meta = json.loads(str(found["meta"]))
    expected = sorted(f"{i}.{p}" for i in (0, 3, 7, 9) for p in ("weight", "bias"))
    if names != expected or count != 206922:                                                       # exact: the network
        fail("setup", f"cnn-fp32.npz holds {len(names)} arrays and {count} values, expected 8 arrays and 206,922")
    if not meta["onnx_sha256"].startswith("960ed66312f4"):                                          # exact: committed file
        fail("setup", f"cnn-fp32.npz was written from an ONNX file with sha256 {meta['onnx_sha256'][:12]}")
    print(f"ok setup  torch {versions['torch']}, torchao {versions['torchao']}; cnn-fp32.npz holds {count:,} values "
          f"from cnn-fp32.onnx {meta['onnx_sha256'][:12]}")


def torch_python():
    return str(Path(".cache/torchao-0.18.0/.venv/bin/python"))


def recipe():
    done = subprocess.run([torch_python(), "-I", "m10/verify_torch.py", "recipe"], capture_output=True, text=True)
    out = (done.stdout + done.stderr).strip().splitlines()
    if done.returncode != 0:
        fail("recipe", (out[-1] if out else "the solution recipe could not be prepared") +
             "; weight_config and activation_config return IntxFakeQuantizeConfig objects")
    print(out[-1])


def matched():
    runs = run_jsons("matched", 2)
    start = {r["start_weights_sha256"] for r in runs.values()}
    if len(start) != 1:
        fail("matched", "the arms do not share one start_weights_sha256")
    for seed in SEEDS:
        b, c, f = runs[f"ftptq-seed{seed}"], runs[f"qat-seed{seed}"], runs[f"float-ft-seed{seed}"]
        if not b["data_order_sha256"] == c["data_order_sha256"] == f["data_order_sha256"]:
            fail("matched", f"seed {seed}: the arms do not see the same batches in the same order")
        for r in (b, c, f):
            got = (r["updates"], r["examples"], r["batch"], r["lr"], r["optimizer"])
            if got != (469, 60000, 128, 1e-4, "adam"):                                              # exact: SETTINGS
                fail("matched", f"seed {seed}: {r['arm']} has {got}; SETTINGS are fixed: 469 updates, 60000 examples, "
                                "batch 128, lr 1e-4, adam")
    for name, r in runs.items():
        if r["arm"] in ("ptq", "ftptq", "qat") and r["state"] != "converted":
            fail("matched", f"{name} is {r['state']}, not converted")
    print("ok matched  one start-weights hash; B and C share batch order, 469 updates, 60,000 examples, batch 128, "
          "Adam 1e-4; every quantized arm is converted")


def three_arms_w2():
    run_jsons("three-arms-w2", 2)
    values, evidence = accuracy("three-arms-w2", 2)
    for arm in ("float", "float-ft", "ptq", "ftptq", "qat"):
        if len(values.get(arm, [])) != (1 if arm in ("float", "ptq") else 5):
            fail("three-arms-w2", f"accuracy records for {arm} at width 2: {len(values.get(arm, []))}; "
                                  "run qk measure quality --runs m10/work/runs/w2 --module m10")
    for arm in ("ptq", "ftptq", "qat"):
        if evidence[arm] != {"simulated"}:
            fail("three-arms-w2", f"{arm} records are {sorted(evidence[arm])}, expected simulated")
    for arm in ("float", "float-ft"):
        if evidence[arm] != {"measured"}:
            fail("three-arms-w2", f"{arm} records are {sorted(evidence[arm])}, expected measured")
    margin = min(values["qat"]) - max(values["ptq"] + values["ftptq"])
    if margin < 0.05:
        fail("three-arms-w2", f"the smallest C run is only {margin:.3f} above the largest A or B run (at least 0.05 "
                              "expected); compare qk compare --arms with the page")
    gap = abs(statistics.mean(values["qat"]) - values["float"][0])
    if gap > 0.01:
        fail("three-arms-w2", f"C's mean is {gap:.3f} from the float network (within 0.01 expected)")
    print(f"ok three-arms-w2  C minus max(A, B) is {margin:+.3f} (at least +0.05); C's mean is within {gap:.4f} of float")


def run_cli(*args):
    done = subprocess.run([sys.executable, "-m", "quantkit.cli", *args], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def break_check():
    target = RUNS / "w2" / "qat-seed1" / "run.json"
    if not target.is_file():
        fail("break", "no seed-1 run at width 2 to leave unchanged; run Part A first")
    before = hashlib.sha256(target.read_bytes()).hexdigest()
    code, out = run_cli("arms", "run", "--recipe", "m10/fixtures/recipe_kleidiai.py", "--bits", "2", "--seeds", "1",
                        "--module", "m10")
    if code != 2:                                                                                  # exact: contract code
        fail("break", f"qk arms run with the int4-only packing at 2 bits exited {code}, expected 2")
    if not any(line.startswith("convert failed:") for line in out.splitlines()):
        fail("break", "no line starting with 'convert failed:' in the output")
    if hashlib.sha256(target.read_bytes()).hexdigest() != before:
        fail("break", "the failed run changed an earlier run folder")
    print("ok break  exit 2, a 'convert failed:' line, and the earlier seed-1 run is unchanged")


def widths():
    for width in (3, 4):
        run_jsons("widths", width)
    v3, _ = accuracy("widths", 3)
    v4, _ = accuracy("widths", 4)
    for width, v in ((3, v3), (4, v4)):
        if any(len(v.get(arm, [])) != n for arm, n in (("float", 1), ("ptq", 1), ("ftptq", 5), ("qat", 5))):
            fail("widths", f"accuracy records for width {width} are incomplete; run qk measure quality --runs "
                           f"m10/work/runs/w{width} --module m10")
    c3, b3 = statistics.mean(v3["qat"]), statistics.mean(v3["ftptq"])
    if not c3 > b3:
        fail("widths", f"at 3 bits C's mean {c3:.4f} is not above B's mean {b3:.4f}")
    d4 = statistics.mean(v4["qat"]) - statistics.mean(v4["ftptq"])
    if not -0.01 < d4 < 0.01:
        fail("widths", f"at 4 bits C's mean minus B's mean is {d4:+.4f}, expected between -0.01 and +0.01")
    a4 = abs(v4["ptq"][0] - v4["float"][0])
    if a4 >= 0.01:
        fail("widths", f"at 4 bits A is {a4:.4f} from float, expected under 0.01")
    print(f"ok widths  3 bits: C mean above B mean by {c3 - b3:+.4f}; 4 bits: C minus B {d4:+.4f}, A within {a4:.4f} of float")


def speed():
    rows = latest("latency_ms")
    got = {p: r for (p, _, _), r in rows.items()}
    for precision in ("fp32", "w2a8-qat"):
        r = got.get(precision)
        if r is None:
            fail("speed", f"no latency_ms record for {precision}; run qk arms speed m10/work/runs/w2 --threads 1 --module m10")
        if r["evidence"] != "measured" or r["stats"]["n"] != 200:                                    # exact: protocol
            fail("speed", f"{precision}: evidence {r['evidence']}, n {r['stats']['n']}; expected measured and 200")
        if not re.search(r"threads \d+", r["note"] or ""):
            fail("speed", f"{precision}: the note does not name the thread count")
    state = json.loads((RUNS / "w2" / "qat-seed1" / "run.json").read_text())["state"]
    if state != "converted":
        fail("speed", f"the timed run is {state}, not converted")
    with tempfile.TemporaryDirectory() as tmp:                                                      # a prepared fixture
        folder = Path(tmp) / "w2"
        for name in ("float", "qat-seed1"):
            (folder / name).mkdir(parents=True)
            shutil.copy(RUNS / "w2" / name / "run.json", folder / name / "run.json")
        broken = json.loads((folder / "qat-seed1" / "run.json").read_text())
        broken["state"] = "prepared"
        (folder / "qat-seed1" / "run.json").write_text(json.dumps(broken))
        count = len(records())
        code, out = run_cli("arms", "speed", str(folder), "--threads", "1", "--module", "m10")
    if code != 2 or len(records()) != count:
        fail("speed", f"qk arms speed on a prepared run exited {code} and wrote {len(records()) - count} records; "
                      "expected exit 2 and none")
    print("ok speed  two measured latency records (n 200, thread count in the note); a prepared run is refused with exit 2")


def size():
    got = {p: r for (p, _, _), r in latest("file_bytes").items()}
    for precision in ("fp32", "w2a8-qat"):
        if precision not in got:
            fail("size", f"no file_bytes record for {precision}; run qk measure size on both model.pt files")
    if not got["w2a8-qat"]["value"] < got["fp32"]["value"]:
        fail("size", "the 2-bit file is not smaller than the float file")
    print(f"ok size  the converted 2-bit state dict is smaller than the float one "
          f"({got['w2a8-qat']['value']:,.0f} against {got['fp32']['value']:,.0f} bytes)")


def predictions(*steps):
    path = WORK / "predictions.jsonl"
    found = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            found[r["step"]] = r
    for step in steps:
        if step not in found or not found[step]["observed"]:
            fail("predictions", f"no observed value for {step}; run qk predict {step} --observed \"...\"")
    print(f"ok predictions  {', '.join(steps)} each have an observed value")


HEADINGS = ["Question", "Arms and settings", "Results", "The control", "Speed and size", "Recommendation"]


def sections(text):
    out, current = {}, None
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
        if m:
            current = m.group(1).lower()
            out[current] = ""
        elif current:
            out[current] += line.strip()
    return out


def comparison_note():
    path = WORK / "report" / "comparison.json"
    if not path.is_file():
        fail("comparison-note", "report/comparison.json is missing; run qk compare --arms m10/work/runs --module m10")
    rows = json.loads(path.read_text())["rows"]
    if len(rows) != 15:
        fail("comparison-note", f"comparison.json has {len(rows)} rows, expected 15 (three widths, five arms)")
    for r in rows:
        if not all(k in r["stats"] for k in ("n", "mean", "min", "max")):
            fail("comparison-note", "a row has no n, mean, min and max")
        if r["arm"] in ("ptq", "ftptq", "qat") and r["evidence"] != "simulated":
            fail("comparison-note", f"width {r['width']} {r['arm']} is {r['evidence']}, expected simulated")
    note = WORK / "report" / "qat-note.md"
    if not note.is_file():
        fail("comparison-note", "report/qat-note.md is missing; write it from the template on the page")
    found = sections(note.read_text())
    for heading in HEADINGS:
        if heading.lower() not in found:
            fail("comparison-note", f"qat-note.md has no '## {heading}' heading")
    if not found["recommendation"]:
        fail("comparison-note", "nothing is written under '## Recommendation'")
    print("ok comparison-note  15 comparison rows, quantized ones simulated; qat-note.md has its six headings and a recommendation")


def opt_nf4():
    mod = _load("solution_nf4", "m10/solution/nf4.py")
    from quantkit.ref import nf4
    book = np.asarray(mod.codebook(), dtype=np.float64)
    diff = float(np.abs(book - nf4.PAPER).max())
    if diff > 1e-6 or ((book < 0).sum(), (book == 0).sum(), (book > 0).sum()) != (7, 1, 8):
        fail("opt-nf4", f"the solution codebook differs from the paper's list by {diff:.2e} or has the wrong counts")
    got = {(p, r["metric"]): r for (p, s, _), r in latest("weight_mse").items() if s == "block:64"}
    got.update({(p, r["metric"]): r for (p, s, _), r in latest("sqnr_db").items() if s == "block:64"})
    for key in (("nf4", "weight_mse"), ("int4", "weight_mse"), ("nf4", "sqnr_db"), ("int4", "sqnr_db")):
        if key not in got:
            fail("opt-nf4", f"no {key[1]} record for {key[0]} (slice block:64); run qk ref nf4 m10/supplied/q_proj-l12.npz "
                            "--impl m10/starter/nf4.py --module m10")
    if not got[("nf4", "sqnr_db")]["value"] > got[("int4", "sqnr_db")]["value"]:
        fail("opt-nf4", "NF4's SQNR is not above the integer grid's")
    print(f"ok opt-nf4  codebook within {diff:.1e} of the paper's list; NF4 SQNR "
          f"{got[('nf4', 'sqnr_db')]['value']:.2f} dB above the integer grid's {got[('int4', 'sqnr_db')]['value']:.2f} dB")


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def opt_nf4_bnb():
    path = Path("m10/work/nf4-bnb.npz")
    if not path.is_file():
        fail("opt-nf4-bnb", "m10/work/nf4-bnb.npz is missing; run m10/nf4_bnb.py in the QLoRA environment")
    from quantkit.ref import nf4
    with np.load("m10/supplied/q_proj-l12.npz") as found:
        w = found["W"].astype(np.float32)
    with np.load(path) as found:
        single, double = found["nf4"], found["nf4_double"]
        facts = json.loads(str(found["meta"]))
    mine = nf4.mse(w, nf4.quantize_nf4(w, nf4.codebook()))
    theirs = nf4.mse(w, single)
    if abs(theirs - mine) / mine > 0.01:
        fail("opt-nf4-bnb", f"bitsandbytes NF4 MSE {theirs:.4e} is not within 1% of the NumPy value {mine:.4e}")
    if not nf4.mse(w, double) > theirs:
        fail("opt-nf4-bnb", "double quantization does not give a larger error than single quantization")
    if facts.get("second_level_dtype") != "uint8" or facts.get("second_level_blocksize") != 256:
        fail("opt-nf4-bnb", f"second-level constants are {facts.get('second_level_dtype')} in blocks of "
                            f"{facts.get('second_level_blocksize')}, expected uint8 in blocks of 256")
    print(f"ok opt-nf4-bnb  bitsandbytes NF4 MSE {theirs:.4e} matches NumPy's {mine:.4e}; double quantization "
          f"{nf4.mse(w, double):.4e}; constants are uint8 in blocks of 256")


def opt_adapter_count():
    done = subprocess.run([".cache/qlora-0.51.0/.venv/bin/python", "-I", "m10/adapter_count.py", "--rank", "8", "16"],
                          capture_output=True, text=True)
    out = done.stdout
    for want in ("rank  8, all 7 linear types in 24 layers: 4,399,104", "rank 16, all 7 linear types in 24 layers: 8,798,208",
                 "every B matrix starts at zero: yes"):
        if want not in out:
            fail("opt-adapter-count", f"'{want}' is not in the output of m10/adapter_count.py")
    print("ok opt-adapter-count  rank 8 trains 4,399,104 parameters and rank 16 trains 8,798,208; every B matrix is zero")


TRACE = Path("m10/supplied/traces/qlora-cpu")


def opt_merge_trace():
    manifest = hashlib.sha256((TRACE / "manifest.json").read_bytes()).hexdigest()
    rows = [json.loads(l) for l in (TRACE / "results.jsonl").read_text().splitlines()]
    if any(r["manifest_sha256"] != manifest for r in rows):
        fail("opt-merge-trace", "the trace's records do not match the sha256 of its manifest.json")
    path = WORK / "report" / "comparison-supplied.json"
    if not path.is_file():
        fail("opt-merge-trace", "report/comparison-supplied.json is missing; run qk compare --records "
                                "m10/supplied/traces/qlora-cpu/results.jsonl --module m10")
    doc = json.loads(path.read_text())
    if not doc["rows"] or {r["metric"] for r in doc["rows"]} != {"loss"} or \
            {r["evidence"] for r in doc["rows"]} != {"supplied-trace"}:
        fail("opt-merge-trace", "comparison-supplied.json must hold loss rows with evidence supplied-trace")
    print(f"ok opt-merge-trace  {len(doc['rows'])} loss rows, all supplied-trace, matching their manifest")


GPU_TRACE = Path("m10/supplied/traces/qlora-l4")


def opt_gpu_trace():
    if not (GPU_TRACE / "SHA256SUMS").is_file():
        return print(f"skip opt-gpu-trace  {GPU_TRACE} holds no capture yet (NOT-CAPTURED.md or no folder)")
    for line in (GPU_TRACE / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        target = GPU_TRACE / name
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            fail("opt-gpu-trace", f"{name} does not match SHA256SUMS")
    manifest = hashlib.sha256((GPU_TRACE / "manifest.json").read_bytes()).hexdigest()
    rows = [json.loads(l) for l in (GPU_TRACE / "results.jsonl").read_text().splitlines() if l.strip()]
    if not rows or any(r["manifest_sha256"] != manifest for r in rows):
        fail("opt-gpu-trace", "the trace's records do not match the sha256 of its manifest.json")
    path = WORK / "report" / "comparison-supplied-l4.json"
    if not path.is_file():
        fail("opt-gpu-trace", "report/comparison-supplied-l4.json is missing; run qk compare --records "
                              "m10/supplied/traces/qlora-l4/results.jsonl --module m10 --comparison-name comparison-supplied-l4.json")
    doc = json.loads(path.read_text())
    if {"loss", "exact_field"} - {r["metric"] for r in doc["rows"]} or {r["evidence"] for r in doc["rows"]} != {"supplied-trace"}:
        fail("opt-gpu-trace", "comparison-supplied-l4.json must hold loss and exact_field rows, all with evidence supplied-trace")
    print(f"ok opt-gpu-trace  every file matches SHA256SUMS; {len(doc['rows'])} supplied-trace rows (loss and exact_field) "
          "match the manifest")


def opt_merge_toy():
    rows = [r for r in records() if r["metric"] == "weight_mse" and (r["slice"] or "").startswith("delta:")]
    def distance(ratio, how):
        pick = lambda p: [r for r in rows if r["slice"] == f"delta:{ratio}" and r["artifact"]["precision"] == p]
        if not pick("update") or not pick(how):
            fail("opt-merge-toy", f"no records for ratio {ratio}; run qk ref merge m10/supplied/q_proj-l12.npz "
                                  "--delta-ratio 0.018 0.1 1 --module m10")
        return pick(how)[-1]["value"] / pick("update")[-1]["value"]
    for ratio in ("0.018", "0.1", "1"):
        if distance(ratio, "nf4-merge-float") != 0.0:
            fail("opt-merge-toy", f"the float merge at ratio {ratio} is not exact")
    small, large = distance("0.018", "nf4-merge-requantized"), distance("1", "nf4-merge-requantized")
    if not small > large:
        fail("opt-merge-toy", f"the requantized merge is as close to the exact sum at 0.018 ({small:.2f}) as at 1 ({large:.2f})")
    print(f"ok opt-merge-toy  float merge exact; requantized merge is {small:.2f} update-sizes from the exact sum at "
          f"0.018 and {large:.2f} at 1")


def opt_checkpoint():
    note = WORK / "report" / "qat-note.md"
    found = sections(note.read_text()) if note.is_file() else {}
    if not found.get("which experiment first"):
        fail("opt-checkpoint", "qat-note.md has no non-empty '## Which experiment first' section")
    print("ok opt-checkpoint  qat-note.md has a 'Which experiment first' section")


CHECKS = {"setup": setup, "recipe": recipe, "matched": matched, "three-arms-w2": three_arms_w2, "break": break_check,
          "widths": widths, "speed": speed, "size": size, "predictions": predictions,
          "comparison-note": comparison_note, "opt-nf4": opt_nf4, "opt-nf4-bnb": opt_nf4_bnb,
          "opt-adapter-count": opt_adapter_count, "opt-merge-trace": opt_merge_trace, "opt-gpu-trace": opt_gpu_trace,
          "opt-merge-toy": opt_merge_toy,
          "opt-checkpoint": opt_checkpoint}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CHECKS:
        print(f"usage: verify.py <{'|'.join(CHECKS)}>")
        sys.exit(2)
    CHECKS[sys.argv[1]](*sys.argv[2:])
