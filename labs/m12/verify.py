"""End-state checks for module 12 (the checks in checks.json and optional.checks.json call this; it is not a lab step).

Usage (from the labs folder):  uv run python m12/verify.py <name>

Each name prints one line starting with `ok <name>` when the relation holds, `skip <name>` when the optional part has
nothing to check yet, or `FAIL <name>: <reason>` (exit code 1).
The checks assert relations with margins well below every value measured: format errors in decibels on two fixed tensors
(deterministic numpy), counts read from files, the kinds of operators a runtime's own profile or log names. They never assert
a speed, a latency, an exact resident size, a buffer size or a repack layout name, the optimized node count of the ONNX
file, a CPU feature list, or any cell of the support matrix that rests on a document.
"""

import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

WORK = Path("m12/work")
SUPPLIED = Path("m12/supplied")
GPU = SUPPLIED / "traces" / "vllm-l4"
Q4_BYTES, CNN_BYTES = 397813280, 216610
FORMATS = ("int4", "nf4", "fp4-e2m1", "mxfp4", "mxfp4-roundup", "nvfp4", "int8", "fp8-e4m3", "fp8-e5m2", "mxfp8",
           "int8-tensor", "fp8-e4m3-tensor", "fp8-e5m2-tensor", "fp8-e4m3-noscale")
VERDICTS = ("runs-low-precision", "runs-fallback", "does-not-run", "unknown")


def fail(name, why):
    print(f"FAIL {name}: {why}")
    sys.exit(1)


def qk(*args):
    done = subprocess.run(["uv", "run", "qk", *args], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def records():
    path = WORK / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def sqnr(key, label, decoded=False):
    """The newest sqnr_db record of one format on one tensor (decoded=True: the row decoded from the checkpoint)."""
    found = None
    for r in records():
        if (r["metric"] == "sqnr_db" and r["evidence"] == "simulated" and r["artifact"]["precision"] == label
                and (r["slice"] or "").startswith(f"weight:{key}/") and ("decoded" in (r.get("note") or "")) == decoded):
            found = r["value"]
    return found


def audit(name):
    path = WORK / "audit" / name
    if not path.is_file():
        fail(name, f"{path} is missing; run the qk audit step for it")
    from quantkit.schemas import validate
    doc = json.loads(path.read_text())
    problems = validate("audit", doc)
    if problems:
        fail(name, f"{path.name} is not a valid audit file: {problems[0]}")
    return doc


def rows(doc, **match):
    return [r for r in doc["rows"] if all(r.get(k) == v if k != "item" else r["item"].startswith(v) for k, v in match.items())]


def safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


# ---- core ------------------------------------------------------------------------------------------------

def setup():
    gguf = WORK / "llm-q4_k_m.gguf"
    if not gguf.is_file() or gguf.stat().st_size != Q4_BYTES:
        fail("setup", f"{gguf} is missing or not {Q4_BYTES:,} bytes: delete it and run bash m12/setup.sh. A different size "
                      "means the file was converted from a folder with another name")
    cnn = SUPPLIED / "cnn-int8-narrow.onnx"
    if not cnn.is_file() or cnn.stat().st_size != CNN_BYTES:
        fail("setup", f"{cnn} is missing or not {CNN_BYTES:,} bytes: run bash m12/setup.sh")
    seven = Path("m7/supplied/cnn-int8-narrow.onnx")
    if seven.is_file() and hashlib.sha256(seven.read_bytes()).digest() != hashlib.sha256(cnn.read_bytes()).digest():
        fail("setup", "the INT8 file differs from the one module 7 built; run bash m12/setup.sh again")
    ckpt = WORK / "qwen2.5-0.5b-fp8-dynamic" / "model.safetensors"
    if not ckpt.is_file():
        fail("setup", f"{ckpt} is missing: run bash m12/setup.sh (it needs the llm-compressor environment)")
    header = safetensors_header(ckpt)
    count = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        kind = name.rsplit(".", 1)[-1]
        count[(kind, entry["dtype"])] = count.get((kind, entry["dtype"]), 0) + 1
    want = {("weight", "F8_E4M3"): 168, ("weight_scale", "BF16"): 168, ("weight", "BF16"): 50, ("bias", "BF16"): 72}
    for key, n in want.items():
        if count.get(key) != n:
            fail("setup", f"the FP8 checkpoint holds {count.get(key, 0)} {key[0]} tensors stored as {key[1]}, expected {n}: "
                          f"delete m12/work/qwen2.5-0.5b-fp8-dynamic and run bash m12/setup.sh")
    npz = SUPPLIED / "layer12.npz"
    if not npz.is_file():
        fail("setup", f"{npz} is missing: run bash m12/setup.sh")
    with np.load(npz) as f:
        for key, shape, std in (("q_proj", (896, 896), 0.02151), ("down_proj", (896, 4864), 0.01822)):
            if f[key].shape != shape or abs(float(f[key].std()) - std) > 1e-5:
                fail("setup", f"layer12.npz[{key}] has shape {f[key].shape} and std {float(f[key].std()):.5f}; delete the file and run bash m12/setup.sh")
    print("ok setup  the Q4_K_M file and the INT8 file have their pinned sizes; the FP8 checkpoint holds 168 F8_E4M3 weights, "
          "168 BF16 scales, 50 BF16 weights and 72 BF16 biases; layer12.npz holds both tensors")


def starter_written():
    """False while m12/starter/formats.py still raises NotImplementedError (the shipped state)."""
    return "raise NotImplementedError" not in Path("m12/starter/formats.py").read_text()


def grids():
    note = "your decoder"
    for impl, who in (("m12/solution/formats.py", "the reference file"), ("m12/starter/formats.py", "your m12/starter/formats.py")):
        code, out = qk("ref", "grid", "--impl", impl)
        if impl.startswith("m12/starter") and not starter_written():
            note = "your decoder is not written yet, so only the reference file was checked"
            continue
        if code != 0 or "agrees on 528 of 528 codes" not in out:
            last = next((l for l in reversed(out.splitlines()) if l.strip()), "")
            fail("grids", f"{who}: {last}. Exponent field 0 is subnormal: no leading 1, and the exponent is 1 - bias")
    print(f"ok grids  the reference decoder agrees with the kit on 528 of 528 codes; {note}" if "not written" in note
          else "ok grids  the reference decoder and yours agree with the kit on 528 of 528 codes")


def formats():
    for key in ("q_proj", "down_proj"):
        for label in FORMATS:
            if sqnr(key, label) is None:
                fail("formats", f"no sqnr_db record for {label} on {key}; run `qk ref formats m12/supplied/layer12.npz --key "
                                "q_proj down_proj --impl m12/starter/formats.py --decode m12/supplied/ckpt-l12-q_proj.npz --module m12`: "
                                "your scale rules must agree with the reference first")
    bits = {}
    for r in records():
        if r["metric"] == "bits_per_weight" and r["evidence"] == "simulated" and (r["slice"] or "").startswith("weight:q_proj/"):
            bits[r["artifact"]["precision"]] = r["value"]
    for label, want in (("int4", 4.5), ("nf4", 4.5), ("fp4-e2m1", 4.5), ("mxfp4", 4.25), ("mxfp8", 8.25), ("int8", 8.5),
                        ("fp8-e4m3", 8.5), ("fp8-e5m2", 8.5)):
        if bits.get(label) != want:
            fail("formats", f"bits per value of {label} is {bits.get(label)}, expected {want}")
    if not 4.5 < bits.get("nvfp4", 0) < 4.501:
        fail("formats", f"bits per value of nvfp4 is {bits.get('nvfp4')}: 4.5 plus the tensor scale shared by all values")
    for key in ("q_proj", "down_proj"):
        s = {label: sqnr(key, label) for label in FORMATS}
        if min(s["nf4"], s["nvfp4"]) - s["fp4-e2m1"] < 0.5:
            fail("formats", f"{key}: the lower of NF4 and NVFP4 should be at least 0.5 dB above FP4 with one fp32 scale per 64 values")
        if s["fp4-e2m1"] - max(s["int4"], s["mxfp4"]) < 0.3:
            fail("formats", f"{key}: FP4 should be at least 0.3 dB above the higher of INT4 and MXFP4")
    s = {label: sqnr("down_proj", label) for label in ("fp8-e4m3-tensor", "int8-tensor")}
    if s["fp8-e4m3-tensor"] - s["int8-tensor"] < 3:
        fail("formats", "down_proj: E4M3 with one scale per tensor should be at least 3 dB above INT8 with one scale per tensor")
    print("ok formats  14 formats on both tensors; bits per value exact; NF4 and NVFP4 at least 0.5 dB above FP4, FP4 at "
          "least 0.3 dB above INT4 and MXFP4; on down_proj per-tensor E4M3 at least 3 dB above per-tensor INT8")


def ckpt_decode():
    nv, mx = sqnr("q_proj", "nvfp4", decoded=True), sqnr("q_proj", "mxfp4", decoded=True)
    if nv is None or mx is None:
        fail("ckpt-decode", "no decoded checkpoint rows; run the Part B command with --decode m12/supplied/ckpt-l12-q_proj.npz")
    if abs(nv - 21.67) > 0.01 or abs(mx - 18.89) > 0.01:
        fail("ckpt-decode", f"decoded NVFP4 {nv:.2f} dB and MXFP4 {mx:.2f} dB, expected 21.67 and 18.89 (two E2M1 codes share a "
                            "byte, low nibble first; the NVFP4 value is code x block scale / global scale)")
    impl = "m12/starter/formats.py" if starter_written() else "m12/solution/formats.py"
    code, out = qk("ref", "formats", str(SUPPLIED / "layer12.npz"), "--key", "q_proj", "--impl", impl,
                   "--decode", str(SUPPLIED / "ckpt-l12-q_proj.npz"), "--module", "m12")
    if "your decode agrees" not in out:
        fail("ckpt-decode", "the decode of the checkpoint bytes does not print `your decode agrees`")
    print(f"ok ckpt-decode  decoded NVFP4 {nv:.2f} dB and MXFP4 {mx:.2f} dB from the checkpoint bytes; your decode agrees with the kit's")


def gguf_audit():
    doc = audit("llm-q4_k_m@cpu.json")
    want = {"Q4_K": "12", "Q5_0": "132", "Q6_K": "12", "Q8_0": "13", "F32": "121"}
    for kind, n in want.items():
        found = rows(doc, item=f"tensors stored as {kind}", **{"class": "stored"})
        if not found or found[0]["value"] != n:
            fail("gguf-audit", f"stored rows should show {n} tensors stored as {kind}")
    if not [r for r in doc["rows"] if r["class"] == "log" and r["item"].startswith("buffer ")]:
        fail("gguf-audit", "no `log` row from a model buffer line: run the Part C audit with llama-completion on PATH")
    for weights, acts in (("Q4_K", "Q8_K"), ("Q5_0", "Q8_0")):
        found = rows(doc, item=f"activations meeting {weights} weights", **{"class": "source-only"})
        if not found or found[0]["value"] != acts:
            fail("gguf-audit", f"a source-only row should pair {weights} weights with {acts} activations")
    for weights in ("Q4_K", "Q5_0", "Q6_K"):
        found = rows(doc, item=f"activations meeting {weights} weights")
        if found and found[0]["value"] == weights:
            fail("gguf-audit", f"the activations meeting {weights} weights should be a different type")
    if doc["suggested_verdict"] == "unknown":
        fail("gguf-audit", "the suggested verdict is unknown: the audit has no execution row")
    print(f"ok gguf-audit  stored counts Q4_K 12, Q5_0 132, Q6_K 12, Q8_0 13, F32 121; a buffer row from the log; the source-only "
          f"activation pairs; suggested verdict {doc['suggested_verdict']}")


def metal_trace():
    doc = audit("llm-q4_k_m@apple-m4-gpu.json")
    if doc["source"]["kind"] != "supplied-trace":
        fail("metal-trace", "the audit should come from the supplied trace: run `qk audit ... --device apple-m4-gpu --trace m12/supplied/traces/q4km-metal`")
    folder = SUPPLIED / "traces" / "q4km-metal"
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            fail("metal-trace", f"{name} in the supplied trace does not match SHA256SUMS")
    if not [r for r in doc["rows"] if r["class"] == "log" and "q4_K" in r["value"]]:
        fail("metal-trace", "no `log` row names a Metal kernel with q4_K")
    print("ok metal-trace  the supplied trace matches SHA256SUMS; a log row names a Metal kernel for q4_K")


def onnx_audit():
    doc = audit("cnn-int8-narrow@cpu.json")
    for op, n in (("DequantizeLinear", "16"), ("QuantizeLinear", "8"), ("Conv", "2"), ("MaxPool", "2"), ("Flatten", "1"), ("Gemm", "2")):
        found = rows(doc, item=f"operator {op}", **{"class": "stored"})
        if not found or found[0]["value"] != n:
            fail("onnx-audit", f"stored rows should show {n} {op} operators")
    if not [r for r in doc["rows"] if r["class"] == "profiler" and "QLinearConv" in r["item"]]:
        fail("onnx-audit", "the profile shows no QLinearConv: run the Part D audit at the default optimization level")
    providers = [r["value"] for r in doc["rows"] if r["item"].endswith(": providers")]
    if not providers or any(p != "CPUExecutionProvider" for p in providers):
        fail("onnx-audit", f"providers {providers}: the kit runs the CPU provider only")
    print("ok onnx-audit  stored QDQ operator counts as in the file; the profile shows QLinearConv; every node on CPUExecutionProvider")


def break_():
    audits = WORK / "audit"
    snapshot = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(audits.iterdir())} if audits.is_dir() else {}
    before = snapshot()
    code, out = qk("audit", "m12/fixtures/fp8-layer-direct.toml", "--device", "cpu", "--run", "--module", "m12")
    if code != 2:
        fail("break", f"a MatMul that reads float8 directly should be refused (exit 2), it exited {code}")
    if "onnxruntime refused:" not in out:
        fail("break", "the output has no line starting `onnxruntime refused:`")
    if before != snapshot():
        fail("break", "m12/work/audit changed: a refused file must leave it as it was")
    print("ok break  float8 MatMul: exit 2, an `onnxruntime refused:` line, m12/work/audit unchanged")


def fp8_layer():
    spec = Path("m12/starter/fp8-layer.toml")
    text = spec.read_text() if spec.is_file() else ""
    note = ""
    if re.search(r'^\s*layout\s*=\s*"direct"', text, re.M):
        # the shipped state is the broken file; the audit file below can only exist if a qdq spec was run
        note = '  (your m12/starter/fp8-layer.toml still says layout = "direct": change it to "qdq")'
    elif not re.search(r'^\s*layout\s*=\s*"qdq"', text, re.M):
        fail("fp8-layer", 'm12/starter/fp8-layer.toml should say layout = "qdq": change the line and run the audit again')
    doc = audit("fp8-layer@cpu.json")
    if not rows(doc, item="initializers stored as FLOAT8E4M3FN", **{"class": "stored"}):
        fail("fp8-layer", "no stored row for a FLOAT8E4M3FN initializer")
    profiled = {r["item"].split("executed ")[1] for r in doc["rows"] if r["class"] == "profiler" and "executed " in r["item"]}
    if not {"DequantizeLinear", "MatMul"} <= profiled:
        fail("fp8-layer", f"the profile should show DequantizeLinear and MatMul, it shows {sorted(profiled)}")
    if rows(doc, item="operators that read a float8 initializer directly")[0]["value"] != "none":
        fail("fp8-layer", "an operator reads the float8 initializer directly")
    if doc["suggested_verdict"] != "runs-fallback":
        fail("fp8-layer", f"suggested verdict {doc['suggested_verdict']}, expected runs-fallback")
    print("ok fp8-layer  one FLOAT8E4M3FN initializer, DequantizeLinear then MatMul in the profile, suggested verdict runs-fallback" + note)


def fp8_ckpt():
    doc = audit("qwen2.5-0.5b-fp8-dynamic@cpu.json")
    stored = rows(doc, item="weight stored as F8_E4M3", **{"class": "stored"})
    if not stored or stored[0]["value"] != "168":
        fail("fp8-ckpt", "the stored rows should show 168 weights stored as F8_E4M3")
    loaded = rows(doc, item="parameters after load: float8_e4m3fn")
    if not loaded or loaded[0]["value"] != "168":
        fail("fp8-ckpt", "after the load the trace should show 168 float8_e4m3fn parameters: run the Part E audit")
    if rows(doc, item="parameters after one forward pass: float8_e4m3fn"):
        fail("fp8-ckpt", "a float8 parameter is left after the forward pass")
    before = rows(doc, item="parameter bytes after load")
    after = rows(doc, item="parameter bytes after one forward pass")
    if not before or not after or not int(after[0]["value"]) > int(before[0]["value"]):
        fail("fp8-ckpt", "the parameters should take more bytes after the forward pass than after the load")
    if not [r for r in doc["rows"] if r["class"] == "profiler" and r["item"] in ("operator aten::mm", "operator aten::addmm")]:
        fail("fp8-ckpt", "the operator table has no aten::mm or aten::addmm")
    if doc["suggested_verdict"] != "runs-fallback":
        fail("fp8-ckpt", f"suggested verdict {doc['suggested_verdict']}, expected runs-fallback")
    print("ok fp8-ckpt  168 float8 weights stored and after the load; none after one forward pass; more bytes after than before; "
          "aten::mm and aten::addmm do the matrix work; suggested verdict runs-fallback")


def matrix():
    from quantkit.schemas import validate
    doc = json.loads((SUPPLIED / "support-matrix.json").read_text())
    problems = validate("matrix", doc)
    if problems:
        fail("matrix", f"support-matrix.json: {problems[0]}")
    code, out = qk("audit", "--matrix", "--module", "m12")
    if code != 0 or f"snapshot {doc['snapshot']}" not in out:
        fail("matrix", "`qk audit --matrix --module m12` should exit 0 and print the snapshot date")
    if "on your machine" not in out or not re.search(r"^  \S.* on cpu.*: runs-", out, re.M):
        fail("matrix", "the printout has none of your own audits: run the four audits of Parts C to E first")
    print(f"ok matrix  support-matrix.json is valid, snapshot {doc['snapshot']}; the printout adds rows from your own audits")


def audit_report():
    path = WORK / "report" / "audit.md"
    if not path.is_file():
        fail("audit-report", "report/audit.md is missing; run `qk audit --report --module m12`")
    text = path.read_text()
    for heading in ("## Dtype", "## Packing", "## Operators", "## Execution evidence", "## Verdict"):
        if heading not in text:
            fail("audit-report", f"the heading '{heading}' is missing")
    tables = text.split("## Verdict")[0]
    for line in tables.splitlines():
        if line.startswith("| ") and not line.startswith(("| artifact", "|---")):
            if not line.rstrip().rstrip("|").rstrip().endswith(("stored", "profiler", "log", "source-only")):
                fail("audit-report", f"a table row does not end with its evidence class: {line[:80]}")
    verdicts = {}
    for line in text.split("## Verdict")[1].splitlines():
        m = re.match(r"^- (.+?): ([A-Za-z-]+)", line.strip())
        if m:
            verdicts[m.group(1)] = m.group(2)
    if len(verdicts) < 5:
        fail("audit-report", f"{len(verdicts)} verdict lines found, 5 expected")
    for label, verdict in verdicts.items():
        if verdict == "TODO":
            fail("audit-report", f"the verdict of '{label}' is still TODO: replace it with one verdict and the row it rests on")
        if verdict not in VERDICTS:
            fail("audit-report", f"the verdict of '{label}' is '{verdict}', not one of {', '.join(VERDICTS)}")
    for label in ("fp8-layer.toml on cpu", "qwen2.5-0.5b-fp8-dynamic on cpu"):
        if verdicts.get(label) != "runs-fallback":
            fail("audit-report", f"'{label}' should be runs-fallback: its profile shows a wider type doing the arithmetic")
    print("ok audit-report  five headings, every table row ends with its evidence class, every verdict is one of the four; "
          "the FP8 layer and the FP8 checkpoint are runs-fallback")


def predictions(*steps):
    steps = steps or ("m12-grid", "m12-four-bits", "m12-widen")
    path = WORK / "predictions.jsonl"
    rows_ = [json.loads(l) for l in path.read_text().splitlines()] if path.is_file() else []
    seen = {r["step"]: r for r in rows_}
    for step in steps:
        if step not in seen or not seen[step].get("observed"):
            fail("predictions", f"{step} has no observed value; run `qk predict {step} --observed \"...\"`")
    print(f"ok predictions  {len(steps)} predictions with their observed values")


def work_complete():
    code, out = qk("check", "m12")
    if code != 0:
        first = next((l for l in out.splitlines() if l.startswith("FAIL")), out.strip().splitlines()[-1] if out.strip() else "no output")
        fail("work-complete", f"`qk check m12` exits {code}: {first}")
    print("ok work-complete  qk check m12 exits 0")


# ---- optional ----------------------------------------------------------------------------------------------

def _captured():
    return (GPU / "SHA256SUMS").is_file()


def _skip(name):
    print(f"skip {name}  {GPU} holds only NOT-CAPTURED.md: the GPU capture has not been made yet")


def opt_gpu_files():
    if not _captured():
        return _skip("opt-gpu-files")
    for line in (GPU / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        if hashlib.sha256((GPU / name).read_bytes()).hexdigest() != digest:
            fail("opt-gpu-files", f"{name} does not match SHA256SUMS")
    manifest = json.loads((GPU / "manifest.json").read_text())
    for key in ("gpu", "compute_capability", "driver", "cuda", "vllm", "torch"):
        if not manifest.get(key):
            fail("opt-gpu-files", f"manifest.json has no {key}")
    print("ok opt-gpu-files  every file matches SHA256SUMS; the manifest names the GPU, compute capability, driver, CUDA, vLLM and torch")


def opt_l4_fp8():
    if not _captured():
        return _skip("opt-l4-fp8")
    doc = audit("qwen2.5-0.5b-fp8-dynamic@nvidia-l4~fp8-course.json")
    if not [r for r in doc["rows"] if r["class"] == "log" and r["item"].startswith("backend for linear")]:
        fail("opt-l4-fp8", "the FP8 audit from the L4 trace has no `log` row from the Backends selected table for the linear layers")
    print(f"ok opt-l4-fp8  a `log` row names the linear backend; suggested verdict {doc['suggested_verdict']}")


def opt_l4_nvfp4():
    if not _captured():
        return _skip("opt-l4-nvfp4")
    default = audit("nvidia-qwen3-8b-nvfp4@nvidia-l4~nvfp4-default.json")
    if default["suggested_verdict"] != "runs-fallback" or not [r for r in default["rows"] if r.get("signal") == "fallback"]:
        fail("opt-l4-nvfp4", "the default run should carry the fallback warning and the verdict runs-fallback")
    marlin = audit("nvidia-qwen3-8b-nvfp4@nvidia-l4~nvfp4-strict-marlin.json")
    if marlin["suggested_verdict"] != "does-not-run":
        fail("opt-l4-nvfp4", "strict mode with the Marlin backend should be a startup failure (does-not-run)")
    print("ok opt-l4-nvfp4  default: fallback warning, runs-fallback; strict with Marlin: does-not-run")


def opt_g4_nvfp4():
    if not (SUPPLIED / "traces" / "vllm-g4").is_dir():
        return print("skip opt-g4-nvfp4  m12/supplied/traces/vllm-g4 does not exist: the Blackwell capture has not been made")
    audit("nvidia-qwen3-8b-nvfp4@nvidia-rtx-pro-6000~nvfp4-strict.json")
    print("ok opt-g4-nvfp4  the Blackwell audit file is valid")


def opt_qdq():
    doc = audit("cnn-int8-narrow@cpu.json")
    levels = {}
    for r in doc["rows"]:
        m = re.match(r"opt (\w+): executed (\w+)$", r["item"])
        if m:
            levels.setdefault(m.group(1), set()).add(m.group(2))
    if set(levels) != {"none", "basic", "all"}:
        fail("opt-qdq", f"the audit holds levels {sorted(levels)}: run it with --opt-level none basic all")
    if "DequantizeLinear" not in levels["none"] or "QLinearConv" in levels["none"]:
        fail("opt-qdq", "with optimizations off the profile should show DequantizeLinear and no QLinearConv")
    if "QLinearConv" not in levels["all"]:
        fail("opt-qdq", "with all optimizations the profile should show QLinearConv")
    import onnxruntime as ort
    sys.path.insert(0, str(Path.cwd()))
    from quantkit.audit.run import LEVELS, fixed_feeds
    outputs = {}
    for level in ("none", "basic", "all"):
        options = ort.SessionOptions()
        options.graph_optimization_level = LEVELS[level]
        session = ort.InferenceSession(str(SUPPLIED / "cnn-int8-narrow.onnx"), options, providers=["CPUExecutionProvider"])
        outputs[level] = session.run(None, fixed_feeds(session))[0]
    if len({int(np.argmax(o)) for o in outputs.values()}) != 1:
        fail("opt-qdq", "the argmax differs between optimization levels")
    gap = float(np.abs(outputs["none"] - outputs["all"]).max())
    if gap > 1e-6:
        fail("opt-qdq", f"the logits of none and all differ by {gap:.2e}, more than 1e-6")
    print(f"ok opt-qdq  none shows DequantizeLinear and no QLinearConv, all shows QLinearConv; the argmax is the same at three levels; "
          f"logits of none and all differ by at most {gap:.1e}")


def opt_latency():
    cells = [r for r in records() if r["metric"] == "latency_ms" and (r["stats"] or {}).get("n") == 200
             and isinstance((r["stats"] or {}).get("p95"), (int, float))]
    names = {(r["artifact"]["name"], r["artifact"]["precision"], r["slice"]) for r in cells}
    if len(names) < 3:
        fail("opt-latency", f"{len(names)} latency_ms records with n 200 and a numeric p95, 3 expected: run the three `qk measure latency` commands")
    print("ok opt-latency  three latency records with n 200 and a p95; no value or order is asserted")


def opt_batch_path():
    doc = audit("llm-q4_k_m@cpu.json")
    if not rows(doc, item="MUL_MAT nodes by backend, last graph", **{"class": "log"}):
        fail("opt-batch-path", "your audit has no placement row: run it with --prompt-tokens 200")
    folder = SUPPLIED / "traces" / "q4km-cpu-200tok"
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            fail("opt-batch-path", f"{name} in the supplied trace does not match SHA256SUMS")
    trace = audit("llm-q4_k_m@cpu~q4km-cpu-200tok.json")
    placement = rows(trace, item="MUL_MAT nodes by backend, last graph")[0]["value"]
    if placement.count(",") < 1:
        fail("opt-batch-path", f"the supplied trace should show nodes on two backends, it shows '{placement}'")
    print(f"ok opt-batch-path  your audit has a placement row; the supplied 200-token trace matches SHA256SUMS and shows two backends ({placement})")


CHECKS = {"setup": setup, "grids": grids, "formats": formats, "ckpt-decode": ckpt_decode, "gguf-audit": gguf_audit,
          "metal-trace": metal_trace, "onnx-audit": onnx_audit, "break": break_, "fp8-layer": fp8_layer, "fp8-ckpt": fp8_ckpt,
          "matrix": matrix, "audit-report": audit_report, "predictions": predictions, "work-complete": work_complete,
          "opt-gpu-files": opt_gpu_files, "opt-l4-fp8": opt_l4_fp8, "opt-l4-nvfp4": opt_l4_nvfp4, "opt-g4-nvfp4": opt_g4_nvfp4,
          "opt-qdq": opt_qdq, "opt-latency": opt_latency, "opt-batch-path": opt_batch_path}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CHECKS:
        print(f"usage: m12/verify.py <{'|'.join(CHECKS)}>", file=sys.stderr)
        sys.exit(2)
    CHECKS[sys.argv[1]](*sys.argv[2:])
