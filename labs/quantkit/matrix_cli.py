"""`qk audit --report` and `qk audit --matrix`."""

import json
import platform
import re
import subprocess
from datetime import date
from pathlib import Path

from quantkit.audit import VERDICTS
from quantkit.audit_cli import audit_dir, label_of
from quantkit.measure.llama import scrubbed_env
from quantkit.pins import KitError
from quantkit.schemas import validate

MATRIX_STALE_DAYS = 180
HEADINGS = (("dtype", "Dtype"), ("packing", "Packing"), ("operators", "Operators"), ("execution", "Execution evidence"))
VERDICT_LINE = re.compile(r"^- (?P<label>.+?): (?P<rest>.*)$")


def load_audits(root, module):
    folder = audit_dir(root, module)
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    audits = []
    for path in files:
        audit = json.loads(path.read_text())
        if audit.get("schema") == "audit/1":
            audits.append((path, audit))
    if not audits:
        raise KitError(f"no audit files in {module}/work/audit: run `qk audit ... --module {module}` first")
    return audits


def _cell(text):
    return str(text).replace("|", "/").replace("\n", " ")


def _table(rows, label_of_row):
    lines = ["| artifact on device | item | value | source | class |", "|---|---|---|---|---|"]
    for audit, r in rows:
        lines.append(f"| {_cell(label_of_row(audit))} | {_cell(r['item'])} | {_cell(r['value'])} | {_cell(r['source'])} | {r['class']} |")
    return lines


def existing_verdicts(path):
    """{label: the learner's line after the colon} for every Verdict line that is no longer TODO."""
    path = Path(path)
    if not path.is_file() or "## Verdict" not in path.read_text():
        return {}
    kept = {}
    for line in path.read_text().split("## Verdict", 1)[1].splitlines():
        m = VERDICT_LINE.match(line.strip())
        if m and not m.group("rest").lstrip().startswith("TODO"):
            kept[m.group("label")] = m.group("rest")
    return kept


def build_report(audits, kept):
    out = ["# Audit", "",
           "One audit per artifact and device. Every row ends with the class of its evidence: `stored` (read from the "
           "file), `profiler` (the runtime's own profile), `log` (the runtime's own log) or `source-only` (a statement "
           "in code or documentation that no run here showed).", ""]
    for section, title in HEADINGS:
        out += [f"## {title}", ""]
        rows = [(a, r) for _, a in audits for r in a["rows"] if r["section"] == section]
        out += _table(rows, label_of) if rows else ["No rows in this section."]
        out.append("")
    out += ["## Verdict", "",
            "One line per artifact and device. Replace `TODO` with one of `runs-low-precision`, `runs-fallback`, "
            "`does-not-run` or `unknown`, then one sentence naming the row it rests on.", ""]
    for _, a in audits:
        label = label_of(a)
        if label in kept:
            out.append(f"- {label}: {kept[label]}")
        else:
            out.append(f"- {label}: TODO <!-- suggested: {a['suggested_verdict']} ({a['verdict_rule'].split(': ', 1)[-1]}) -->")
    return "\n".join(out) + "\n"


def cmd_report(args, root):
    module = args.module
    if not module:
        raise KitError("--module is required")
    audits = load_audits(root, module)
    path = Path(root) / module / "work" / "report" / "audit.md"
    kept = existing_verdicts(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(audits, kept))
    todo = len(audits) - len([a for _, a in audits if label_of(a) in kept])
    print(f"wrote {module}/work/report/audit.md  {len(audits)} audits, {todo} verdict line{'' if todo == 1 else 's'} to write")
    print("open it, and replace each TODO with a verdict from: " + ", ".join(VERDICTS))
    return 0


# ---- the support matrix ----------------------------------------------------------------------------------------------

def cpu_features():
    """(a short description, the feature names this CPU reports that matter here)."""
    names = []
    if platform.system() == "Darwin":
        done = subprocess.run(["sysctl", "-a"], capture_output=True, text=True, env=scrubbed_env(), timeout=60)
        feat = {l.split(":")[0].replace("hw.optional.arm.", ""): l.split(":", 1)[1].strip()
                for l in done.stdout.splitlines() if l.startswith("hw.optional.arm.") and ":" in l}
        on = sorted(k for k, v in feat.items() if v == "1")
        interesting = [k for k in on if re.search(r"FP16|BF16|I8MM|DotProd|SME|FHM|FMA|SVE", k)]
        narrow = sorted(k for k in feat if re.search(r"FP8|F8|FP4|MX", k))
        return (f"macOS: {len(feat)} hw.optional.arm.* keys, {len(on)} set; set keys that matter for narrow arithmetic: "
                f"{', '.join(interesting) or 'none'}; keys naming FP8, FP4 or MX: {', '.join(narrow) or 'none'}")
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text()
        m = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", text, re.M)
        flags = sorted(set(m.group(1).split())) if m else []
        interesting = [f for f in flags if re.search(r"avx|amx|fp16|bf16|i8mm|dotprod|asimd|sve|fp8|fp4", f)]
        narrow = [f for f in flags if re.search(r"fp8|fp4|mx", f)]
        return (f"Linux: {len(flags)} flags reported; ones that matter for narrow arithmetic: "
                f"{', '.join(interesting) or 'none'}; flags naming FP8, FP4 or MX: {', '.join(narrow) or 'none'}")
    return "no CPU feature list is available on this platform"


def cmd_matrix(args, root):
    module = args.module
    if not module:
        raise KitError("--module is required")
    path = Path(root) / module / "supplied" / "support-matrix.json"
    if not path.is_file():
        raise KitError(f"{path} not found")
    matrix = json.loads(path.read_text())
    problems = validate("matrix", matrix)
    if problems:
        raise KitError("support-matrix.json is not valid: " + "; ".join(problems))
    age = (date.today() - date.fromisoformat(matrix["snapshot"])).days
    print(f"support matrix, snapshot {matrix['snapshot']}: {age} day{'' if age == 1 else 's'} old")
    if age > MATRIX_STALE_DAYS:
        print(f"sources older than {MATRIX_STALE_DAYS} days: check the listed URLs before you rely on a cell")
    print("class: live = a probe on the course Mac (its date); source = a saved page (its fetch date); "
          "unknown = no saved source or probe says")
    blocks = {}
    for cell in matrix["cells"]:
        blocks.setdefault((cell["runtime"], cell["hardware"]), []).append(cell)
    for (runtime, hardware), cells in blocks.items():
        print(f"\n{runtime} on {hardware}")
        unknown = [c["format"] for c in cells if c["class"] == "unknown"]
        for c in cells:
            if c["class"] == "unknown":
                continue
            when = c["probe"]["date"] if c["class"] == "live" else c["fetched"]
            print(f"  {c['format']:<6} {c['class']:<7} {when[:10]}  {c['status']}")
        if unknown:
            print(f"  unknown: {', '.join(unknown)}")
    print("\non your machine (your own audits, class live, " + date.today().isoformat() + "):")
    folder = audit_dir(root, module)
    own = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []
    own = [a for a in own if a.get("source", {}).get("kind") == "run"]
    for a in own:
        print(f"  {label_of(a)}: {a['suggested_verdict']}")
    if not own:
        print("  none yet: run `qk audit ... --run` on your files first")
    print("\nCPU features this machine reports:")
    print("  " + cpu_features())
    print("  a feature list says what this CPU reports, not what a runtime uses")
    return 0
