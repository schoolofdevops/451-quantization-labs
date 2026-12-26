"""`qk decide --verify DIR`: read a submission folder (the layout of a work folder) and print findings under the four
rubric headings. Read-only. Exit 0 with no finding, 1 with findings, 2 when the folder cannot be read."""

import json
import re
from collections import Counter
from pathlib import Path

from quantkit.decide.evaluate import evaluate
from quantkit.decide.integrity import check_integrity
from quantkit.decide.record import PLACEHOLDERS, parse_decision, read_sections
from quantkit.pins import KitError
from quantkit.results import read_records
from quantkit.schemas import validate

HEADINGS = ("Fair controls", "Task quality and slices", "Runtime evidence", "Reproducibility and decision")
OBSERVATION = re.compile(r"\d|\b(below|above|under|over|exceeds?|more than|less than|at least|at most|fewer|drops?|falls?|"
                         r"rises?|fails?|errors?|unreadable|cannot|any reply)\b", re.I)


def _read(folder, relative, what):
    path = Path(folder) / relative
    if not path.is_file():
        raise KitError(f"{what} not found: {path.as_posix()} is not a submission folder (no {relative})")
    return path


def verify(folder, labs_root=None):
    """{heading: [finding, ...]} for a submission folder. KitError when the folder cannot be read."""
    folder = Path(folder)
    manifest = json.loads(_read(folder, "manifest.json", "manifest").read_text())
    comparison = json.loads(_read(folder, "report/comparison.json", "comparison").read_text())
    stored = json.loads(_read(folder, "report/decision.json", "decision.json").read_text())
    records = read_records(_read(folder, "results.jsonl", "results"))
    found = {h: [] for h in HEADINGS}
    fair, task, runtime, repro = (found[h] for h in HEADINGS)
    block = manifest.get("thresholds")
    if not block:
        repro.append("no thresholds block in manifest.json: the rules were not declared in the evidence")
        return found
    problems = validate("decision", stored)
    if problems:
        repro.append("decision.json is not valid decision/1: " + "; ".join(problems[:2]))
    try:
        info = check_integrity(folder, manifest, comparison, records, allow_mixed=True, labs_root=labs_root)
    except KitError as e:
        (repro if "thresholds" in str(e) else fair).append(str(e))
        return found
    if info["mixed"]:
        fair.append(f"{len(info['mixed_rows'])} compared values were measured under another manifest than the "
                    f"current one ({_protocol_change(folder, manifest, records)}); the decision was written with "
                    f"--allow-mixed" + ("" if stored.get("mixed_manifests") else " (decision.json does not say so)"))
    for pin in info["pins"]:
        if pin["pinned"] is False:
            fair.append(f"{pin['artifact']} does not match the pinned sha256 ({pin['sha256'][:12]})")
    for rule in block["rules"]:
        allows = rule.get("allows") or ""
        m = re.match(r"(\d+) of (\d+) (\w+)", allows)
        if m and int(m.group(1)) > 1:
            task.append(f"{rule['metric']} {rule['rule']} {rule['value']:g} allows {allows}: a loose bar "
                        f"(declared before the results, so allowed)")
    if not stored.get("worst_slice"):
        task.append("no worst slice is disclosed for the alternatives")
    if not stored.get("failure_example"):
        task.append("no failure example is recorded")
    for row in stored.get("speed", []):
        if not row.get("n") or row.get("min") is None or row.get("max") is None:
            runtime.append(f"speed row {row.get('artifact')} {row.get('metric')} has no n or spread")
    classes = Counter(r["evidence"] for r in records)
    if len(classes) > 1:
        runtime.append("evidence classes are mixed in one folder: " + ", ".join(f"{k} {v}" for k, v in sorted(classes.items())))
    if not stored.get("declared_before_results"):
        repro.append("declared_before_results is false")
    checks = evaluate(block, comparison["rows"], block["baseline"], block["alternatives"], info["mixed_rows"])
    mine = [{k: c[k] for k in ("threshold", "artifact", "status")} for c in checks]
    theirs = [{k: c[k] for k in ("threshold", "artifact", "status")} for c in stored.get("checks", [])]
    chosen = stored.get("chosen")
    if mine != theirs:
        repro.append("decision.json does not hold the checks the kit computes from the records")
    if stored.get("decision") == "ship":
        failed = [c for c in checks if c["artifact"] == chosen and c["status"] == "fail"]
        if failed:
            repro.append(f"{chosen} is marked ship and fails {failed[0]['metric']} {failed[0]['rule']}")
        if chosen not in block["alternatives"]:
            repro.append(f"the chosen file {chosen} is not a declared alternative")
    text = (folder / "report" / "decision.md")
    sections = read_sections(text.read_text()) if text.is_file() else {}
    rollback = (stored.get("rollback_condition") or sections.get("Rollback condition", "")).strip()
    if rollback.lower() in PLACEHOLDERS:
        repro.append("the rollback condition is a placeholder")
    else:
        if not OBSERVATION.search(rollback.replace(block["baseline"], "")):
            repro.append(f"the rollback condition names no observation (a number, a threshold or a failure to watch "
                         f"for): '{rollback}'")
        if stored.get("decision") == "ship" and block["baseline"] not in rollback:
            repro.append(f"the rollback condition does not name the baseline {block['baseline']}")
    if sections:
        try:
            decision, chosen_md, _, _ = parse_decision(sections, block)
            if decision != stored.get("decision") or chosen_md != chosen:
                repro.append("decision.md and decision.json disagree about the decision")
        except KitError as e:
            repro.append(str(e))
    return found


def _protocol_change(folder, manifest, records):
    from quantkit.decide.integrity import _protocol_detail
    from quantkit.manifest import load_history, manifest_sha256
    current = manifest_sha256(Path(folder) / "manifest.json")
    for digest, old in load_history(folder).items():
        if digest != current and any(r["manifest_sha256"] == digest for r in records):
            return _protocol_detail(old, manifest)[1]
    return "another manifest"


def render(found):
    lines = []
    for heading in HEADINGS:
        lines.append(f"## {heading}")
        lines += [f"- {f}" for f in found[heading]] or ["no finding"]
    return lines


def check_m13(work, manifest, records, comparison_path, default_folder):
    """`qk check m13` for one work folder: the problems found, as a list of strings."""
    work = Path(work)
    problems = []
    block = manifest.get("thresholds")
    if not block:
        return ["manifest.json: no thresholds block; run `qk decide --declare FILE --module m13` before measuring"]
    stored_path = work / "report" / "decision.json"
    if not comparison_path.is_file():
        problems.append("report/comparison.json: missing; run `qk compare BASELINE CANDIDATES --module m13`")
    if not stored_path.is_file():
        problems.append("report/decision.json: missing; run `qk decide --module m13`")
    if problems:
        return problems
    comparison = json.loads(comparison_path.read_text())
    stored = json.loads(stored_path.read_text())
    problems += [f"report/decision.json: {p}" for p in validate("decision", stored)]
    try:
        info = check_integrity(work, manifest, comparison, records, allow_mixed=bool(stored.get("mixed_manifests")))
    except KitError as e:
        return problems + [f"results.jsonl: {e}"]
    checks = evaluate(block, comparison["rows"], block["baseline"], block["alternatives"], info["mixed_rows"])
    key = lambda cs: [(c["threshold"], c["artifact"], c["status"], round(c["observed"], 9)) for c in cs]   # noqa: E731
    if key(checks) != key(stored.get("checks", [])):
        problems.append("report/decision.json: its checks are not what the kit computes from the records; "
                        "run `qk decide --module m13` again")
    md = work / "report" / "decision.md"
    if md.is_file():
        try:
            decision, chosen, _, problem = parse_decision(read_sections(md.read_text()), block)
        except KitError as e:
            problems.append(str(e))
        else:
            if decision != stored.get("decision") or chosen != stored.get("chosen"):
                problems.append(f"report/decision.json: says {stored.get('decision')} {stored.get('chosen') or ''}"
                                f" but decision.md says {decision} {chosen or ''}; run `qk decide --module m13` again")
            if decision == "ship" and any(c["artifact"] == chosen and c["status"] == "fail" for c in checks):
                problems.append(f"report/decision.json: {chosen} is marked ship and fails a declared rule")
            if problem:
                problems.append(f"report/decision.md: {problem}")
        if "TODO" in md.read_text():
            problems.append("report/decision.md: still holds TODO")
    review = work / "report" / "review.md"
    if review.is_file():
        sections = read_sections(review.read_text())
        for heading in HEADINGS:
            body = sections.get(heading)
            if body is None:
                problems.append(f"report/review.md: heading '{heading}' is missing")
                continue
            score = re.search(r"^Score:\s*(\d+)\s*/\s*25\s*$", body, re.M)
            evidence = re.search(r"^Evidence:\s*(\S.*)$", body, re.M)
            if not score or not 0 <= int(score.group(1)) <= 25:
                problems.append(f"report/review.md: '{heading}' needs `Score: <0 to 25> / 25`")
            if not evidence or "TODO" in evidence.group(1):
                problems.append(f"report/review.md: '{heading}' needs an `Evidence:` line")
    return problems
