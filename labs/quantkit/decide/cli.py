"""`qk decide`: --declare, --draft and the decision itself. (--verify DIR is added by kit task 16.)"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from quantkit.decide.evaluate import evaluate
from quantkit.decide.integrity import check_integrity
from quantkit.decide.record import (PERCENTILE_RULE, PERCENTILE_USED, parse_decision, read_sections, render, speed_lines,
                                    speed_rows, worst_slices)
from quantkit.decide.thresholds import build_block, describe, read_spec, trace_facts
from quantkit.manifest import write_manifest
from quantkit.paths import work_dir
from quantkit.pins import KitError, find_labs_root
from quantkit.results import read_records
from quantkit.schemas import validate

DEFAULT_BRIEF = "structured-extraction"


def folder_for(args):
    """(labs root, work folder) for --module/--brief; `qk decide` is the capstone command."""
    if not args.module:
        raise KitError("give --module m13")
    if args.module != "m13":
        raise KitError(f"qk decide is the capstone command: use --module m13 (got {args.module})")
    root = find_labs_root()
    return root, work_dir(root, args.module, args.brief)


def read_manifest(work):
    path = work / "manifest.json"
    if not path.is_file():
        raise KitError(f"no manifest in {work.name}: run `qk manifest init --module m13 ...` first")
    return json.loads(path.read_text())


def cmd_declare(args):
    root, work = folder_for(args)
    manifest = read_manifest(work)
    spec_path = Path(args.declare)
    spec = read_spec(spec_path)
    block = build_block(spec, manifest, trace=trace_facts(manifest, root))
    wanted = args.brief or DEFAULT_BRIEF
    if block["brief"] != wanted:
        raise KitError(f"{spec_path.name} is for the {block['brief']} brief but this folder is the {wanted} brief: "
                       f"use --brief {block['brief']} or fix the file")
    results = work / "results.jsonl"
    count = len(read_records(results)) if results.is_file() else 0
    if count:
        raise KitError(f"thresholds are declared before the first measurement: {count} records already exist. "
                       "Start a new work folder: move m13/work aside and run setup again")
    manifest["thresholds"] = {
        "brief": block["brief"], "declared": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(), "baseline": block["baseline"],
        "alternatives": block["alternatives"], "rules": block["rules"]}
    problems = validate("manifest", manifest)
    if problems:
        raise KitError("manifest is not valid: " + "; ".join(problems))
    digest = write_manifest(work, manifest)
    print(f"baseline     {block['baseline']}")
    print(f"alternatives {', '.join(block['alternatives'])}")
    for rule in block["rules"]:
        print(f"  {describe(rule)}")
    print(f"manifest {digest[:12]}: every record from now on carries this digest")
    return 0


def _load(args):
    """Everything a draft or a decision reads: (root, work, manifest, comparison, records, integrity info, checks)."""
    root, work = folder_for(args)
    manifest = read_manifest(work)
    path = work / "report" / "comparison.json"
    if not path.is_file() or not (work / "results.jsonl").is_file():
        raise KitError("no report/comparison.json or results.jsonl yet: measure the files, then run "
                       "`qk compare BASELINE CANDIDATES --module m13`")
    comparison = json.loads(path.read_text())
    records = read_records(work / "results.jsonl")
    info = check_integrity(work, manifest, comparison, records, allow_mixed=args.allow_mixed, labs_root=root)
    block = manifest["thresholds"]
    checks = evaluate(block, comparison["rows"], block["baseline"], block["alternatives"], info["mixed_rows"])
    return root, work, manifest, comparison, records, info, checks


def _example(comparison, sections):
    """(example with source, hand text): the comparison's failure example, else what the learner wrote by hand."""
    if comparison.get("failure_example"):
        return {**comparison["failure_example"], "source": "comparison"}, None
    hand = sections.get("Failure example", "")
    return None, (hand if hand and hand != "TODO" else None)


def _print_checks(checks, block, info):
    for c in checks:
        units = f" ({c['units']})" if c["units"] else ""
        print(f"  {c['status']:<4} {c['artifact']}  {c['metric']} {c['rule']} {c['limit']:g}: observed "
              f"{c['observed']:.4g}{units}{'  [mixed]' if c['mixed'] else ''}")
    print("percentiles: " + (PERCENTILE_USED if any(r["stat"] for r in block["rules"]) else PERCENTILE_RULE))


def cmd_draft(args):
    root, work, manifest, comparison, records, info, checks = _load(args)
    block = manifest["thresholds"]
    path = work / "report" / "decision.md"
    sections = read_sections(path.read_text()) if path.is_file() else {}
    example, hand = _example(comparison, sections)
    speed = speed_rows(info["latest"], [block["baseline"], *block["alternatives"]])
    for line in info["notes"]:
        print(f"note  {line}")
    _print_checks(checks, block, info)
    for w in worst_slices(comparison["rows"], block["baseline"], block["alternatives"]):
        print(f"worst slice  {w['artifact']}  {w['slice']}  {w['delta_vs_baseline']:+.4f} against the baseline")
    for line in speed_lines(speed):
        print(line)
    if example:
        print("failure example  " + f"{example['reason']}: {example['why_it_matters']}")
    path.write_text(render(block, sha_of(work), checks, speed, example, _keep(sections, "Decision"),
                           _keep(sections, "Rollback condition"), hand))
    print(f"wrote {path.relative_to(root).as_posix()}  (write the Decision and the Rollback condition, then run qk decide)")
    return 0


def _keep(sections, heading):
    text = sections.get(heading, "")
    return None if text in ("", "TODO") else text


def sha_of(work):
    return hashlib.sha256((work / "manifest.json").read_bytes()).hexdigest()


def cmd_run(args):
    root, work, manifest, comparison, records, info, checks = _load(args)
    block = manifest["thresholds"]
    report = work / "report"
    source = Path(args.decision_file) if args.decision_file else report / "decision.md"
    if not source.is_file():
        raise KitError(f"{source.name} not found: run `qk decide --draft --module m13`, then write the Decision")
    sections = read_sections(source.read_text())
    decision, chosen, rollback, problem = parse_decision(sections, block)
    failed = [c for c in checks if c["artifact"] == chosen and c["status"] == "fail"]
    unwrapped = {r["artifact"]: r["value"] for r in comparison["rows"] if r["metric"] == "exact_field"
                 and r["slice"] == "unwrapped"}
    if failed:
        for c in failed:
            units = f" ({c['units']})" if c["units"] else ""
            print(f"{chosen} is marked ship and fails {c['metric']} {c['rule']} {c['limit']:g}: observed "
                  f"{c['observed']:.4f}{units}")
            if c["metric"] == "exact_field" and chosen in unwrapped:
                print(f"  unwrapped {unwrapped[chosen]:.4f} (diagnostic, not the gated metric)")
        if problem:
            print(f"  and {problem}")
        print("percentiles: " + PERCENTILE_RULE)
        return 1
    if problem:
        raise KitError(problem)
    speed = speed_rows(info["latest"], [block["baseline"], *block["alternatives"]])
    example, hand = _example(comparison, sections)
    rules = [{k: r[k] for k in ("metric", "rule", "value", "slice", "stat", "resolution")} for r in block["rules"]]
    record = {
        "schema": "decision/1", "brief": block["brief"], "declared_before_results": info["declared_before_results"],
        "thresholds": rules, "baseline": block["baseline"], "alternatives": block["alternatives"],
        "checks": [{k: c[k] for k in ("threshold", "artifact", "status", "observed", "limit", "units", "mixed")}
                   for c in checks],
        "percentile_rule": PERCENTILE_USED if any(r["stat"] for r in block["rules"]) else PERCENTILE_RULE,
        "mixed_manifests": info["mixed"], "speed": speed,
        "device": {"id": manifest["device"]["id"], "class": manifest["device"]["class"]}, "pins": info["pins"],
        "worst_slice": worst_slices(comparison["rows"], block["baseline"], block["alternatives"]),
        "failure_example": example or ({"input": hand, "baseline_output": "", "candidate_output": "",
                                        "reason": "value", "why_it_matters": hand, "source": "hand"} if hand else None),
        "decision": decision, "chosen": chosen, "rollback_condition": rollback, "manifest_sha256": sha_of(work)}
    problems = validate("decision", record)
    if problems:
        raise KitError("decision.json would not be valid: " + "; ".join(problems))
    print("percentiles: " + record["percentile_rule"])
    shown = f"ship {chosen}" if chosen else decision
    if args.decision_file:
        print(f"decision: {shown}  (complete and consistent; nothing written with --decision-file)")
        return 0
    (report / "decision.json").write_text(json.dumps(record, indent=2) + "\n")
    (report / "decision.md").write_text(render(block, record["manifest_sha256"], checks, speed, example,
                                               sections["Decision"], rollback, hand))
    print(f"decision: {shown}")
    print(f"wrote {(report / 'decision.json').relative_to(root).as_posix()} and decision.md")
    return 0


def cmd_verify(args):
    from quantkit.decide import verify as verify_kit
    try:
        root = find_labs_root()
    except KitError:
        root = None
    found = verify_kit.verify(args.verify, root)
    for line in verify_kit.render(found):
        print(line)
    return 1 if any(found.values()) else 0


def cmd_decide(args):
    if args.verify:
        return cmd_verify(args)
    if args.declare:
        return cmd_declare(args)
    if args.draft:
        return cmd_draft(args)
    return cmd_run(args)
