"""The decision record: decision.md (seven headings) and decision.json (decision/1)."""

import re

from quantkit.decide.thresholds import SPEED_METRICS, describe
from quantkit.pins import KitError

HEADINGS = ("Brief", "Thresholds", "Baseline and alternatives", "Measurements", "Failure example", "Decision",
            "Rollback condition")
PLACEHOLDERS = ("", "todo", "none", "none.", "n/a", "-")
PERCENTILE_RULE = "nearest rank, the ceil(0.95 n)-th of n sorted values; no threshold uses a percentile"
PERCENTILE_USED = "nearest rank, the ceil(0.95 n)-th of n sorted values; a p95 rule is gated on it"


def read_sections(text):
    """{heading: body text} of a decision.md (headings of any level; the body is kept as written, stripped)."""
    sections, current, lines = {}, None, []
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
        if m:
            if current is not None:
                sections[current] = "\n".join(lines).strip()
            current, lines = m.group(1), []
        elif current is not None:
            lines.append(line)
    if current is not None:
        sections[current] = "\n".join(lines).strip()
    return sections


def parse_decision(sections, block):
    """(decision, chosen, rollback problem or None). KitError for a decision that is missing, TODO or not grammar."""
    text = sections.get("Decision", "")
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if first.lower() in PLACEHOLDERS:
        raise KitError("report/decision.md: the Decision section is empty or still says TODO")
    word = first.split()
    kind = word[0].rstrip(".,;:").lower()
    if kind in ("keep-baseline", "needs-work") and len(word) >= 1:
        decision, chosen = kind, None
    elif kind == "ship" and len(word) >= 2:
        decision, chosen = "ship", word[1].rstrip(".,;:")
        if chosen not in block["alternatives"]:
            raise KitError(f"report/decision.md: '{chosen}' is not one of the declared alternatives "
                           f"({', '.join(block['alternatives'])})")
    else:
        raise KitError("report/decision.md: the first line of Decision is `ship <file>`, `keep-baseline` or "
                       "`needs-work`, followed by your reasons")
    rollback = sections.get("Rollback condition", "").strip()
    problem = None
    if rollback.lower() in PLACEHOLDERS:
        problem = f"the rollback condition '{rollback or '(empty)'}' is a placeholder: name what you will observe"
    elif decision == "ship" and block["baseline"] not in rollback:
        problem = f"the rollback condition must name the baseline {block['baseline']}: what the laptops go back to"
    return decision, chosen, rollback, problem


def worst_slices(rows, baseline, candidates):
    """The slice of each alternative that moved furthest from the baseline (accuracy by class, exact_field by template)."""
    out = []
    for name in candidates:
        found = [r for r in rows if r["artifact"] == name and r["metric"] in ("accuracy", "exact_field")
                 and r["slice"] and r["slice"] != "unwrapped" and not r["slice"].startswith("split:")
                 and r["delta_vs_baseline"] is not None]
        if found:
            w = min(found, key=lambda r: r["delta_vs_baseline"])
            out.append({"artifact": name, "slice": w["slice"], "metric": w["metric"],
                        "delta_vs_baseline": w["delta_vs_baseline"]})
    return out


def speed_rows(latest, names):
    rows = []
    for (name, metric, slice_), r in latest.items():
        if name in names and metric in SPEED_METRICS:
            s = r.get("stats") or {}
            rows.append({"artifact": name, "metric": metric, "slice": slice_, "median": s.get("median", r["value"]),
                         "min": s.get("min"), "max": s.get("max"), "n": s.get("n"), "evidence": r["evidence"]})
    return sorted(rows, key=lambda x: (x["metric"], x["artifact"], x["slice"] or ""))


def _fmt(x):
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def check_lines(checks, block):
    lines = ["| file | rule | observed | limit | result |", "|---|---|---|---|---|"]
    for c in checks:
        units = f" ({c['units']})" if c["units"] else ""
        rule = block["rules"][c["threshold"]]
        lines.append(f"| {c['artifact']} | {c['metric']} {c['rule']} | {_fmt(c['observed'])}{units} | "
                     f"{_fmt(c['limit'])} | {c['status']}{' (mixed)' if c['mixed'] else ''} |")
    return lines


def speed_lines(speed):
    out = ["Speed, reported, never gated:"]
    for s in speed:
        spread = f", min {_fmt(s['min'])}, max {_fmt(s['max'])}" if s["min"] is not None else ""
        where = f" {s['slice']}" if s["slice"] else ""
        out.append(f"- {s['artifact']} {s['metric']}{where}: median {_fmt(s['median'])}{spread}, n {s['n']} "
                   f"(reported, never gated)")
    return out


def failure_lines(example):
    return [f"- input: {example['input']}", f"- baseline output: {example['baseline_output']}",
            f"- candidate output: {example['candidate_output']}", f"- reason: {example['reason']}",
            f"- why it matters: {example['why_it_matters']}"]


def render(block, manifest_digest, checks, speed, example, decision_text, rollback_text, hand_example=None):
    parts = {
        "Brief": f"{block['brief']}. Thresholds declared {block['declared']}; every record carries manifest "
                 f"{manifest_digest[:12]}.",
        "Thresholds": "\n".join(f"- {describe(r)}" for r in block["rules"]),
        "Baseline and alternatives": f"- baseline: {block['baseline']}\n- alternatives: "
                                     + ", ".join(block["alternatives"]),
        "Measurements": "\n".join([*check_lines(checks, block), "", *speed_lines(speed)]),
        "Failure example": "\n".join(failure_lines(example)) if example else (hand_example or "TODO"),
        "Decision": decision_text or "TODO",
        "Rollback condition": rollback_text or "TODO",
    }
    return "\n\n".join(f"## {h}\n\n{parts[h]}" for h in HEADINGS) + "\n"
