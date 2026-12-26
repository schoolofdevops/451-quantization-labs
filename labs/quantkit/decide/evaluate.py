"""The four rules of a thresholds block, applied to the rows of a file-form comparison."""

from quantkit.pins import KitError

EPS = 1e-12


def _row(rows, artifact, metric, slice_):
    for r in rows:
        if r["artifact"] == artifact and r["metric"] == metric and r["slice"] == slice_:
            return r
    where = f" slice {slice_}" if slice_ else ""
    raise KitError(f"the comparison has no row for {artifact} {metric}{where}: measure it, then run qk compare again")


def _value(row, stat):
    if stat is None:
        return row["value"]
    found = (row.get("stats") or {}).get(stat)
    if found is None:
        raise KitError(f"the row for {row['artifact']} {row['metric']} has no {stat}: the trace has too few requests")
    return found


def _units(rule, observed):
    unit = rule.get("resolution")
    if not unit or rule["rule"] != "drop_at_most":
        return None
    n = round(observed / unit)
    word = {"exact_field": "field", "accuracy": "image", "recall_at_5": "query", "needle_found": "prompt"}.get(
        rule["metric"], "unit")
    return f"{n} {word}{'' if n == 1 else 's'}"


def evaluate(block, rows, baseline, candidates, mixed=()):
    """One check per rule and alternative: threshold (index), artifact, metric, slice, stat, rule, limit, observed,
    status ("pass" or "fail"), units (a drop in test-set units) and mixed. `mixed` holds the (artifact, metric, slice) of rows
    measured under another manifest than the current one."""
    checks = []
    for index, rule in enumerate(block["rules"]):
        base = _value(_row(rows, baseline, rule["metric"], rule["slice"]), rule["stat"])
        for name in candidates:
            value = _value(_row(rows, name, rule["metric"], rule["slice"]), rule["stat"])
            observed = {"at_most": value, "at_least": value, "drop_at_most": base - value,
                        "reduction_at_least": 1 - value / base}[rule["rule"]]
            limit = rule["value"]
            ok = observed >= limit - EPS if rule["rule"] in ("at_least", "reduction_at_least") else observed <= limit + EPS
            checks.append({"threshold": index, "artifact": name, "metric": rule["metric"], "slice": rule["slice"],
                           "stat": rule["stat"], "rule": rule["rule"], "limit": limit, "observed": observed,
                           "status": "pass" if ok else "fail", "units": _units(rule, observed),
                           "mixed": (name, rule["metric"], rule["slice"]) in mixed
                                    or (baseline, rule["metric"], rule["slice"]) in mixed})
    return checks
