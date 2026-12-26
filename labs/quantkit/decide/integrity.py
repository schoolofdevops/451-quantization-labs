"""What `qk decide` refuses before it evaluates a rule. Each refusal is one KitError (exit 2), one summary line, and
nothing is written. The order is the order of the checks in LAB-PLAN kit task 5: (a) thresholds, (b) the file form,
(c) the declared files, (d) the comparison against the records, (e) manifest lineage, (f) one sha256 per name,
(g) the pins (reported, not refused)."""

from collections import Counter

from quantkit.manifest import history_problems, load_history, manifest_sha256
from quantkit.pins import KitError, load_pins

ROW_KEYS = {"artifact", "metric", "slice", "value", "delta_vs_baseline", "evidence"}
OPTIONAL_ROW_KEYS = {"mixed", "stats"}
VARIANT_KEYS = ("layer", "supplied", "arms", "memory", "cache_quality")
SECTION_WORDS = {"protocol": "protocol", "decoding": "decoding settings", "device": "device", "runtime": "runtime",
                 "model": "model", "data": "data", "source": "source", "module": "module"}


def _flat(obj, prefix=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flat(v, (*prefix, k))
    else:
        yield prefix, obj


def _thresholds_detail(old, new):
    if old is None:
        return "the declared rules were absent"
    if old["baseline"] != new["baseline"]:
        return f"baseline was {old['baseline']}, is now {new['baseline']}"
    if old["alternatives"] != new["alternatives"]:
        return f"alternatives were {', '.join(old['alternatives'])}, are now {', '.join(new['alternatives'])}"
    key = lambda r: (r["metric"], r["rule"], r.get("slice"), r.get("stat"))      # noqa: E731
    before, after = {key(r): r for r in old["rules"]}, {key(r): r for r in new["rules"]}
    for k in before:
        if k not in after:
            return f"{k[0]} {k[1]} was removed"
        if before[k]["value"] != after[k]["value"]:
            return f"{k[0]} {k[1]} was {before[k]['value']:g}, is now {after[k]['value']:g}"
    for k in after:
        if k not in before:
            return f"{k[0]} {k[1]} was added"
    return "the declared rules differ"


def _protocol_detail(old, new):
    a, b = dict(_flat({k: v for k, v in old.items() if k not in ("created", "thresholds")})), \
        dict(_flat({k: v for k, v in new.items() if k not in ("created", "thresholds")}))
    changes = [(path, a.get(path), b.get(path)) for path in sorted(set(a) | set(b)) if a.get(path) != b.get(path)]
    words = sorted({SECTION_WORDS.get(path[0], path[0]) for path, _, _ in changes})
    shown = "; ".join(f"{path[-1]} {x}, now {y}" for path, x, y in changes[:4])
    return " and ".join(words) or "manifest", shown


def _latest(records, evidence):
    out = {}
    for r in records:
        if r["evidence"] == evidence:
            out[(r["artifact"]["name"], r["metric"], r["slice"])] = r
    return out


def check_integrity(work, manifest, comparison, records, *, allow_mixed=False, labs_root=None):
    """Raises KitError at the first refusal. Returns {"mixed", "mixed_rows", "declared_before_results", "pins",
    "notes", "latest"}: `mixed_rows` is the set of (artifact, metric, slice) of rows measured under another manifest."""
    block = manifest.get("thresholds")
    if not block:                                                                                      # (a)
        raise KitError("declare thresholds first: qk decide --declare FILE")
    variant = [k for k in VARIANT_KEYS if k in comparison]
    form = all(k in comparison for k in ("baseline", "candidates", "rows")) and not variant and all(
        ROW_KEYS <= set(r) <= ROW_KEYS | OPTIONAL_ROW_KEYS for r in comparison["rows"])
    if not form:                                                                                       # (b)
        named = f" ({variant[0]} variant)" if variant else ""
        raise KitError(f"report/comparison.json is not the file form{named}: run `qk compare BASELINE CANDIDATES "
                       "--module m13` on the files")
    if comparison["baseline"] != block["baseline"] or set(comparison["candidates"]) != set(block["alternatives"]):  # (c)
        raise KitError(f"the comparison names {comparison['baseline']} against {', '.join(comparison['candidates'])}"
                       f" but the declared files are {block['baseline']} against {', '.join(block['alternatives'])}: "
                       "run qk compare again with the declared files")
    evidence = "supplied-trace" if (manifest.get("source") or {}).get("kind") == "supplied-trace" else "measured"
    latest = _latest(records, evidence)
    for row in comparison["rows"]:                                                                     # (d)
        found = latest.get((row["artifact"], row["metric"], row["slice"]))
        if found is None or found["value"] != row["value"]:
            raise KitError("comparison.json is older than results.jsonl, or was edited: run qk compare again")
    history = load_history(work)
    current = manifest_sha256(work / "manifest.json")
    counts = {}
    for r in records:
        counts[r["manifest_sha256"]] = counts.get(r["manifest_sha256"], 0) + 1
    mixed = False
    for digest, n in sorted(counts.items(), key=lambda kv: -kv[1]):                                    # (e)
        if digest == current:
            continue
        old = history.get(digest)
        if old is None:
            raise KitError(f"{n} records were measured under a manifest this folder does not hold ({digest[:12]})")
        if old.get("thresholds") != block:
            raise KitError(f"the thresholds changed after {n} results were measured: "
                           f"{_thresholds_detail(old.get('thresholds'), block)}")
        word, detail = _protocol_detail(old, manifest)
        if not allow_mixed:
            raise KitError(f"{n} records were measured under another {word}: {detail}; measure again under one "
                           "manifest, or pass --allow-mixed")
        mixed = True
    names = [block["baseline"], *block["alternatives"]]                                                # (f)
    used = [r for key, r in latest.items() if key[0] in names]
    for name in names:
        mine = [r for r in used if r["artifact"]["name"] == name]
        if evidence == "measured":
            for r in mine:
                if not r["artifact"]["sha256"]:
                    raise KitError(f"{r['metric']} for {name} names no file sha256: measure it again")
        seen = Counter(r["artifact"]["sha256"] for r in mine if r["artifact"]["sha256"])
        shas = [sha for sha, _ in seen.most_common()]                      # the file most records name comes first
        # a supplied-trace name labels one served model; its records are scored from different replies files
        if len(shas) > 1 and evidence == "measured":
            raise KitError(f"{name} was measured as two different files: " + " and ".join(s[:12] for s in shas))
    pins, wanted = [], {}
    if labs_root is not None:                                                                          # (g)
        wanted = load_pins(labs_root)["models"].get(manifest["model"]["key"], {}).get("gguf", {})
    for name in names:
        mine = [r for r in used if r["artifact"]["name"] == name and r["artifact"]["sha256"]]
        if not mine:
            continue
        sha, precision = mine[0]["artifact"]["sha256"], mine[0]["artifact"]["precision"]
        pins.append({"artifact": name, "sha256": sha, "pinned": (sha == wanted[precision]) if precision in wanted else None})
    mixed_rows = {(r["artifact"], r["metric"], r["slice"]) for r in comparison["rows"]
                  if latest[(r["artifact"], r["metric"], r["slice"])]["manifest_sha256"] != current}
    return {"mixed": mixed, "mixed_rows": mixed_rows, "declared_before_results": True, "pins": pins,
            "notes": history_problems(work), "latest": latest}
