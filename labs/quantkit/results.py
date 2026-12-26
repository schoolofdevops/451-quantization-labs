"""Result records: one JSON object per line of results.jsonl. Records are appended, never rewritten."""

import json
from pathlib import Path


def make_record(manifest_sha256, artifact_name, precision, metric, value, unit, *, stats=None, slice=None,
                evidence="measured", note=None, artifact_sha256=None):
    return {
        "schema": "result/1",
        "manifest_sha256": manifest_sha256,
        "artifact": {"name": artifact_name, "precision": precision, "sha256": artifact_sha256},
        "metric": metric,
        "value": value,
        "unit": unit,
        "stats": stats,
        "slice": slice,
        "evidence": evidence,
        "note": note,
    }


def append_record(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def read_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
