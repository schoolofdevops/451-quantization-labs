"""JSON Schemas for the files the kit writes, and one function to check an object against them."""

import json
from pathlib import Path

from jsonschema import Draft7Validator

_DIR = Path(__file__).parent


def validate(name, obj):
    """Return a list of problems (empty when `obj` is valid against schemas/<name>.schema.json)."""
    schema = json.loads((_DIR / f"{name}.schema.json").read_text())
    problems = []
    for err in sorted(Draft7Validator(schema).iter_errors(obj), key=lambda e: list(e.absolute_path)):
        where = ".".join(str(p) for p in err.absolute_path) or "(top level)"
        problems.append(f"{where}: {err.message}")
    return problems
