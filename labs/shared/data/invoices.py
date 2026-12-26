"""The invoice messages, the fixed system message, the reply parser and the scorer behind `qk measure extraction`.

Every file is scored by the same rules, so a difference between files is a difference in the model files:

  * One Markdown code fence around the reply is stripped. The reply is read from the first `{` to its matching `}`.
  * A field is correct when its key sits at the top level of that object and the value matches. `amount` matches
    by numeric equality when the value is a JSON number or a plain numeric string; a sign, a currency symbol or a
    thousands separator fails, as the system message says. The other three fields match by exact text.
  * Each failing record gets one reason: `not-json` (no object can be read), `nested` (a value of the object is
    itself an object, so the values sit one level down), `missing-key` (a key is absent or renamed, for example
    `total`) or `value` (the keys are right and a value differs).
  * `unwrapped` repeats the scoring after lifting one level of nesting. It is a diagnostic, not the application's
    contract: the application reads the top level.
"""

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

FIELDS = ("invoice", "amount", "currency", "due_date")
REASONS = ("value", "nested", "missing-key", "not-json")
SYSTEM = ("Extract four fields from the message and reply with one JSON object and nothing else. "
          'Keys: "invoice" (the invoice id), "amount" (number, no currency sign, no thousands separator), '
          '"currency" (ISO 4217 code), "due_date" (YYYY-MM-DD).')
MESSAGES = Path(__file__).with_name("invoices.jsonl")
RULES = __doc__.split("\n\n", 1)[1].strip()

_PLAIN_NUMBER = re.compile(r"^\d+(\.\d+)?$")


def load_messages(path=None):
    """The messages as dicts with id, text, gold and template."""
    path = Path(path) if path else MESSAGES
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _strip_fence(text):
    text = text.strip()
    m = re.match(r"^```[A-Za-z0-9_-]*[ \t]*\n(.*?)\n?```\s*$", text, re.S)
    return m.group(1) if m else text


def _first_object(text):
    """The text from the first `{` to its matching `}` (braces inside strings do not count), or None."""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_reply(text):
    """The reply's JSON object as a dict, or None when none can be read."""
    chunk = _first_object(_strip_fence(text or ""))
    if chunk is None:
        return None
    try:
        value = json.loads(chunk)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _amount_ok(value, gold):
    if isinstance(value, bool):
        return False
    if isinstance(value, str) and not _PLAIN_NUMBER.match(value):
        return False
    if not isinstance(value, (int, float, str)):
        return False
    try:
        return Decimal(str(value)) == Decimal(gold)
    except InvalidOperation:
        return False


def _flags(obj, gold):
    flags = {}
    for key, want in gold.items():
        got = obj.get(key)
        flags[key] = _amount_ok(got, want) if key == "amount" else (isinstance(got, str) and got == want)
    return flags


def _lift(obj):
    """(outer key, object) with the first nested object lifted one level, or (None, None)."""
    for outer, value in obj.items():
        if isinstance(value, dict):
            inner = dict(value)
            if "invoice" not in inner and "id" in inner:
                inner["invoice"] = inner["id"]
            return outer, inner
    return None, None


def score_reply(text, gold):
    """Score one reply against its gold values.

    Returns {"flags": {field: bool}, "reason": None or one of REASONS, "detail": text, "unwrapped": flags or None}.
    `unwrapped` is set only for a nested reply.
    """
    obj = parse_reply(text)
    if obj is None:
        return {"flags": dict.fromkeys(gold, False), "reason": "not-json",
                "detail": "no JSON object could be read from the reply", "unwrapped": None}
    flags = _flags(obj, gold)
    if all(flags.values()):
        return {"flags": flags, "reason": None, "detail": "", "unwrapped": None}
    keys = ", ".join(obj) or "none"
    outer, inner = _lift(obj)
    if outer is not None:
        return {"flags": flags, "reason": "nested",
                "detail": f"the values sit one level down, under '{outer}'; top-level keys: {keys}",
                "unwrapped": _flags(inner, gold)}
    missing = [k for k in gold if k not in obj]
    if missing:
        return {"flags": flags, "reason": "missing-key",
                "detail": f"missing {', '.join(missing)}; top-level keys: {keys}", "unwrapped": None}
    wrong = [f"{k} got {json.dumps(obj[k])}, expected {gold[k]}" for k, ok in flags.items() if not ok]
    return {"flags": flags, "reason": "value", "detail": "; ".join(wrong), "unwrapped": None}


def summarize(scored):
    """Totals over scored records (dicts with id, template, flags, reason, unwrapped).

    by_field and by_template are fractions of fields correct; `unwrapped` is the overall fraction after lifting
    one level of nesting (records that are not nested count as scored).
    """
    fields = list(scored[0]["flags"]) if scored else list(FIELDS)
    total = sum(len(r["flags"]) for r in scored)
    correct = sum(sum(r["flags"].values()) for r in scored)
    lifted = sum(sum((r["unwrapped"] or r["flags"]).values()) for r in scored)
    by_template = {}
    for name in sorted({r["template"] for r in scored if r.get("template")}):
        rows = [r for r in scored if r.get("template") == name]
        by_template[name] = sum(sum(r["flags"].values()) for r in rows) / sum(len(r["flags"]) for r in rows)
    reasons, ids = {}, {}
    for r in scored:
        if r["reason"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            ids.setdefault(r["reason"], []).append(r["id"])
    return {
        "fields_correct": correct, "fields_total": total,
        "records_correct": sum(1 for r in scored if r["reason"] is None), "records_total": len(scored),
        "overall": correct / total if total else 0.0,
        "by_field": {k: sum(r["flags"][k] for r in scored) / len(scored) for k in fields} if scored else {},
        "by_template": by_template,
        "unwrapped": lifted / total if total else 0.0,
        "reasons": reasons, "failing_ids": ids,
    }
