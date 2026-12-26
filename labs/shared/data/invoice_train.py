"""The m10 training and validation sets: generated invoice messages for the QLoRA capture.

Usage (from the labs folder):  uv run python shared/data/invoice_train.py [--out FOLDER]

Writes invoices-train.jsonl (192 messages, seed 9010) and invoices-val.jsonl (24 messages, seed 9011) in the schema of
invoices.jsonl (id, text, gold, template). They use the same six templates and four date styles as the 24 test
messages, so every template x date style appears equally often (8 times in training, once in validation). Only the
values differ: record ids start at 1001, and no invoice id, amount or due date equals one in the test file, and
training and validation share no invoice id. Both files are committed and pinned by sha256 in pins.json; the tests in
labs/tests/test_m10_trainset.py check all of this and that every gold reply scores 4 of 4 with the course scorer.

Scope: the capture shows an adapter learning this output format on these layouts. It says nothing about invoice
layouts outside the six templates.
"""

import argparse
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_SEED, VAL_SEED = 9010, 9011
TRAIN_SIZE, VAL_SIZE = 192, 24
FIRST_ID = 1001
NAMES = ["invoice", "please-pay", "reminder", "issued", "re", "statement"]    # as in invoices.jsonl, template order
WHOLES = [95, 310, 640, 1480, 2640, 9750, 18200, 47300]                         # none of the test file's whole amounts
CENTS = [0, 0, 25, 60, 80, 95]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cal = _load("calibration")
_inv = _load("invoices")


def _test_values():
    return {key: {m["gold"][key] for m in _inv.load_messages()} for key in ("invoice", "amount", "due_date")}


def generate(n, seed, first_id=FIRST_ID, avoid=None):
    """`n` records: template x date style cells in rotation, so every cell is used n / 24 times (n a multiple of 24).

    `avoid` maps "invoice", "amount" and "due_date" to values that must not appear (the test file's). An invoice
    id is also redrawn when it was already used, so no invoice id repeats inside the set.
    """
    if n % 24:
        raise ValueError("n must be a multiple of 24: six templates times four date styles")
    banned = {k: set(v) for k, v in (avoid or _test_values()).items()}
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        template, style = (i // 4) % 6, i % 4
        while True:
            inv = f"INV-{rng.randint(1000, 9999)}"
            code = rng.choice(list(_cal.CURRENCIES))
            whole, cents = rng.choice(WHOLES), rng.choice(CENTS)
            month, day = rng.randint(1, 12), rng.randint(1, 28)
            amount, due = f"{whole}.{cents:02d}", f"2026-{month:02d}-{day:02d}"
            if inv not in banned["invoice"] and amount not in banned["amount"] and due not in banned["due_date"]:
                break
        banned["invoice"].add(inv)
        symbol = _cal.CURRENCIES[code][1] if i % 2 == 0 else _cal.CURRENCIES[code][0] + " "
        shown = f"{whole:,}" + (f".{cents:02d}" if cents or i % 3 == 0 else "")
        text = _cal.TEMPLATES[template].format(inv=inv, amt=f"{symbol}{shown}".replace("  ", " "),
                                               date=_cal._date(2026, month, day, style))
        if style == 3:
            text += " Dates are written day first."
        rows.append({"id": first_id + i, "text": text,
                     "gold": {"invoice": inv, "amount": amount, "currency": code, "due_date": due},
                     "template": NAMES[template]})
    return rows


def training_set():
    return generate(TRAIN_SIZE, TRAIN_SEED)


def validation_set():
    """Avoids the test values and the training set's invoice ids, and continues the record ids."""
    train = training_set()
    avoid = _test_values()
    avoid["invoice"] |= {r["gold"]["invoice"] for r in train}
    return generate(VAL_SIZE, VAL_SEED, first_id=FIRST_ID + len(train), avoid=avoid)


def write(folder):
    """Write both files into `folder`; returns {file name: sha256}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in (("invoices-train.jsonl", training_set()), ("invoices-val.jsonl", validation_set())):
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (folder / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def main(argv):
    parser = argparse.ArgumentParser(prog="invoice_train.py")
    parser.add_argument("--out", default=str(HERE), help="folder to write into (default: this folder)")
    args = parser.parse_args(argv)
    for name, digest in write(args.out).items():
        print(f"{digest}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
