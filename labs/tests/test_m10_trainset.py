"""The m10 training and validation sets (D48): generated from the same six templates as the 24 test messages, with
values and ids that never appear in the test file. No test needs torch, a GPU or a model file."""

import collections
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from quantkit.data import invoices

LABS = Path(__file__).resolve().parents[1]
DATA = LABS / "shared" / "data"
TEMPLATES = ["invoice", "please-pay", "reminder", "issued", "re", "statement"]


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("invoice_train", DATA / "invoice_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tests_():
    return invoices().load_messages()


@pytest.fixture(scope="module")
def train(gen):
    return gen.training_set()


@pytest.fixture(scope="module")
def val(gen):
    return gen.validation_set()


def _style(text):
    """0 '2 June 2026', 1 'June 2, 2026', 2 '2026-06-02', 3 '02/06/2026 ... Dates are written day first.'"""
    if "Dates are written day first." in text:
        return 3
    if re.search(r"\d{4}-\d{2}-\d{2}", text):
        return 2
    if re.search(r"[A-Z][a-z]+ \d{1,2}, \d{4}", text):
        return 1
    return 0


def test_same_seed_gives_the_same_records_and_another_seed_does_not(gen):
    assert gen.generate(24, 9010) == gen.generate(24, 9010)
    assert gen.generate(24, 9010) != gen.generate(24, 9011)


def test_sizes_and_seeds_are_those_of_d48(gen, train, val):
    assert (len(train), len(val)) == (192, 24)
    assert (gen.TRAIN_SEED, gen.VAL_SEED) == (9010, 9011)
    assert train == gen.training_set() and val == gen.validation_set()


def test_the_records_have_the_schema_of_the_test_file(train, val, tests_):
    for row in train + val + tests_:
        assert set(row) == {"id", "text", "gold", "template"}
        assert set(row["gold"]) == {"invoice", "amount", "currency", "due_date"}
        assert all(isinstance(v, str) for v in row["gold"].values())


def test_templates_and_date_styles_are_equally_frequent(train, val):
    assert collections.Counter(r["template"] for r in train) == dict.fromkeys(TEMPLATES, 32)
    assert collections.Counter(r["template"] for r in val) == dict.fromkeys(TEMPLATES, 4)
    cells = collections.Counter((r["template"], _style(r["text"])) for r in train)
    assert len(cells) == 24 and set(cells.values()) == {8}


def test_ids_start_at_1001_and_never_use_1_to_24(train, val):
    ids = [r["id"] for r in train + val]
    assert ids == sorted(ids) and len(set(ids)) == 216
    assert min(ids) == 1001 and not any(1 <= i <= 24 for i in ids)


def test_no_generated_message_equals_a_test_message(train, val, tests_):
    test_texts = {r["text"] for r in tests_}
    assert not test_texts & {r["text"] for r in train + val}


def test_no_invoice_id_amount_or_due_date_equals_a_test_value(train, val, tests_):
    for key in ("invoice", "amount", "due_date"):
        seen = {r["gold"][key] for r in tests_}
        assert not seen & {r["gold"][key] for r in train + val}, key


def test_train_and_validation_share_no_text_and_no_invoice_id(train, val):
    assert not {r["text"] for r in train} & {r["text"] for r in val}
    assert not {r["gold"]["invoice"] for r in train} & {r["gold"]["invoice"] for r in val}


def test_every_gold_reply_scores_four_of_four_with_the_course_scorer(train, val):
    data = invoices()
    for row in train + val:
        reply = json.dumps({**row["gold"], "amount": float(row["gold"]["amount"])})
        score = data.score_reply(reply, row["gold"])
        assert all(score["flags"].values()) and score["reason"] is None, row["id"]


def test_the_text_states_the_gold_values(train):
    for row in train:
        assert row["gold"]["invoice"] in row["text"]


def test_the_committed_files_are_what_the_generator_writes(gen, train, val):
    for name, rows in (("invoices-train.jsonl", train), ("invoices-val.jsonl", val)):
        on_disk = [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]
        assert on_disk == rows


def test_the_committed_files_match_their_sha256_in_pins_json():
    pins = json.loads((LABS / "pins.json").read_text())["datasets"]
    for key, name in (("invoices-train", "invoices-train.jsonl"), ("invoices-val", "invoices-val.jsonl")):
        entry = pins[key]
        digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert entry["revision"] == digest and entry["files"][name] == digest


def test_write_puts_both_files_in_a_folder_and_returns_their_hashes(gen, tmp_path):
    hashes = gen.write(tmp_path)
    assert set(hashes) == {"invoices-train.jsonl", "invoices-val.jsonl"}
    for name, digest in hashes.items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
