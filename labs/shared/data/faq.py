"""The FAQ corpus, its judged queries and the review sentences, checked against the sha256 in pins.json.

The files are committed in labs/shared/data/ (written for the course). Every reader here checks the
file it opens against the pinned hash and raises DataError on a mismatch, which `qk` reports as exit 2.
Only `qk measure quality` reads the queries; `qk encode` reads the documents alone.
"""

import hashlib
import json
from pathlib import Path


class DataError(Exception):
    """A data file is missing or does not match its pinned sha256 (exit code 2)."""


def _pins(root):
    try:
        return json.loads((Path(root) / "pins.json").read_text())["datasets"]["faq"]
    except (OSError, KeyError, json.JSONDecodeError):
        raise DataError("pins.json has no 'faq' dataset")


def _read(root, name):
    """The bytes of one pinned file, after checking them."""
    path = Path(root) / "shared" / "data" / name
    if not path.is_file():
        raise DataError(f"{name} is missing from shared/data; restore it from the labs repository")
    data = path.read_bytes()
    expected = _pins(root).get("files", {}).get(name)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise DataError(f"{name} does not match the sha256 in pins.json; restore the committed file")
    return data


def _rows(data):
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def load_docs(root):
    """[{id, text}]: the corpus. Reads docs.jsonl only."""
    return _rows(_read(root, "faq/docs.jsonl"))


def load_queries(root):
    """[{id, text, relevant}]: the judged queries, after checking the corpus and the queries together."""
    docs, queries = _read(root, "faq/docs.jsonl"), _read(root, "faq/queries.jsonl")
    if hashlib.sha256(docs + queries).hexdigest() != _pins(root)["revision"]:
        raise DataError("the FAQ files do not match the sha256 revision in pins.json; restore the committed files")
    return _rows(queries)


def load(root):
    """(documents, queries)."""
    return load_docs(root), load_queries(root)


def load_reviews(root):
    """[{text, label}]: 48 review sentences, label 1 positive and 0 negative."""
    return _rows(_read(root, "reviews.jsonl"))
