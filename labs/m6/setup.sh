#!/usr/bin/env bash
# Module 6 setup: download the pinned MiniLM encoder and its tokenizer (about 90.9 MB the first time;
# nothing is downloaded when they are already cached), check both files against their sha256 in
# pins.json, check the committed FAQ files, and create the work folder.
# The download is anonymous: no account or token is used.
# Safe to run again. Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi

uv run python shared/models/fetch.py minilm || exit 2
uv run python - <<'PY' || exit 2
import sys
sys.path.insert(0, "shared/data")
import faq
from pathlib import Path
root = Path(".").resolve()
try:
    docs, queries = faq.load(root)
    faq.load_reviews(root)
except faq.DataError as e:
    print(f"setup: {e}", file=sys.stderr)
    sys.exit(2)
print(f"data: {len(docs)} FAQ documents, {len(queries)} judged queries  sha256 match pins.json")
PY
mkdir -p m6/work || exit 2
echo "setup: module 6 is ready"
