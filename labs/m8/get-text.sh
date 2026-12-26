#!/usr/bin/env bash
# Optional section 1: download the WikiText-2 test text at its pinned revision (4.7 MB), check the zip's and the
# file's sha256 against pins.json, and keep wiki.test.raw in .cache/text/. Safe to run again.
# Exit codes: 0 ready, 2 could not do it.
set -u
cd "$(dirname "$0")/.." || exit 2
exec uv run python - <<'PY'
import hashlib, io, json, sys, urllib.request, zipfile
from pathlib import Path

pin = json.load(open("pins.json"))["datasets"]["wikitext-2-test"]
target = Path(".cache/text/wiki.test.raw")
expected = pin["files"]["wiki.test.raw"]
sha = lambda data: hashlib.sha256(data).hexdigest()
if target.is_file() and sha(target.read_bytes()) == expected:
    print(f"text: wiki.test.raw  {target.stat().st_size} bytes  sha256 {expected[:12]}  (already in place)")
    sys.exit(0)
try:
    data = urllib.request.urlopen(pin["source"], timeout=120).read()
except OSError as e:
    sys.exit(f"get-text: download failed: {e}")
if sha(data) != pin["revision"]:
    sys.exit("get-text: the zip does not match the sha256 in pins.json; nothing was kept")
with zipfile.ZipFile(io.BytesIO(data)) as z:
    name = next(n for n in z.namelist() if n.endswith("wiki.test.raw"))
    raw = z.read(name)
if sha(raw) != expected:
    sys.exit("get-text: wiki.test.raw does not match the sha256 in pins.json; nothing was kept")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(raw)
print(f"text: wiki.test.raw  {len(raw)} bytes  sha256 {expected[:12]}")
PY
