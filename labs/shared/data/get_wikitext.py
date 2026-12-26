"""Download the pinned WikiText-2 zip and keep one file of it in .cache/text/.

Usage (from the labs folder):  uv run python shared/data/get_wikitext.py <file name, for example wiki.train.raw>

The zip's URL and sha256 and the file's sha256 come from the `wikitext-2-test` entry of pins.json (the train entry
names the same zip). The zip (4.7 MB) is checked before anything is read from it, and the kept file is checked
against its own sha256. Nothing is kept when a check fails. A file already in place with the right hash is not
downloaded again. Exit codes: 0 ready, 2 could not do it.
"""

import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

LABS = Path(__file__).resolve().parents[2]


class GetError(Exception):
    pass


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def keep(data, name, pin, folder):
    """Check the zip `data` against pin["revision"], extract `name`, check it against pin["files"][name], write it."""
    if _sha(data) != pin["revision"]:
        raise GetError("the zip does not match the sha256 in pins.json; nothing was kept")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        found = [n for n in z.namelist() if n.endswith("/" + name) or n == name]
        if not found:
            raise GetError(f"{name} is not in the zip")
        raw = z.read(found[0])
    if _sha(raw) != pin["files"][name]:
        raise GetError(f"{name} does not match the sha256 in pins.json; nothing was kept")
    target = Path(folder) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return target


def main(argv):
    if len(argv) != 1:
        print("usage: get_wikitext.py <file name>", file=sys.stderr)
        return 2
    name = argv[0]
    datasets = json.loads((LABS / "pins.json").read_text())["datasets"]
    key = "wikitext-2-train" if "train" in name else "wikitext-2-test"
    pin = datasets[key]
    if name not in pin["files"]:
        print(f"get_wikitext: pins.json lists no file {name} for {key}", file=sys.stderr)
        return 2
    folder = LABS / ".cache" / "text"
    target = folder / name
    if target.is_file() and _sha(target.read_bytes()) == pin["files"][name]:
        print(f"text: {name}  {target.stat().st_size} bytes  sha256 {pin['files'][name][:12]}  (already in place)")
        return 0
    try:
        data = urllib.request.urlopen(pin["source"], timeout=120).read()
        target = keep(data, name, pin, folder)
    except (OSError, GetError) as e:
        print(f"get_wikitext: {e}", file=sys.stderr)
        return 2
    print(f"text: {name}  {target.stat().st_size} bytes  sha256 {pin['files'][name][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
