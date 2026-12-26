"""Download a pinned model into .cache/models/<key>/.

Usage (from the labs folder):  uv run python shared/models/fetch.py <key>

The repository, the revision and the list of files come from pins.json. Files that are already
present are not downloaded again. When the pin lists a sha256 for a file, the file is checked against
it, whether it was just downloaded or was already in the cache; a file that does not match is deleted.
The download is anonymous: no account or token is used.
Exit codes: 0 done, 2 could not do it.
"""

import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

LABS = Path(__file__).resolve().parents[2]


def verify(target, name, expected):
    """True when the file's sha256 equals `expected` (or there is nothing to compare with)."""
    if expected is None:
        return True
    return hashlib.sha256((target / name).read_bytes()).hexdigest() == expected


def main(argv):
    if len(argv) != 1:
        print("usage: fetch.py <model key from pins.json>", file=sys.stderr)
        return 2
    models = json.loads((LABS / "pins.json").read_text())["models"]
    if argv[0] not in models:
        print(f"fetch: no model '{argv[0]}' in pins.json (known: {', '.join(sorted(models))})", file=sys.stderr)
        return 2
    model = models[argv[0]]
    target = LABS / ".cache" / "models" / argv[0]
    try:
        for name in model["files"]:
            hf_hub_download(model["repo"], name, revision=model["revision"], local_dir=target, token=False)
            if not verify(target, name, model.get("sha256", {}).get(name)):
                (target / name).unlink()
                print(f"fetch: {name} does not match the sha256 in pins.json; it was deleted, run this again",
                      file=sys.stderr)
                return 2
            print(f"ready  {(target / name).relative_to(LABS)}  {(target / name).stat().st_size} bytes")
    except Exception as e:  # network, disk, a file that left the repository
        print(f"fetch: download failed: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
