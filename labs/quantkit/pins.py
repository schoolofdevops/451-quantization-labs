"""pins.json is the only place a version or a model revision is written."""

import hashlib
import json
from pathlib import Path


class KitError(Exception):
    """The kit could not do its job (exit code 2)."""


def find_labs_root(start=None):
    """Walk up from `start` (default: the current folder) to the folder that holds pins.json."""
    here = Path(start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        if (folder / "pins.json").is_file():
            return folder
    raise KitError("pins.json not found: run this command from the labs folder")


def load_pins(labs_root):
    return json.loads((Path(labs_root) / "pins.json").read_text())


def verify_model_file(labs_root, key):
    """For a model committed as a file (its revision is the file's sha256), check the file.

    Returns True when it matches, None when the pin names a commit instead. Raises KitError when the
    file is missing or its hash differs.
    """
    model = load_pins(labs_root)["models"][key]
    if len(model["revision"]) != 64:
        return None
    path = Path(labs_root) / "shared" / "models" / model["files"][0]
    if not path.is_file():
        raise KitError(f"model file {path.name} is missing from shared/models")
    if hashlib.sha256(path.read_bytes()).hexdigest() != model["revision"]:
        raise KitError(f"{path.name} does not match the sha256 in pins.json; restore the committed file")
    return True
