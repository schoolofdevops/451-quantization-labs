"""Fetch the llama.cpp converter and give it its own Python environment.

Usage (from the labs folder):  uv run python shared/models/get_converter.py <dest> [--pins FILE] [--archive FILE]

The source archive, its sha256 and the paths to keep come from the `source` block of tools["llama.cpp"] in
pins.json. The archive is checked against its sha256 before anything is extracted; only the kept paths are
extracted, the archive is deleted (a file given with --archive is not), and <dest>/.venv is built with
`uv venv --python 3.12` and `uv pip install` of the converter's requirements under a constraints file.
A second run with the same pins does nothing. The converter's packages (torch and others) stay in <dest>/.venv:
they are not added to the course environment.
Exit codes: 0 done, 2 could not do it.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

LABS = Path(__file__).resolve().parents[2]
REQUIREMENTS = "requirements/requirements-convert_hf_to_gguf.txt"
READY = ".ready"
# Versions the converter environment resolved when the course was built (planning/modules/m8/probes/out/04).
# They keep the converter's output the same from one learner to the next; the pins file holds the archive.
CONSTRAINTS = """\
gguf==0.19.0
numpy==2.2.6
protobuf==4.25.9
safetensors==0.8.0
sentencepiece==0.2.3
tokenizers==0.22.2
torch==2.11.0
transformers==4.57.6
huggingface-hub==0.36.2
"""


class FetchError(Exception):
    pass


def _env():
    return {k: os.environ[k] for k in ("HOME", "PATH", "TERM", "LANG") if k in os.environ}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _source(pins_path):
    import json
    try:
        pins = json.loads(Path(pins_path).read_text())
        source = pins["tools"]["llama.cpp"]["source"]
        version = pins["tools"]["llama.cpp"]["version"]
    except (OSError, KeyError, ValueError):
        raise FetchError(f"{pins_path} has no tools['llama.cpp']['source'] block (url, sha256, keep)")
    if not source.get("sha256"):
        raise FetchError("the pinned llama.cpp source has no sha256: add the archive's sha256 to pins.json")
    return source, version


def _download(url, target):
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as out:
        shutil.copyfileobj(response, out)


def _wanted(relative, keep):
    return any(relative == k.rstrip("/") or (k.endswith("/") and relative.startswith(k)) for k in keep)


def _extract(archive, dest, keep):
    """Extract the kept paths, without the archive's top folder. Refuses any path that leaves `dest`."""
    dest = Path(dest).resolve()
    with tarfile.open(archive) as tar:
        members = []
        for member in tar.getmembers():
            parts = Path(member.name).parts
            relative = "/".join(parts[1:])
            if not relative or not _wanted(relative, keep):
                continue
            target = (dest / relative).resolve()
            if dest not in target.parents and target != dest:
                raise FetchError(f"the archive holds a path that leaves the destination: {member.name}")
            if member.issym() or member.islnk():
                raise FetchError(f"the archive holds a link in a kept path: {member.name}")
            member.name = relative
            members.append(member)
        for member in members:
            tar.extract(member, dest, filter="data")


def _run(command):
    run = subprocess.run(command, capture_output=True, text=True, env=_env())
    if run.returncode != 0:
        last = next((l for l in reversed((run.stdout + run.stderr).splitlines()) if l.strip()), "")
        raise FetchError(f"`{' '.join(command[:3])} ...` failed with exit code {run.returncode}: {last}")


def _size_mb(folder):
    total = sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file() and not p.is_symlink())
    return total / 1_000_000


def main(argv):
    parser = argparse.ArgumentParser(prog="get_converter.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("dest")
    parser.add_argument("--pins", default=str(LABS / "pins.json"))
    parser.add_argument("--archive", default=None, help="use this local archive instead of downloading")
    args = parser.parse_args(argv)
    dest = Path(args.dest)
    try:
        source, version = _source(args.pins)
        ready = dest / READY
        if ready.is_file() and ready.read_text().strip() == source["sha256"] and (dest / ".venv" / "bin" / "python").exists():
            print(f"converter: llama.cpp v{version}  {_size_mb(dest):.0f} MB  (already in place)")
            return 0
        dest.mkdir(parents=True, exist_ok=True)
        downloaded = None
        if args.archive:
            archive = Path(args.archive)
            if not archive.is_file():
                raise FetchError(f"file not found: {archive}")
        else:
            handle, name = tempfile.mkstemp(suffix=".tar.gz", dir=dest)
            os.close(handle)
            archive = downloaded = Path(name)
            try:
                _download(source["url"], archive)
            except OSError as e:
                raise FetchError(f"download failed: {e}")
        try:
            if _sha256(archive) != source["sha256"]:
                raise FetchError(f"the archive's sha256 does not match pins.json (expected {source['sha256'][:12]}...); "
                                 "it was not extracted")
            _extract(archive, dest, source.get("keep", []))
        finally:
            if downloaded is not None:
                downloaded.unlink(missing_ok=True)
        if not (dest / REQUIREMENTS).is_file():
            raise FetchError(f"the archive has no {REQUIREMENTS}")
        constraints = dest / "constraints.txt"
        constraints.write_text(CONSTRAINTS)
        _run(["uv", "venv", "--python", "3.12", str(dest / ".venv")])
        _run(["uv", "pip", "install", "--python", str(dest / ".venv" / "bin" / "python"), "-r",
              str(dest / REQUIREMENTS), "-c", str(constraints)])
        ready.write_text(source["sha256"] + "\n")
    except FetchError as e:
        print(f"get_converter: {e}", file=sys.stderr)
        return 2
    print(f"converter: llama.cpp v{version}  {_size_mb(dest):.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
