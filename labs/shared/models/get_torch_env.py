"""Give a module its own torch environment.

Usage (from the labs folder):
    uv run python shared/models/get_torch_env.py <dest> --constraints FILE [--packages P ...]

Builds <dest>/.venv with `uv venv --python 3.12` and `uv pip install` of the packages under the constraints file
(by default every package the file names), then writes <dest>/.ready: a JSON file with the versions the
environment itself reports, the quantized engine torch chose, the platform and the sha256 of the constraints file.
A second run with the same constraints does nothing; a changed constraints file rebuilds the environment. On Linux the
PyTorch CPU wheel index is added, because the default torch wheel there pulls in CUDA packages. The versions live in
the module's constraints file and never in labs/uv.lock. The installer children get HOME, PATH, TERM and LANG only.
Exit codes: 0 done, 2 could not do it.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

READY = ".ready"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
INSTALL_TIMEOUT = 3600           # the cold install of torch took 11 min 35 s on the course connection


class EnvError(Exception):
    pass


def _env():
    return {k: os.environ[k] for k in ("HOME", "PATH", "TERM", "LANG") if k in os.environ}


def _names(text):
    """Package names a constraints file pins, in file order."""
    names = []
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*[=<>~!]", line)
        if m:
            names.append(m.group(1))
    return names


def _run(command, timeout=None):
    run = subprocess.run(command, capture_output=True, text=True, env=_env(), timeout=timeout)
    if run.returncode != 0:
        last = next((l for l in reversed((run.stdout + run.stderr).splitlines()) if l.strip()), "")
        raise EnvError(f"`{' '.join(command[:3])} ...` failed with exit code {run.returncode}: {last}")
    return run.stdout


def _size_mb(folder):
    total = sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file() and not p.is_symlink())
    return total / 1_000_000


def _line(ready, size):
    shown = [f"{n} {ready['versions'][n]}" for n in ("torch", "torchao", "bitsandbytes", "peft") if n in ready["versions"]]
    return "  ".join(shown + [f"engine {ready['engine']}"] * (ready.get("engine") not in (None, "none")) + [f"{size:.0f} MB"])


def probe(names):
    """Runs inside the new environment: the installed versions and torch's quantized engine."""
    import importlib.metadata as metadata
    found = {name: metadata.version(name) for name in names}
    engine = None
    try:
        import torch
        engine = torch.backends.quantized.engine
    except Exception:
        pass
    print(json.dumps({"versions": found, "engine": engine, "platform": platform.platform(terse=True)}))


def build(dest, constraints, packages=None):
    dest, constraints = Path(dest), Path(constraints)
    if not constraints.is_file():
        raise EnvError(f"file not found: {constraints}")
    text = constraints.read_text()
    digest = hashlib.sha256(text.encode()).hexdigest()
    names = packages or _names(text)
    if not names:
        raise EnvError(f"{constraints.name} pins no package")
    python = dest / ".venv" / "bin" / "python"
    ready = dest / READY
    if ready.is_file() and python.exists() and json.loads(ready.read_text()).get("constraints_sha256") == digest:
        found = json.loads(ready.read_text())
        print(f"{_line(found, _size_mb(dest))}  (already in place)")
        return
    dest.mkdir(parents=True, exist_ok=True)
    ready.unlink(missing_ok=True)
    shutil.rmtree(dest / ".venv", ignore_errors=True)
    _run(["uv", "venv", "--python", "3.12", str(dest / ".venv")])
    extra = ["--extra-index-url", CPU_INDEX] if sys.platform.startswith("linux") else []
    _run(["uv", "pip", "install", "--python", str(python), "-c", str(constraints), *extra, *names],
         timeout=INSTALL_TIMEOUT)
    found = json.loads(_run([str(python), "-I", str(Path(__file__).resolve()), "--probe", *names]))
    found["constraints_sha256"] = digest
    ready.write_text(json.dumps(found, indent=2) + "\n")
    print(_line(found, _size_mb(dest)))


def main(argv):
    if argv[:1] == ["--probe"]:
        probe(argv[1:])
        return 0
    parser = argparse.ArgumentParser(prog="get_torch_env.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("dest")
    parser.add_argument("--constraints", required=True, help="a file of name==version lines")
    parser.add_argument("--packages", nargs="+", default=None, help="install these instead of every pinned name")
    args = parser.parse_args(argv)
    try:
        build(args.dest, args.constraints, args.packages)
    except (EnvError, subprocess.TimeoutExpired, OSError) as e:
        print(f"get_torch_env: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
