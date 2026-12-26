"""Build the course's GGUF files from the pinned checkpoint.

Usage (from the labs folder):  uv run python shared/models/build_gguf.py <out dir> <type>... [options]

Converts the checkpoint to F16 with the converter that `get_converter.py` set up, quantizes each type with
`llama-quantize`, and checks every file against the sha256 in pins.json (models[<key>]["gguf"][<type>]).
Files are named llm-<type>.gguf. A file that already matches its pinned sha256 is not built again. A type with
no pinned sha256 is built and its sha256 printed.
A mismatch exits 2 and names the file: the bytes depend on the llama.cpp version, the converter environment and
the processor, so --allow-mismatch turns the mismatch into a warning for a machine that differs from the one
the pins were captured on.
Types: f16 q8_0 q6_k q5_k_m q4_k_m q3_k_m q2_k.
Exit codes: 0 done, 2 could not do it, or a file does not match.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[2]
MODEL_KEY = "qwen2.5-0.5b-instruct"
TYPES = ("f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k")


class BuildError(Exception):
    pass


def _env():
    return {k: os.environ[k] for k in ("HOME", "PATH", "TERM", "LANG") if k in os.environ}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _run(command):
    run = subprocess.run(command, capture_output=True, text=True, env=_env())
    if run.returncode != 0:
        last = next((l for l in reversed((run.stdout + run.stderr).splitlines()) if l.strip()), "")
        raise BuildError(f"{Path(command[0]).name} failed with exit code {run.returncode}: {last}")


def _pinned(pins_path, key):
    try:
        return json.loads(Path(pins_path).read_text())["models"][key].get("gguf", {})
    except (OSError, KeyError, ValueError):
        raise BuildError(f"{pins_path} has no models['{key}']")


def main(argv):
    parser = argparse.ArgumentParser(prog="build_gguf.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("types", nargs="+")
    parser.add_argument("--model", default=MODEL_KEY, help="a model key from pins.json")
    parser.add_argument("--converter", default=str(LABS / ".cache" / "llama.cpp-v1.2.0"))
    parser.add_argument("--checkpoint", default=None, help="the checkpoint folder (default .cache/models/<model>)")
    parser.add_argument("--pins", default=str(LABS / "pins.json"))
    parser.add_argument("--allow-mismatch", action="store_true", help="warn instead of failing on a sha256 mismatch")
    args = parser.parse_args(argv)
    try:
        wanted = [t.lower() for t in args.types]
        unknown = [t for t in wanted if t not in TYPES]
        if unknown:
            raise BuildError(f"unknown type {', '.join(unknown)} (known: {', '.join(TYPES)})")
        converter = Path(args.converter)
        script, python = converter / "convert_hf_to_gguf.py", converter / ".venv" / "bin" / "python"
        if not script.is_file() or not python.exists():
            raise BuildError(f"no converter in {converter}: run `uv run python shared/models/get_converter.py "
                             f"{converter}` first")
        checkpoint = Path(args.checkpoint) if args.checkpoint else LABS / ".cache" / "models" / args.model
        if not checkpoint.is_dir():
            raise BuildError(f"no checkpoint in {checkpoint}: run `uv run python shared/models/fetch.py {args.model}`")
        quantize = shutil.which("llama-quantize")
        if quantize is None and any(t != "f16" for t in wanted):
            raise BuildError("llama-quantize not found on PATH: install llama.cpp (see the Environment page)")
        pinned = _pinned(args.pins, args.model)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        mismatches = []
        for kind in dict.fromkeys(["f16", *wanted]):
            target = out / f"llm-{kind}.gguf"
            expected = pinned.get(kind)
            if target.is_file() and expected and _sha256(target) == expected:
                digest = expected
            else:
                if kind == "f16":
                    _run([str(python), str(script), str(checkpoint), "--outtype", "f16", "--outfile", str(target)])
                else:
                    _run([quantize, str(out / "llm-f16.gguf"), str(target), kind.upper()])
                digest = _sha256(target)
            if kind not in wanted:
                continue
            if expected is None:
                print(f"{target.name}  {target.stat().st_size} bytes  no sha256 pinned; sha256 {digest}")
            elif digest == expected:
                print(f"{target.name}  {target.stat().st_size} bytes  sha256 {digest[:12]} matches pins.json")
            else:
                mismatches.append(f"{target.name}: sha256 {digest[:12]} does not match pins.json ({expected[:12]})")
        for line in mismatches:
            hint = ("the bytes depend on the llama.cpp version, the converter environment and the processor; "
                    "compare the tensor tables with `qk gguf` before treating this as an error")
            if args.allow_mismatch:
                print(f"build_gguf: warning: {line}; {hint}", file=sys.stderr)
            else:
                print(f"build_gguf: {line}; {hint}", file=sys.stderr)
        if mismatches and not args.allow_mismatch:
            return 2
    except BuildError as e:
        print(f"build_gguf: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
