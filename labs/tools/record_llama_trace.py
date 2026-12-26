"""Record a llama.cpp run as a supplied trace folder (a log, a manifest and SHA256SUMS), the way m12/supplied/traces/ was made.

Usage (from the labs folder):
    uv run python tools/record_llama_trace.py <model.gguf> <out folder> --device apple-m4-gpu|cpu [--prompt-tokens N]

Runs `llama-completion` with `-lv 5` and the scheduler dump (`GGML_SCHED_DEBUG=2`, the only variable added to the scrubbed
environment), trims the log to the lines `qk audit` reads (tools/trim_llama_trace.py), and writes manifest.json and SHA256SUMS.
`--device cpu` adds `-dev none`; `apple-m4-gpu` leaves the default device, which is the Metal GPU on an Apple silicon Mac.
"""

import argparse
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from quantkit.audit import sha256_file                               # noqa: E402
from quantkit.audit.run import SENTENCE                              # noqa: E402
from quantkit.audit.stored import gguf_table_sha256                  # noqa: E402
from quantkit.measure.gguf_info import read_gguf                     # noqa: E402
from quantkit.measure.llama import llama_version, require_program, scrubbed_env   # noqa: E402
from trim_llama_trace import trim                                    # noqa: E402

NAMES = {"apple-m4-gpu": "Apple M4", "cpu": "this machine's CPU"}


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf")
    parser.add_argument("out")
    parser.add_argument("--device", required=True, choices=sorted(NAMES))
    parser.add_argument("--prompt-tokens", type=int, default=None)
    args = parser.parse_args(argv)
    gguf, out = Path(args.gguf), Path(args.out)
    if not gguf.is_file():
        print(f"record: {gguf} not found", file=sys.stderr)
        return 2
    prompt = " ".join([SENTENCE] * (args.prompt_tokens // 10)) if args.prompt_tokens else "The capital of France is"
    flags = ["-n", "1", "-c", "512", "-t", "4", "--temp", "0", "-lv", "5", "-no-cnv"]
    if args.device == "cpu":
        flags += ["-dev", "none", "-lm", "none"]
    env = scrubbed_env()
    env["GGML_SCHED_DEBUG"] = "2"
    done = subprocess.run([require_program("llama-completion"), "-m", str(gguf), "-p", prompt] + flags,
                          capture_output=True, text=True, env=env, timeout=900)
    if done.returncode != 0:
        print(f"record: llama-completion exited with {done.returncode}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.txt").write_text(trim(done.stdout + "\n" + done.stderr))
    version = llama_version()
    manifest = {
        "captured": datetime.date.today().isoformat(),
        "device": {"id": args.device, "name": NAMES[args.device], "os": f"{platform.system()} {platform.release()}",
                   "machine": platform.machine()},
        "runtime": {"name": "llama.cpp", "version": version["version"], "build": version["build"],
                    "flags": flags + ["GGML_SCHED_DEBUG=2"]},
        "prompt_tokens": args.prompt_tokens,
        "artifact": {"name": gguf.name, "sha256": sha256_file(gguf), "tensor_table_sha256": gguf_table_sha256(read_gguf(gguf))},
        "trimmed_with": "tools/trim_llama_trace.py",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(sums)
    print(f"recorded {out}  log {(out / 'log.txt').stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
