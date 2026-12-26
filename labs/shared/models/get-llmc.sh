#!/usr/bin/env bash
# Used by module 9 (optional section 2) and module 12: build the llm-compressor environment in .cache/llmc-0.16.0/.venv (about 1 GB on macOS, 63 s on the
# course machine). It cannot share the kit's environment or module 8's converter environment: it needs torch 2.15.0.
# On Linux the PyTorch wheel on PyPI pulls in CUDA packages, so the CPU wheel index is added. That index also holds
# old copies of other packages (requests 2.28.1), and uv stops at the first index that has a package, so the install
# failed with "llmcompressor>=0.16.0 depends on requests>=2.32.2" (Linux x86-64, 2026-12-25). The index strategy
# lets uv take the best version from both indexes; the constraints file still pins torch. Safe to run again.
# Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/../.." || exit 2
if ! command -v uv >/dev/null 2>&1; then
  echo "get-llmc: uv is not installed; see the Environment page" >&2
  exit 2
fi
dest=.cache/llmc-0.16.0
if [ -x "$dest/.venv/bin/python" ] && [ -f "$dest/.ready" ]; then
  echo "llm-compressor: 0.16.0  $(du -sm "$dest" | cut -f1) MB  (already in place)"
  exit 0
fi
extra=""
[ "$(uname -s)" = "Linux" ] && extra="https://download.pytorch.org/whl/cpu"
uv venv --quiet --python 3.12 "$dest/.venv" || exit 2
uv pip install --quiet --python "$dest/.venv/bin/python" -c m9/llmc-constraints.txt \
  ${extra:+--extra-index-url "$extra" --index-strategy unsafe-best-match} llmcompressor==0.16.0 || exit 2
touch "$dest/.ready"
echo "llm-compressor: 0.16.0  $(du -sm "$dest" | cut -f1) MB"
