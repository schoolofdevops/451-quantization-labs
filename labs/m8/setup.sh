#!/usr/bin/env bash
# Module 8 setup: check the llama.cpp tools, fetch the pinned checkpoint (sha256 checked), fetch the pinned
# llama.cpp converter into its own environment, and make the work folders. Safe to run again: a second run
# downloads nothing. Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi
for tool in llama-cli llama-quantize llama-server llama-bench llama-completion; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "setup: $tool is not on PATH; install llama.cpp as the Environment page shows, then run this again" >&2
    exit 2
  fi
done

HF_HUB_VERBOSITY=error uv run python shared/models/fetch.py qwen2.5-0.5b-instruct >/dev/null || exit 2
model=.cache/models/qwen2.5-0.5b-instruct/model.safetensors
bytes=$(wc -c < "$model" | tr -d ' ')
sha=$(uv run python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$model") || exit 2
echo "model: qwen2.5-0.5b-instruct  ${bytes} bytes  sha256 ${sha:0:12}"

uv run python shared/models/get_converter.py .cache/llama.cpp-v1.2.0 || exit 2
mkdir -p m8/work/replies m8/work/report || exit 2
echo "setup: module 8 is ready"
