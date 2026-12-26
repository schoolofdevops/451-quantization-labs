#!/usr/bin/env bash
# Module 11 setup: check the llama.cpp tools, fetch the pinned checkpoint and converter (nothing is downloaded when
# module 8 already did), build the two GGUF files the lab compares (Q8_0 and Q4_K_M) into m11/work, write the request
# files the serving trace sends, and make the work folders. Safe to run again: files that are already right are kept.
# The F16 intermediate (about 994 MB) is only needed to build the other two; delete it after setup if you want the space.
# Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi
for tool in llama-cli llama-quantize llama-server llama-completion; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "setup: $tool is not on PATH; install llama.cpp as the Environment page shows, then run this again" >&2
    exit 2
  fi
done

HF_HUB_VERBOSITY=error uv run python shared/models/fetch.py qwen2.5-0.5b-instruct >/dev/null || exit 2
model=.cache/models/qwen2.5-0.5b-instruct/model.safetensors
bytes=$(wc -c < "$model" | tr -d ' ')
echo "model: qwen2.5-0.5b-instruct  ${bytes} bytes"
uv run python shared/models/get_converter.py .cache/llama.cpp-v1.2.0 || exit 2

mkdir -p m11/work/replies m11/work/report m11/work/traces || exit 2
Q8_BYTES=531073568
Q4_BYTES=397813280
size_of() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }
built=0
if [ "$(size_of m11/work/llm-q8_0.gguf)" != "$Q8_BYTES" ] || [ "$(size_of m11/work/llm-q4_k_m.gguf)" != "$Q4_BYTES" ]; then
  built=1
  if ! uv run python shared/models/build_gguf.py m11/work q8_0 q4_k_m; then
    echo "setup: the files differ from the pinned checksums (another processor or llama.cpp build); the lab checks sizes, so it goes on" >&2
    uv run python shared/models/build_gguf.py m11/work q8_0 q4_k_m --allow-mismatch || exit 2
  fi
fi
for pair in "llm-q8_0.gguf:$Q8_BYTES" "llm-q4_k_m.gguf:$Q4_BYTES"; do
  name=${pair%%:*}
  want=${pair##*:}
  got=$(wc -c < "m11/work/$name" | tr -d ' ')
  if [ "$got" != "$want" ]; then
    echo "setup: m11/work/$name is $got bytes, expected $want: delete m11/work/llm-*.gguf and run this again" >&2
    exit 2
  fi
  if [ "$built" = 0 ]; then echo "$name  $got bytes  (already in place)"; fi
done
uv run qk trace requests --out m11/work || exit 2
echo "setup: module 11 is ready"
