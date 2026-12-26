#!/usr/bin/env bash
# Module 4 setup: fetch the classifier at its pinned revision (nothing is downloaded when it is already
# there), cut one real layer out of it together with one real input, and create the folders you work in.
# Safe to run again. Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi

uv run python shared/models/fetch.py classifier || exit 2
uv run python shared/models/extract_layer.py classifier m4/supplied/classifier-layer.npz --activations || exit 2
mkdir -p m4/starter m4/work || exit 2
echo "setup: module 4 is ready"
