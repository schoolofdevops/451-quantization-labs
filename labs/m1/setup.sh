#!/usr/bin/env bash
# Module 1 setup: fetch the classifier at its pinned revision, in two precisions.
# Safe to run again; files already present are not downloaded twice.
# Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi

uv run python shared/models/fetch.py classifier || exit 2
mkdir -p m1/work/report || exit 2
echo "setup: module 1 is ready"
