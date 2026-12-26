#!/usr/bin/env bash
# Module 9 keeps its own command; the script lives in shared/models because module 12 uses it too.
exec bash "$(dirname "$0")/../shared/models/get-llmc.sh" "$@"
