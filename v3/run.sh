#!/usr/bin/env bash
# Run from anywhere:  v3/run.sh composites check
cd "$(dirname "$0")/.." && exec uv run --project v3 landcover-v3 "$@"
