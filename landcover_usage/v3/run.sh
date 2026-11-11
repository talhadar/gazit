#!/usr/bin/env bash
# Run from anywhere:  v3/run.sh [composite.tif] [--port N]
cd "$(dirname "$0")/.." && PYTHONPATH=v3/src exec uv run python -m landcover_v3 "$@"
