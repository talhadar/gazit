#!/usr/bin/env bash
# Run from anywhere:  ui/run.sh [--port 8765] [--open]
cd "$(dirname "$0")/.." && PYTHONPATH=ui/src:v2/src exec uv run --group ui python -m landcover_ui "$@"
