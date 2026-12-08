#!/usr/bin/env bash
# Run from anywhere:  v3/run-ui.sh [--port 8766] [--open]
cd "$(dirname "$0")/.." && exec uv run --project v3 --group ui python -m landcover_v3_ui "$@"
