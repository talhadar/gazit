@echo off
rem Windows launcher:  ui\run.cmd [--port 8765] [--open]
cd /d "%~dp0.."
set "PYTHONPATH=ui\src;v2\src"
uv run --group ui python -m landcover_ui %*
