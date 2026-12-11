#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GRADIO_SERVER_NAME="${GRADIO_SERVER_NAME:-127.0.0.1}"
export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-7860}"
export GRADIO_SHARE=0
export GRADIO_ANALYTICS_ENABLED=False
exec .venv/bin/python -u video_copy_demo/app.py
