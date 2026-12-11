#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import cv2,numpy; print({"opencv":cv2.__version__,"numpy":numpy.__version__})'
