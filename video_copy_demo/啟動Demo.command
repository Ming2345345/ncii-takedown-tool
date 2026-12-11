#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "請先雙擊「安裝Mac.command」。"
  read -r -p "按 Enter 結束。"
  exit 1
fi
exec .venv/bin/python launch.py
