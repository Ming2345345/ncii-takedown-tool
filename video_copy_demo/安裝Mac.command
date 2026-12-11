#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for candidate in python3.12 python3.11 python3.10; do
  if command -v "$candidate" >/dev/null 2>&1; then
    exec "$candidate" install.py
  fi
done
if command -v uv >/dev/null 2>&1; then
  python_path="$(uv python find 3.12)"
  exec "$python_path" install.py
fi
echo "請先安裝 Python 3.12（https://www.python.org/downloads/），再執行本檔案。"
read -r -p "按 Enter 結束。"
exit 1
