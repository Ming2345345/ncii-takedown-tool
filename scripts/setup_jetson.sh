#!/usr/bin/env bash
# Run after sudo -v in the same remote terminal. No system upgrade or reboot.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results logs
sudo -n apt-get install -y --no-install-recommends ffmpeg
bash scripts/setup_baseline.sh
.venv/bin/python -m pip freeze > results/baseline-environment.txt
printf 'BASELINE_READY\n'
