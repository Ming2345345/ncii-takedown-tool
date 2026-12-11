#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Avoid simultaneous pip mutations of the same virtual environment.
for attempt in $(seq 1 120); do
    if test -f .portable-ready; then break; fi
    sleep 5
done
test -f .portable-ready
bash scripts/setup_gpu.sh > gpu-setup.log 2>&1
for attempt in $(seq 1 120); do
    if test -f data/manifest.json; then break; fi
    sleep 5
done
test -f data/manifest.json
.venv/bin/python scripts/run_experiment.py --method ResNet18 > resnet-run.log 2>&1
printf 'RESNET_PIPELINE_READY\n'
