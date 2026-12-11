#!/usr/bin/env bash
# Target: inspected L4T 39.2.1, Python 3.12, ARM64; verify actual GPU execution.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m pip install 'torch==2.14.1' 'torchvision==0.29.1' --index-url https://download.pytorch.org/whl/cu132
.venv/bin/python - <<'PY'
import json
import torch
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable; do not silently report CPU as GPU success')
x = torch.randn(128, 128, device='cuda')
y = x @ x
torch.cuda.synchronize()
print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,
                  'gpu': torch.cuda.get_device_name(0), 'sum': y.sum().item()}))
PY
.venv/bin/python -m pip freeze > results/gpu-environment.txt
printf 'GPU_READY\n'
