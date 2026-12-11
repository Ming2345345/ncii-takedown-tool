#!/usr/bin/env python3
"""Read-only Jetson inventory. No installs, downloads or configuration changes."""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def read(path):
    try:
        return Path(path).read_text().replace("\x00", "").strip()
    except OSError:
        return None


def run(argv, timeout=20):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return {"exit_code": result.returncode,
                "stdout": result.stdout.strip()[-6000:],
                "stderr": result.stderr.strip()[-1500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def main():
    report = {
        "schema_version": 1,
        "machine": platform.machine(),
        "model": read("/proc/device-tree/model"),
        "l4t": read("/etc/nv_tegra_release"),
        "os_release": read("/etc/os-release"),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cuda_version": read("/usr/local/cuda/version.json"),
    }
    mem = read("/proc/meminfo")
    report["memory"] = [line for line in (mem or "").splitlines()
                        if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:"))]
    disk = shutil.disk_usage(Path.home())
    report["home_disk_gib"] = {"total": round(disk.total / 2**30, 2),
                                "free": round(disk.free / 2**30, 2)}
    packages = ["nvidia-jetpack", "nvidia-l4t-core", "libnvinfer10",
                "libnvinfer8", "python3-libnvinfer"]
    report["packages"] = run(["dpkg-query", "-W", "-f=${Package} ${Version}\n", *packages])
    report["power_mode"] = run(["nvpmodel", "-q"])
    report["tools"] = {tool: shutil.which(tool) for tool in
                       ["ffmpeg", "ffprobe", "gst-launch-1.0", "trtexec", "tegrastats"]}
    report["trtexec_default_path"] = Path("/usr/src/tensorrt/bin/trtexec").exists()
    report["gstreamer"] = {}
    for plugin in ["nvv4l2decoder", "nvvidconv", "appsink"]:
        result = run(["gst-inspect-1.0", plugin])
        report["gstreamer"][plugin] = {"available": result.get("exit_code") == 0,
                                        "error": result.get("error") or result.get("stderr")}
    # Separate processes isolate optional libraries and bound hangs during import.
    probes = {
        "torch": "import torch; print({'version':torch.__version__, 'cuda_build':torch.version.cuda, 'cuda_available':torch.cuda.is_available(), 'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})",
        "torchvision": "import torchvision; print(torchvision.__version__)",
        "tensorrt": "import tensorrt; print(tensorrt.__version__)",
        "opencv": "import cv2; print(cv2.__version__); print('\\n'.join(x.strip() for x in cv2.getBuildInformation().splitlines() if any(k in x for k in ['GStreamer:', 'FFMPEG:', 'NVIDIA CUDA:'])))",
    }
    report["python_libraries"] = {name: run([sys.executable, "-B", "-c", code])
                                   for name, code in probes.items()}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    raise SystemExit(main())
