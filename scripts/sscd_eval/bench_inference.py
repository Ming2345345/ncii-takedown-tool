"""Mac（MPS / CPU）與 Jetson（CUDA / CPU）單張原始 float32 推論耗時與記憶體實測腳本。

特色：
- 每個（模型 × 裝置）組合皆在獨立子程序執行，避免記憶體殘留互相干擾。
- 嚴格使用原始 float32（不量化、不轉 FP16／INT8／TensorRT）。
- 同時量測「純模型前向耗時」與「單張端到端（前處理＋搬移＋前向＋回傳向量）耗時」，暖機後取中位數與 p95。
- 僅相依 torch、torchvision、opencv、pillow、numpy（Jetson 無須安裝額外套件）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from dinov2_standalone import load_dinov2_vits14  # noqa: E402


def _current_rss_mb() -> float:
    """回傳目前行程 RSS（MiB），同時支援 Linux (/proc) 與 macOS (psutil / ps)。"""
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    try:
        import psutil  # type: ignore
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return round(int(out) / 1024.0, 2)


def _peak_rss_mb() -> float:
    """回傳行程歷史峰值 RSS（MiB）。macOS ru_maxrss 為 bytes，Linux 為 KiB。"""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _summarize_ms(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    n = len(s)
    p95_idx = min(n - 1, max(0, int(round(0.95 * (n - 1)))))
    return {
        "n": n,
        "median_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[p95_idx], 2),
        "mean_ms": round(statistics.mean(s), 2),
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_sample_images(images_dir: Path, limit: int = 20) -> list[tuple[str, Image.Image, np.ndarray]]:
    paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:limit]
    assert paths, f"No images found in {images_dir}"
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.load()
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        out.append((p.name, im, bgr))
    return out


def bench_neural_single(
    model_key: str,
    models_dir: Path,
    images_dir: Path,
    device_str: str,
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        return {"model": model_key, "device": device_str, "skipped": True, "reason": "CUDA unavailable"}
    if device.type == "mps" and not torch.backends.mps.is_available():
        return {"model": model_key, "device": device_str, "skipped": True, "reason": "MPS unavailable"}

    samples = _load_sample_images(images_dir, limit=20)
    rss_before = _current_rss_mb()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    if model_key == "SSCD-ResNet50":
        wpath = models_dir / "sscd_disc_mixup.torchscript.pt"
        model = torch.jit.load(str(wpath), map_location=device).eval()
        img_size = 320
        embed_dim = 512
        param_count = sum(p.numel() for p in model.parameters())
    elif model_key == "SSCD-ResNeXt101":
        wpath = models_dir / "sscd_disc_large.torchscript.pt"
        model = torch.jit.load(str(wpath), map_location=device).eval()
        img_size = 320
        embed_dim = 1024
        param_count = sum(p.numel() for p in model.parameters())
    elif model_key == "DINOv2-ViT-S14":
        wpath = models_dir / "dinov2_vits14_pretrain.pth"
        model = load_dinov2_vits14(wpath, device=device)
        img_size = 224
        embed_dim = 384
        param_count = sum(p.numel() for p in model.parameters())
    else:
        raise ValueError(f"Unknown model_key: {model_key}")
    _sync(device)
    load_s = time.perf_counter() - t_load0
    rss_after_load = _current_rss_mb()

    tfm = transforms.Compose([
        transforms.Resize([img_size, img_size], interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 驗證原始 float32 精度
    x0 = tfm(samples[0][1]).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        y0 = model(x0)
    assert x0.dtype == torch.float32 and y0.dtype == torch.float32, f"Not float32: {x0.dtype}, {y0.dtype}"
    assert y0.shape[-1] == embed_dim

    # Warmup（端到端）
    with torch.no_grad():
        for i in range(warmup):
            im = samples[i % len(samples)][1]
            x = tfm(im).unsqueeze(0).to(device=device, dtype=torch.float32)
            out = model(x)
            _ = out.cpu().numpy()
            _sync(device)

    # 1) 單張端到端耗時（前處理 Resize/Normalize + H2D + float32 forward + D2H）
    e2e_ms: list[float] = []
    with torch.no_grad():
        for i in range(runs):
            im = samples[i % len(samples)][1]
            _sync(device)
            t0 = time.perf_counter()
            x = tfm(im).unsqueeze(0).to(device=device, dtype=torch.float32)
            out = model(x)
            _ = torch.nn.functional.normalize(out, p=2, dim=-1).cpu().numpy()
            _sync(device)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2) 純模型前向耗時（張量已在裝置上，量測純推論算力）
    pre_tensors = [tfm(im).unsqueeze(0).to(device=device, dtype=torch.float32) for _, im, _ in samples[:10]]
    fwd_ms: list[float] = []
    with torch.no_grad():
        for i in range(runs):
            x = pre_tensors[i % len(pre_tensors)]
            _sync(device)
            t0 = time.perf_counter()
            _ = model(x)
            _sync(device)
            fwd_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_after_run = _current_rss_mb()
    rss_peak = _peak_rss_mb()
    gpu_mem: dict[str, float] = {}
    if device.type == "cuda":
        gpu_mem = {
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2),
        }
    elif device.type == "mps":
        gpu_mem = {
            "allocated_mb": round(torch.mps.current_allocated_memory() / (1024.0 * 1024.0), 2),
            "driver_allocated_mb": round(torch.mps.driver_allocated_memory() / (1024.0 * 1024.0), 2),
        }

    return {
        "model": model_key,
        "device": device_str,
        "dtype": "float32",
        "input_size": f"{img_size}x{img_size}",
        "embed_dim": embed_dim,
        "file_size_mb": round(wpath.stat().st_size / (1024.0 * 1024.0), 2),
        "param_count": int(param_count),
        "load_s": round(load_s, 3),
        "e2e_single_image": _summarize_ms(e2e_ms),
        "forward_only": _summarize_ms(fwd_ms),
        "rss_before_mb": rss_before,
        "rss_after_load_mb": rss_after_load,
        "rss_after_run_mb": rss_after_run,
        "rss_peak_mb": rss_peak,
        "gpu_memory": gpu_mem,
    }


def bench_orb_single(
    variant: str,
    images_dir: Path,
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    samples = _load_sample_images(images_dir, limit=20)
    rss_before = _current_rss_mb()

    if variant == "ORB-Full":
        nfeatures, max_side, desc_bytes, ratio, fast_thr, sf = 1000, 640, 32, 0.75, 10, 1.2
    else:
        nfeatures, max_side, desc_bytes, ratio, fast_thr, sf = 300, 512, 24, 0.80, 12, 1.15

    det = cv2.ORB_create(
        nfeatures=nfeatures, scaleFactor=sf, nlevels=8, edgeThreshold=15, patchSize=31, fastThreshold=fast_thr,
    )

    def _extract(bgr: np.ndarray):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if max(h, w) > max_side:
            sc = max_side / max(h, w)
            gray = cv2.resize(gray, (max(32, int(round(w * sc))), max(32, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        kps, des = det.detectAndCompute(gray, None)
        if des is None:
            return None, None
        pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
        return pts, np.ascontiguousarray(des[:, :desc_bytes])

    # 預建 50 張模擬已知庫（用現有樣本重複模擬 50 張庫）
    bank_feats = []
    for i in range(50):
        pts, des = _extract(samples[i % len(samples)][2])
        if des is not None:
            bank_feats.append((pts, des))

    for i in range(warmup):
        _extract(samples[i % len(samples)][2])

    extract_ms: list[float] = []
    for i in range(runs):
        bgr = samples[i % len(samples)][2]
        t0 = time.perf_counter()
        _extract(bgr)
        extract_ms.append((time.perf_counter() - t0) * 1000.0)

    # 單張查詢比對 50 張已知庫（含 BFMatcher knnMatch）
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    match50_ms: list[float] = []
    for i in range(min(30, runs)):
        bgr = samples[i % len(samples)][2]
        t0 = time.perf_counter()
        q_pts, q_des = _extract(bgr)
        if q_des is not None:
            for b_pts, b_des in bank_feats:
                raw = matcher.knnMatch(q_des, b_des, k=2)
                good = [m1 for pair in raw if len(pair) == 2 for m1, m2 in [pair] if m1.distance < ratio * m2.distance]
                if len(good) >= 8:
                    src = q_pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
                    dst = b_pts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
                    cv2.findHomography(src, dst, cv2.RANSAC, 5.0, maxIters=500)
        match50_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": variant,
        "device": "cpu",
        "dtype": "uint8_binary",
        "file_size_mb": 0.0,
        "extract_single_image": _summarize_ms(extract_ms),
        "extract_and_match_50_bank": _summarize_ms(match50_ms),
        "rss_before_mb": rss_before,
        "rss_after_run_mb": _current_rss_mb(),
        "rss_peak_mb": _peak_rss_mb(),
    }


def _collect_sysinfo() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "cpu_count": os.cpu_count(),
    }
    try:
        la = os.getloadavg()
        info["loadavg_1_5_15"] = [round(x, 2) for x in la]
    except OSError:
        pass
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    if sys.platform == "darwin":
        try:
            info["cpu_brand"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            info["ram_total_gb"] = round(mem_bytes / (1024**3), 1)
        except Exception:
            pass
    else:
        dt = Path("/proc/device-tree/model")
        if dt.exists():
            info["device_model"] = dt.read_text(errors="ignore").replace("\x00", "").strip()
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text().splitlines():
                if line.startswith(("MemTotal:", "MemAvailable:")):
                    k, v = line.split(":", 1)
                    info[k.lower() + "_gb"] = round(int(v.strip().split()[0]) / (1024 * 1024), 2)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--devices", default="auto", help="逗號分隔，例如 mps,cpu 或 cuda,cpu")
    parser.add_argument("--models", default="SSCD-ResNet50,SSCD-ResNeXt101,DINOv2-ViT-S14,ORB-Full,ORB-App")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--out", default=None)
    # 單一子程序工作模式
    parser.add_argument("--worker-model", default=None)
    parser.add_argument("--worker-device", default=None)
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    images_dir = Path(args.images_dir).resolve()

    if args.worker_model:
        if args.worker_model.startswith("ORB"):
            res = bench_orb_single(args.worker_model, images_dir, args.warmup, args.runs)
        else:
            res = bench_neural_single(args.worker_model, models_dir, images_dir, args.worker_device, args.warmup, args.runs)
        print("__BENCH_JSON__" + json.dumps(res, ensure_ascii=False))
        return

    if args.devices == "auto":
        if torch.backends.mps.is_available():
            devices = ["mps", "cpu"]
        elif torch.cuda.is_available():
            devices = ["cuda", "cpu"]
        else:
            devices = ["cpu"]
    else:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    sysinfo = _collect_sysinfo()
    print("=== 系統資訊 ===")
    print(json.dumps(sysinfo, ensure_ascii=False, indent=2))

    model_files = {}
    for fname in ["sscd_disc_mixup.torchscript.pt", "sscd_disc_large.torchscript.pt", "dinov2_vits14_pretrain.pth"]:
        fp = models_dir / fname
        if fp.exists():
            model_files[fname] = {
                "size_bytes": fp.stat().st_size,
                "size_mb": round(fp.stat().st_size / (1024.0 * 1024.0), 2),
                "sha256": _sha256_file(fp),
            }

    benchmarks: list[dict[str, Any]] = []
    for m in model_list:
        run_devs = ["cpu"] if m.startswith("ORB") else devices
        for dev in run_devs:
            print(f"\n>>> 執行獨立子程序實測：{m} @ {dev} (warmup={args.warmup}, runs={args.runs}) ...")
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--models-dir", str(models_dir),
                "--images-dir", str(images_dir),
                "--warmup", str(args.warmup),
                "--runs", str(args.runs),
                "--worker-model", m,
                "--worker-device", dev,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  [ERROR] {m} @ {dev} failed:\n{proc.stderr[-800:]}")
                benchmarks.append({"model": m, "device": dev, "error": proc.stderr[-500:]})
                continue
            line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("__BENCH_JSON__")), None)
            if line is None:
                benchmarks.append({"model": m, "device": dev, "error": "No JSON marker"})
                continue
            rec = json.loads(line[len("__BENCH_JSON__"):])
            benchmarks.append(rec)
            if m.startswith("ORB"):
                ex = rec["extract_single_image"]
                m50 = rec["extract_and_match_50_bank"]
                print(f"  單張抽特徵中位={ex['median_ms']}ms (p95={ex['p95_ms']}ms) | 抽+比對50張中位={m50['median_ms']}ms | 峰值RSS={rec['rss_peak_mb']} MiB")
            elif not rec.get("skipped"):
                e2e = rec["e2e_single_image"]
                fwd = rec["forward_only"]
                print(f"  端到端中位={e2e['median_ms']}ms (p95={e2e['p95_ms']}ms) | 純前向中位={fwd['median_ms']}ms (p95={fwd['p95_ms']}ms) | 峰值RSS={rec['rss_peak_mb']} MiB | GPU={rec['gpu_memory']}")

    payload = {
        "sysinfo": sysinfo,
        "model_files": model_files,
        "warmup": args.warmup,
        "runs": args.runs,
        "benchmarks": benchmarks,
    }
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n效能結果已寫入：{out_p}")


if __name__ == "__main__":
    main()
