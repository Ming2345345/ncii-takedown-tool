#!/usr/bin/env python3
"""離線重跑 v5 換臉測試，保留三種畫質的影片並輸出複核用 ArcFace 分數。"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "err_eval"
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic"}
# 對應 v5 階段三的固定順序，用來核對 ZIP 與定義穩定情境代號。
TARGETS = (
    "aayrffkzxn.mp4", "chqqxfuuzi.mp4", "dxfdovivlw.mp4",
    "exseruhiuk.mp4", "knxltsvzyu.mp4", "ljuuovfkgi.mp4",
    "fgobmbcami.mp4", "gcdtglsoqj.mp4", "khtwrijuqn.mp4",
)
SOURCES = ("P04", "P02", "P09", "P16")
# 沿用 v5 固定雜湊，讓 --check 不必匯入推論套件。
PINNED = {
    "inswapper_128.onnx": "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af",
    "blendswap_256.onnx": "20ac5e3c002288e7abd4ea6b1af74103892a6628382d1fa905d13c0270c2667b",
    "adaface_ir101_webface12m.pt": "e312d79222d28027f146ed495e182e48fe0dddf404cdbbdabcccdbdd07cc3758",
}


def scenario_codes(videos, sources):
    return {
        (video, source): f"V{vi:02d}-S{si:02d}"
        for vi, video in enumerate(videos, 1)
        for si, source in enumerate(sources, 1)
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_arg(value):
    if not re.fullmatch(r"[a-fA-F0-9]{64}", value):
        raise argparse.ArgumentTypeError("SHA-256 必須是 64 個十六進位字元")
    return value.lower()


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只查本機檔案與可用的 SHA-256 基準")
    parser.add_argument("--models-only", action="store_true", help="搭配 --check，只檢查模型")
    parser.add_argument("--model-root", type=Path, default=Path.home() / ".insightface")
    parser.add_argument("--inswapper", type=Path, help="預設為 MODEL_ROOT/models/inswapper_128.onnx")
    parser.add_argument("--blendswap", type=Path,
                        default=Path("/private/tmp/self_eval_swap_v4/models/blendswap_256.onnx"))
    parser.add_argument("--adaface-weights", type=Path,
                        default=Path("/private/tmp/self_eval_swap_v5/models/adaface_ir101_webface12m.pt"))
    parser.add_argument("--det-sha256", type=sha_arg, help="可信的 det_10g.onnx SHA-256")
    parser.add_argument("--rec-sha256", type=sha_arg, help="可信的 w600k_r50.onnx SHA-256")
    parser.add_argument("--zip", type=Path, default=Path.home() / "Downloads" / "dfdc_train_part_00.zip")
    parser.add_argument("--zip-prefix", default="dfdc_train_part_0")
    parser.add_argument("--zip-sha256", type=sha_arg, help="可信的 DFDC ZIP SHA-256")
    parser.add_argument("--photos", type=Path, default=Path.home() / "Desktop" / "本人照片")
    parser.add_argument("--photos-sha256", type=sha_arg,
                        help="依檔名排序，將每張照片的十六進位 SHA-256 以 LF 相接（末尾無 LF）後再取 SHA-256")
    parser.add_argument("--provider", choices=("cpu", "coreml", "cuda"), default="coreml")
    args = parser.parse_args(argv)
    if args.models_only and not args.check:
        parser.error("--models-only 須搭配 --check")
    return args


def check_inputs(args, models):
    failed = False

    def report(label, path, expected):
        nonlocal failed
        try:
            if not path.is_file():
                print(f"缺少 {label}")
                failed = True
            elif expected is None:
                print(f"{label} 存在，未提供 SHA-256 基準")
            elif sha256(path) != expected:
                print(f"{label} SHA-256 不符")
                failed = True
            else:
                print(f"{label} SHA-256 相符")
        except OSError:
            print(f"{label} 無法讀取")
            failed = True

    for label, (path, expected) in models.items():
        report(label, path, expected)
    if args.models_only:
        return not failed

    report("DFDC ZIP", args.zip, args.zip_sha256)
    try:
        with ZipFile(args.zip) as archive:
            sizes = {entry.filename: entry.file_size for entry in archive.infolist()}
            missing = sum(not sizes.get(f"{args.zip_prefix}/{name}")
                          for name in ("metadata.json", *TARGETS))
            if missing:
                print(f"DFDC ZIP 缺少或含空白的固定項目（{missing} 個）")
                failed = True
    except (OSError, BadZipFile):
        print("無法讀取 DFDC ZIP")
        failed = True

    try:
        photos = sorted(p for p in args.photos.iterdir()
                        if not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXT and p.is_file())
        if len(photos) != 17:
            print(f"照片素材數量不符（找到 {len(photos)} 張，預期 17 張）")
            failed = True
        elif args.photos_sha256 is None:
            print("照片素材齊全，未提供 SHA-256 基準")
        else:
            digest = hashlib.sha256("\n".join(sha256(p) for p in photos).encode("ascii")).hexdigest()
            print(f"照片素材 SHA-256 {'相符' if digest == args.photos_sha256 else '不符'}")
            failed |= digest != args.photos_sha256
    except OSError:
        print("找不到或無法讀取照片素材")
        failed = True
    return not failed


def save_video(cv2, frames, path, fps, *, crf, target_short):
    """保留影片，並重現 v5 的壓縮評分輸入。CRF 0 留存未壓縮評分的影格。"""
    height, width = frames[0].shape[:2]
    if crf == 0:
        out_w, out_h = width, height
    else:
        scale = target_short / min(height, width)
        out_w = max(2, int(round(width * scale / 2) * 2))
        out_h = max(2, int(round(height * scale / 2) * 2))
    command = [
        "ffmpeg", "-n", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
    ]
    if (out_w, out_h) != (width, height):
        command += ["-vf", f"scale={out_w}:{out_h}:flags=area"]
    codec, pixel_format = ("libx264rgb", "bgr24") if crf == 0 else ("libx264", "yuv420p")
    command += ["-c:v", codec, "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", pixel_format, "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            with proc.stdin:
                for frame in frames:
                    proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            pass
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg 編碼失敗，已產生的檔案會保留")
    if crf == 0:
        return frames, (width, height), path.stat().st_size

    cap = cv2.VideoCapture(str(path))
    decoded = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            decoded.append(frame)
    finally:
        cap.release()
    if len(decoded) != len(frames):
        raise RuntimeError("壓縮影片的解碼幀數與原始影格數不符")
    return decoded, (out_w, out_h), path.stat().st_size


def run_stage(v5, app, rec_z, swapper_a, swapper_b, args, meta, work_dir, video_dir):
    owner = v5.extract_owner_photos_xz(app, rec_z, args.photos, work_dir, args.det_size, args.det_thresh)
    split = v5.split_owner_by_occasion(owner)
    source_ids = v5.DEFAULT_SOURCE_IDS
    source_pool = {p["id"] for p in split["source_photos"]}
    templates = split["template_photos"]
    if len(owner) != 17 or len(templates) != 9 or not set(source_ids) <= source_pool:
        raise ValueError("可用照片或跨場合切分與 v5 固定測試組合不符")
    template = {
        key: v5.unit(v5.np.mean([p[f"emb_{key.lower()}"] for p in templates], axis=0))
        for key in ("X", "Z")
    }
    # 階段三要求融合參數。輸出的 X 原始分數不依賴這兩組參數。
    standardization = {key: {"mean": 0.0, "std": 1.0} for key in template}
    qualities = {**v5.QUALITY_PARAMS, "clean_720": (0, None)}
    original_zip_video = v5.ZipVideo

    def source_video(archive, prefix, name, _video_dir):
        return original_zip_video(archive, prefix, name, work_dir)

    def encode(frames, path, fps, *, crf, target_short):
        return save_video(v5.cv2, frames, path, fps, crf=crf, target_short=target_short)

    # 只改本次呼叫的 I/O 邊界。原片的暫存副本留在 scratch。
    with patch.multiple(v5, QUALITY_PARAMS=qualities, roundtrip_h264=encode, ZipVideo=source_video,
                        log=lambda _: None):
        runs, _, _ = v5.run_swaps_and_track_eval(
            app, rec_z, swapper_a, swapper_b, owner, split, source_ids, template,
            standardization, meta, args, video_dir,
        )

    codes = scenario_codes(TARGETS, SOURCES)
    result = {swapper: {} for swapper in v5.SWAPPERS}
    for (swapper, quality), batch in runs.items():
        keys = [(run["video"], run["source_id"]) for run in batch]
        if len(keys) != len(codes) or set(keys) != set(codes):
            raise ValueError("換臉組合不完整")
        result[swapper][quality] = [
            {
                "scenario": codes[key],
                "primary_tracks": [
                    {"length": track["length"],
                     "scores": {"frac_k01": {"X": track["scores"]["frac_k01"]["X"]}}}
                    for track in run["primary_tracks"]
                ],
            }
            for key, run in zip(keys, batch)
        ]
    return result


def run(args, models):
    if not shutil.which("ffmpeg") or not shutil.which("unzip"):
        raise RuntimeError("需要本機 ffmpeg 與 unzip")
    sys.path.insert(0, str(ROOT / "scripts" / "self_eval"))
    import run_swap_eval_v5 as v5
    from insightface import model_zoo

    args.fps, args.short, args.det_size, args.det_thresh, args.batch_size = 5.0, 720, 640, 0.5, 128
    if tuple(video for video, _, _ in v5.DEFAULT_VIDEOS) != TARGETS or v5.DEFAULT_SOURCE_IDS != SOURCES:
        raise ValueError("v5 的固定清單與換臉分數格式不符")
    meta = v5.read_metadata(args.zip, args.zip_prefix)
    if any(meta.get(video, {}).get("label") != "REAL" for video in TARGETS):
        raise ValueError("DFDC 固定清單包含缺漏或非 REAL 項目")

    providers = v5.PROVIDERS[args.provider]

    def local_model(name, task):
        path = models[name][0].resolve(strict=True)
        model = model_zoo.get_model(str(path), download=False, providers=providers)
        if model is None or model.taskname != task or model.session.get_providers()[0] != providers[0]:
            raise RuntimeError(f"{name} 無法以指定的工作類型及執行後端載入")
        return model

    detector = local_model("det_10g.onnx", "detection")
    recognizer = local_model("w600k_r50.onnx", "recognition")
    detector.prepare(ctx_id=0, input_size=(args.det_size, args.det_size), det_thresh=args.det_thresh)
    app = SimpleNamespace(det_model=detector, models={"recognition": recognizer})
    # InsightFace 的 INSwapper 類別與 detector/recognizer 不同，沒有 taskname。
    swapper_a = model_zoo.get_model(str(models["inswapper_128.onnx"][0].resolve(strict=True)),
                                    download=False, providers=providers)
    if swapper_a is None or swapper_a.session.get_providers()[0] != providers[0]:
        raise RuntimeError("inswapper_128.onnx 無法以指定的執行後端載入")
    swapper_b = v5.BlendSwapper256(models["blendswap_256.onnx"][0], providers=providers)
    if swapper_b.active_providers[0] != providers[0]:
        raise RuntimeError("blendswap_256.onnx 無法以指定的執行後端載入")
    with TemporaryDirectory(prefix="swap_scores_") as scratch:
        work_dir = Path(scratch)
        rec_z = v5.RecognizerZ(models["adaface_ir101_webface12m.pt"][0], device_pref="cpu",
                              onnx_path=work_dir / "adaface.onnx", providers=providers)
        if rec_z.session.get_providers()[0] != providers[0]:
            raise RuntimeError("AdaFace 無法以指定的執行後端載入")
        OUT.mkdir(parents=True, exist_ok=True)
        day_name = f"swap_videos_{date.today():%Y%m%d}"
        video_dir = OUT / day_name
        try:
            video_dir.mkdir(mode=0o700)
        except FileExistsError:
            video_dir = Path(mkdtemp(prefix=f"{day_name}_", dir=OUT))
        print(f"本次影片保留於 {video_dir}", flush=True)
        data = run_stage(v5, app, rec_z, swapper_a, swapper_b, args, meta, work_dir, video_dir)
        output = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        scores_path = video_dir / "swap_scores.json"
        with scores_path.open("x", encoding="utf-8") as file:
            file.write(output)
        print(f"分數已寫入 {scores_path}")


def main(argv=None):
    args = parse_args(argv)
    buffalo = args.model_root / "models" / "buffalo_l"
    models = {
        "det_10g.onnx": (buffalo / "det_10g.onnx", args.det_sha256),
        "w600k_r50.onnx": (buffalo / "w600k_r50.onnx", args.rec_sha256),
        "inswapper_128.onnx": (args.inswapper or args.model_root / "models" / "inswapper_128.onnx",
                              PINNED["inswapper_128.onnx"]),
        "blendswap_256.onnx": (args.blendswap, PINNED["blendswap_256.onnx"]),
        "adaface_ir101_webface12m.pt": (args.adaface_weights, PINNED["adaface_ir101_webface12m.pt"]),
    }
    if not check_inputs(args, models):
        return 1
    if not args.check:
        run(args, models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
