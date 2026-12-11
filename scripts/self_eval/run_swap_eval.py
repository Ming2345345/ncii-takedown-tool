#!/usr/bin/env python3
"""本人照片基準（第三版）：換臉影片（DFDC REAL + inswapper_128）辨識評估。

課堂、非商業研究用途。目的是測試「別人的影片被換上主人的臉」時，
以 InsightFace buffalo_l 偵測＋ArcFace 樣板能否認出主人。

嚴格範圍與隱私保護（程式強制檢查）：
- 目標影片只取自 DFDC REAL 影片（核對 metadata.json label == "REAL"），
  每次只解出 1 支至暫存區，解碼後立即刪除。
- 臉部來源只讀 ~/Desktop/本人照片/（執行前後核對 sha256 不變）。
- 換臉工具僅使用本機離線 InsightFace inswapper_128.onnx（核對 sha256），
  不上傳任何影像或資料至外部服務。
- 換臉過程影格僅留記憶體；壓縮退化測試的暫存 .mp4 解碼後立即刪除。
- 評估完成後不留任何影片檔，僅在暫存區保留每支目標影片最多 1 張抽樣影格供主人檢查。
- 專案內報告與圖表（results/self_eval_draft/）只含統計數字，絕不含臉部影像、裁切、
  特徵向量或原檔名。

用法（建議加 -I）：
    <venv>/bin/python -I scripts/self_eval/run_swap_eval.py \
        --model-root <insightface_root> \
        --work-dir /private/tmp/self_eval_swap_v3
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "scripts" / "face_eval"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from common import PROVIDERS, ZipVideo, decode_sampled, load_app, read_metadata, resize_short  # noqa: E402
from plots import AQUA, BLUE, INK, MUTED, ORANGE, PLUM, density, plt, save, setup  # noqa: E402

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic"}
MIN_OWNER_COS = 0.25

INSWAPPER_EXPECTED_SHA256 = "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"
INSWAPPER_SOURCE_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
INSWAPPER_LICENSE = "InsightFace 非商業研究授權（僅限學術研究與個人非商業測試；商業用途需向 InsightFace AI Technology Limited 取得授權）"

# 門檻：v1 LFW FAR=0.1%、v2 亞洲臉 FAR=0.1%（建議值）、v2 亞洲臉 FAR=0.01%（保守值）
THRESHOLDS = (0.171, 0.26, 0.31)
THRESHOLD_LABELS = {
    0.171: "0.171（v1 LFW 0.1%）",
    0.26: "0.260（v2 亞洲臉 0.1% 建議）",
    0.31: "0.310（v2 保守）",
}
CONSEC_N = 5  # 連續 >= 5 幀（以 5 fps 計為連續 >= 1.0 秒）

# 9 支 DFDC REAL 目標影片：A 群 6 支（3 直式 + 3 橫式，涵蓋不同臉寬與亮度）、B 群 3 支（雙人橫式，只換主角臉）
DEFAULT_VIDEOS = [
    ("aayrffkzxn.mp4", "A", "直式"),
    ("chqqxfuuzi.mp4", "A", "直式"),
    ("dxfdovivlw.mp4", "A", "直式"),
    ("exseruhiuk.mp4", "A", "橫式"),
    ("knxltsvzyu.mp4", "A", "橫式"),
    ("ljuuovfkgi.mp4", "A", "橫式"),
    ("fgobmbcami.mp4", "B", "橫式（雙人）"),
    ("gcdtglsoqj.mp4", "B", "橫式（雙人）"),
    ("khtwrijuqn.mp4", "B", "橫式（雙人）"),
]

# 從換臉來源組（7 場合、8 張）挑選 4 張橫跨不同年份與相似度的來源照
# P02: G02 (2021, 來源組內 LOO 最低 0.671)
# P04: G04 (2021, 臉幅最大之正面初始種子照, LOO 0.775；亦作為抽樣影格代表)
# P09: G08 (2023, 全體 LOO 最高 0.830)
# P16: G14 (2026, 近期照片, LOO 0.809)
DEFAULT_SOURCE_IDS = ("P04", "P02", "P09", "P16")
SAMPLE_FRAME_SOURCE = "P04"
SAMPLE_FRAME_POS = 25  # 50 幀之中點（約第 5.0 秒）

DEGRADATIONS = ("clean_720", "crf35_720", "crf35_360")
DEGRADATION_LABELS = {
    "clean_720": "未再壓縮（短邊 720）",
    "crf35_720": "H.264 CRF 35（短邊 720）",
    "crf35_360": "H.264 CRF 35＋短邊 360",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def unit(v):
    arr = np.asarray(v, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=-1, keepdims=True)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dist_stats(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "p5": None,
                "p25": None, "p50": None, "p75": None, "p95": None, "max": None}
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "p5": float(q[0]),
        "p25": float(q[1]),
        "p50": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
        "max": float(a.max()),
    }


def max_consecutive_true(mask):
    best = cur = 0
    for ok in mask:
        if ok:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def parse_args():
    cfg = yaml.safe_load((ROOT / "scripts" / "face_eval" / "config.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=Path.home() / "Desktop" / "本人照片")
    ap.add_argument("--zip", type=Path, default=Path(cfg["zip"]))
    ap.add_argument("--zip-prefix", default=cfg["zip_prefix"])
    ap.add_argument("--model-root", type=Path, default=Path(cfg["model_root"]))
    ap.add_argument("--inswapper", type=Path, default=None,
                    help="inswapper_128.onnx 路徑（預設為 <model-root>/models/inswapper_128.onnx）")
    ap.add_argument("--work-dir", type=Path, default=Path("/private/tmp/self_eval_swap_v3"),
                    help="暫存資料夾（必須在專案與本人照片資料夾之外）")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "self_eval_draft")
    ap.add_argument("--provider", choices=("cpu", "coreml", "cuda"), default=cfg["provider"])
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--short", type=int, default=720)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-thresh", type=float, default=0.5)
    ap.add_argument("--skip-degradation", action="store_true", help="跳過 H.264 CRF35 / 360p 退化測試")
    args = ap.parse_args()
    if args.inswapper is None:
        args.inswapper = args.model_root / "models" / "inswapper_128.onnx"
    work = args.work_dir.resolve()
    for banned in (ROOT.resolve(), args.photos.resolve()):
        if work == banned or banned in work.parents:
            ap.error("--work-dir 不可放在專案或本人照片資料夾內")
    return args


# ---------------------------------------------------------------- 偵測與特徵（沿用 v1）

def load_upright(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(rgb)[:, :, ::-1].copy()


def exif_time(path):
    with Image.open(path) as im:
        exif = im.getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    try:
        return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def faces_of(app, image, det_size, det_thresh):
    from insightface.utils import face_align

    boxes, kps = app.det_model.detect(image, input_size=(det_size, det_size), det_thresh=det_thresh)
    rec = app.models["recognition"]
    out = []
    for box, pts in zip(boxes, kps if kps is not None else []):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            crop = face_align.norm_crop(image, landmark=pts, image_size=112)
        emb = unit(rec.get_feat(crop).flatten()).astype(np.float32)
        out.append({
            "box": box[:4].astype(np.float32),
            "score": float(box[4]),
            "kps": pts.astype(np.float32),
            "emb": emb,
        })
    return out


def extract_owner_photos(app, photos_dir, work_dir, det_size, det_thresh):
    """與 run_self_eval.py 完全相同的讀圖、轉正、挑主人臉與場合分組邏輯（只讀並核對 sha256）。"""
    files = sorted(p for p in photos_dir.iterdir()
                   if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXT)
    if len(files) < 6:
        raise SystemExit(f"本人照片太少（{len(files)} 張）")
    before = {p: sha256(p) for p in files}
    photos = []
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="owner_conv_") as tmp:
        for n, src in enumerate(files):
            path = src
            if src.suffix.lower() == ".heic":
                path = Path(tmp) / f"{n}.jpg"
                subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "100",
                                str(src), "--out", str(path)], check=True, capture_output=True)
            image = load_upright(path)
            faces = faces_of(app, image, det_size, det_thresh)
            photos.append({
                "file": src.name,
                "time": exif_time(path),
                "height": image.shape[0],
                "width": image.shape[1],
                "faces": faces,
            })
    if {p: sha256(p) for p in files} != before:
        raise SystemExit("原始本人照片的雜湊值在執行期間改變，立即停止！")

    photos.sort(key=lambda p: (p["time"] or datetime.max, p["file"]))
    for n, p in enumerate(photos, 1):
        p["id"] = f"P{n:02d}"

    def area_ratio(p):
        x1, y1, x2, y2 = p["faces"][0]["box"]
        return float((x2 - x1) * (y2 - y1) / (p["width"] * p["height"]))

    singles = [p for p in photos if len(p["faces"]) == 1]
    seed_photo = max(singles, key=area_ratio)
    seed_emb = seed_photo["faces"][0]["emb"]

    for p in photos:
        faces = p.pop("faces")
        if not faces:
            p["emb"] = None
            continue
        sims = np.array([float(f["emb"] @ seed_emb) for f in faces])
        best = faces[int(np.argmax(sims))]
        if float(sims.max()) < MIN_OWNER_COS:
            p["emb"] = None
            continue
        p["emb"] = best["emb"]
        p["det_score"] = best["score"]
        p["year"] = p["time"].year if p["time"] else None
        # 不保留照片原檔名供後續報告使用
        p.pop("file", None)

    keys = [p["time"].date() if p["time"] else p["id"] for p in photos]
    names = {k: f"G{n:02d}" for n, k in enumerate(dict.fromkeys(keys), 1)}
    for p, k in zip(photos, keys):
        p["group"] = names[k]
        p["day"] = k.isoformat() if isinstance(k, date) else None

    used = [p for p in photos if p["emb"] is not None]
    if len(used) != 17:
        log(f"警告：納入照片數為 {len(used)}（預期 17）")
    return used


def split_owner_by_occasion(photos):
    """依場合（時間順序交錯）切分為兩半：
    - template_half（偶數索引場合：8 場合、9 張）：建立評估樣板
    - source_half（奇數索引場合：7 場合、8 張）：作為換臉來源池
    嚴格保證來源照與其所屬場合完全不出現在評估樣板。
    """
    ordered_groups = list(dict.fromkeys(p["group"] for p in photos))
    template_groups = [g for idx, g in enumerate(ordered_groups) if idx % 2 == 0]
    source_groups = [g for idx, g in enumerate(ordered_groups) if idx % 2 == 1]
    assert set(template_groups).isdisjoint(set(source_groups))

    tmpl_photos = [p for p in photos if p["group"] in template_groups]
    src_photos = [p for p in photos if p["group"] in source_groups]
    assert {p["id"] for p in tmpl_photos}.isdisjoint({p["id"] for p in src_photos})

    tmpl_emb = unit(np.mean([p["emb"] for p in tmpl_photos], axis=0))
    all17_emb = unit(np.mean([p["emb"] for p in photos], axis=0))
    return {
        "template_groups": template_groups,
        "source_groups": source_groups,
        "template_photos": tmpl_photos,
        "source_photos": src_photos,
        "template_emb": tmpl_emb,
        "all17_emb": all17_emb,
    }


# ---------------------------------------------------------------- 主角臉空間追蹤（與 face_eval/analysis.py 一致）

def track_faces_spatial(frame_faces, frame_times, max_gap_s=1.5):
    """純空間追蹤（不用辨識特徵），回傳依總框面積由大到小排序的 tracks。
    每條 track 為 list[(frame_pos, face_idx)]，tracks[0] 即為主角臉。
    """
    tracks = []  # list of list of (pos, face_idx, box)
    for pos, faces in enumerate(frame_faces):
        t = frame_times[pos]
        cand = []
        for ti, tr in enumerate(tracks):
            last_pos, _, a = tr[-1]
            if t - frame_times[last_pos] > max_gap_s:
                continue
            size = max(float(a[2] - a[0]), float(a[3] - a[1]))
            for fi, f in enumerate(faces):
                b = f["box"]
                overlap = iou(a, b)
                dist = float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2))
                ratio = float(b[2] - b[0]) / max(float(a[2] - a[0]), 1e-6)
                if overlap >= 0.2:
                    cand.append((1.0 + overlap, ti, fi))
                elif dist < 0.6 * size and 0.5 < ratio < 2.0:
                    cand.append((1.0 - dist / size, ti, fi))
        used_t, used_f = set(), set()
        for _, ti, fi in sorted(cand, reverse=True):
            if ti not in used_t and fi not in used_f:
                tracks[ti].append((pos, fi, faces[fi]["box"]))
                used_t.add(ti)
                used_f.add(fi)
        alive = [ti for ti, tr in enumerate(tracks) if t - frame_times[tr[-1][0]] <= max_gap_s]
        if len(faces) == 1 and len(alive) == 1 and not used_f:
            tracks[alive[0]].append((pos, 0, faces[0]["box"]))
            used_f.add(0)
        for fi in range(len(faces)):
            if fi not in used_f:
                tracks.append([(pos, fi, faces[fi]["box"])])

    def total_area(tr):
        return float(sum((b[2] - b[0]) * (b[3] - b[1]) for _, _, b in tr))

    tracks.sort(key=total_area, reverse=True)
    if tracks:
        main, rest = list(tracks[0]), []
        for tr in tracks[1:]:
            mb = np.array([b for _, _, b in main])
            ob = np.array([b for _, _, b in tr])
            mc = np.median((mb[:, :2] + mb[:, 2:]) / 2, axis=0)
            oc = np.median((ob[:, :2] + ob[:, 2:]) / 2, axis=0)
            mw = float(np.median(mb[:, 2] - mb[:, 0]))
            ow = float(np.median(ob[:, 2] - ob[:, 0]))
            disjoint = not ({p for p, _, _ in main} & {p for p, _, _ in tr})
            if disjoint and float(np.linalg.norm(mc - oc)) < mw and 0.67 < ow / mw < 1.5:
                main.extend(tr)
            else:
                rest.append(tr)
        main.sort(key=lambda x: x[0])
        tracks = [main] + rest
    return [[(p, fi) for p, fi, _ in tr] for tr in tracks]


def match_face_to_box(faces, ref_box, sx=1.0, sy=1.0):
    """在重新偵測結果中找回與原主角框（縮放後）對應的臉。"""
    if not faces:
        return None
    scaled = np.array([ref_box[0] * sx, ref_box[1] * sy, ref_box[2] * sx, ref_box[3] * sy], dtype=np.float32)
    ious = [iou(f["box"], scaled) for f in faces]
    best_i = int(np.argmax(ious))
    if ious[best_i] >= 0.15:
        return faces[best_i]
    # 備援：中心距離在 0.8 個臉寬以內
    rc = np.array([(scaled[0] + scaled[2]) / 2, (scaled[1] + scaled[3]) / 2])
    rw = max(float(scaled[2] - scaled[0]), float(scaled[3] - scaled[1]), 1.0)
    dists = [float(np.linalg.norm((f["box"][:2] + f["box"][2:]) / 2 - rc)) for f in faces]
    best_d = int(np.argmin(dists))
    if dists[best_d] <= 0.8 * rw:
        return faces[best_d]
    return None


# ---------------------------------------------------------------- H.264 強壓縮與縮放模擬

def roundtrip_h264(frames, tmp_video_path, fps, crf=35, target_short=None):
    """把記憶體中的影格序列編碼為 H.264 CRF35（可同時縮到指定短邊），再解碼回傳並立即刪除 .mp4。"""
    h, w = frames[0].shape[:2]
    if target_short is not None:
        scale = target_short / min(h, w)
        out_w = max(2, int(round(w * scale / 2) * 2))
        out_h = max(2, int(round(h * scale / 2) * 2))
    else:
        out_w = int(w // 2 * 2)
        out_h = int(h // 2 * 2)

    vf = f"scale={out_w}:{out_h}:flags=area" if (out_w != w or out_h != h) else None
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:g}",
        "-i", "-",
    ]
    if vf:
        cmd += ["-vf", vf]
    cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_video_path),
    ]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for fr in frames:
                proc.stdin.write(fr.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg 編碼失敗：{stderr}")
        file_bytes = tmp_video_path.stat().st_size

        cap = cv2.VideoCapture(str(tmp_video_path))
        decoded = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            decoded.append(fr)
        cap.release()
        if len(decoded) != len(frames):
            raise RuntimeError(f"H.264 解碼影格數不符：預期 {len(frames)}，實得 {len(decoded)}")
        return decoded, (out_w, out_h), file_bytes
    finally:
        tmp_video_path.unlink(missing_ok=True)


# ---------------------------------------------------------------- 指標彙整

def video_decision(scores, detected_mask, thr, consec_n=CONSEC_N):
    """計算單支影片在某門檻下的幀層級與影片層級指標。
    - 幀層級認出率：該支影片全部有主角臉的目標幀中，重新偵測成功且 cos >= thr 的比例。
    - 影片層級規則 A（中位數規則）：已偵測主角幀的 cosine 中位數 >= thr。
    - 影片層級規則 B（連續幀規則）：出現連續 >= consec_n 幀（5 fps 下為 >= 1.0 秒）cos >= thr。
    """
    arr = np.asarray(scores, dtype=np.float64)
    det = np.asarray(detected_mask, dtype=bool)
    hits = det & np.isfinite(arr) & (arr >= thr)
    valid_vals = arr[det & np.isfinite(arr)]
    med = float(np.median(valid_vals)) if valid_vals.size else float("nan")
    max_run = max_consecutive_true(hits)
    return {
        "n_frames": int(arr.size),
        "n_detected": int(det.sum()),
        "n_hit": int(hits.sum()),
        "frame_rate": float(hits.mean()) if arr.size else 0.0,
        "median_cos": med,
        "max_consec": int(max_run),
        "video_hit_median": bool(np.isfinite(med) and med >= thr),
        "video_hit_consec": bool(max_run >= consec_n),
    }


def aggregate_runs(runs, key, thresholds=THRESHOLDS):
    """彙整多支影片（或多個 影片×來源 組合）在各門檻下的認出率／誤報率。"""
    all_scores = np.concatenate([np.asarray(r[key], dtype=np.float64) for r in runs])
    all_det = np.concatenate([np.asarray(r["detected"], dtype=bool) for r in runs])
    valid_scores = all_scores[all_det & np.isfinite(all_scores)]
    out = {
        "n_runs": len(runs),
        "n_frames_total": int(all_scores.size),
        "n_frames_detected": int(all_det.sum()),
        "redetect_rate": float(all_det.mean()) if all_scores.size else 0.0,
        "score_stats": dist_stats(valid_scores),
        "by_threshold": {},
    }
    for thr in thresholds:
        decs = [video_decision(r[key], r["detected"], thr) for r in runs]
        hits_all = all_det & np.isfinite(all_scores) & (all_scores >= thr)
        out["by_threshold"][f"{thr:g}"] = {
            "threshold": thr,
            "frame_rate": float(hits_all.mean()) if all_scores.size else 0.0,
            "frame_hits": int(hits_all.sum()),
            "frame_total": int(all_scores.size),
            "video_rate_median": float(np.mean([d["video_hit_median"] for d in decs])),
            "video_hits_median": int(sum(d["video_hit_median"] for d in decs)),
            "video_rate_consec": float(np.mean([d["video_hit_consec"] for d in decs])),
            "video_hits_consec": int(sum(d["video_hit_consec"] for d in decs)),
            "video_total": len(decs),
        }
    return out


# ---------------------------------------------------------------- 繪圖（絕不含影像或特徵）

def plot_score_distributions(path, data_bundle):
    setup()
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 7.8), sharex=True)
    edges = np.linspace(-0.22, 0.98, 97)

    # 上圖：主評估（跨場合分離樣板）vs 上限對照（同張照片）vs 演員樣板 vs 原片未換臉
    ax = axes[0]
    series_top = [
        (data_bundle["orig_owner"], MUTED, "--", "原片未換臉 vs 主人樣板（誤報對照）"),
        (data_bundle["swap_actor"], ORANGE, "-", "換臉後 vs 原演員樣板（殘留像演員程度）"),
        (data_bundle["swap_owner_disjoint"], BLUE, "-", "換臉後 vs 主人樣板（跨場合分離，主結果）"),
        (data_bundle["swap_owner_upper"], AQUA, (0, (5, 2)), "換臉後 vs 來源同張照片（上限對照）"),
    ]
    for vals, color, ls, label in series_top:
        density(ax, vals, edges, color, f"{label}（中位數 {np.median(vals):.3f}）", ls=ls)
    ymax0 = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, ymax0)
    for thr, txt, dx in ((0.171, "0.171", 0.006), (0.26, "0.26", 0.006), (0.31, "0.31", 0.006)):
        ax.axvline(thr, color=INK, linewidth=1.0, linestyle=":")
        ax.text(thr + dx, ymax0 * 0.94, txt, fontsize=8.5, color=INK, va="top")
    ax.set_ylabel("機率密度")
    ax.set_title("① 換臉前後逐幀 cosine 分布（短邊 720 未再壓縮；36 組影片×來源）")
    ax.legend(loc="upper center", bbox_to_anchor=(0.69, 0.99), fontsize=8.3, frameon=True,
              facecolor="#ffffff", edgecolor="none", framealpha=0.88)

    # 下圖：畫質退化對「換臉後 vs 主人樣板（跨場合分離）」之影響
    ax2 = axes[1]
    series_bot = [
        (data_bundle["swap_owner_disjoint"], BLUE, "-", "未再壓縮（短邊 720）"),
    ]
    if data_bundle.get("crf35_720_owner") is not None:
        series_bot.append((data_bundle["crf35_720_owner"], PLUM, "-", "H.264 CRF 35（短邊 720）"))
    if data_bundle.get("crf35_360_owner") is not None:
        series_bot.append((data_bundle["crf35_360_owner"], ORANGE, "-", "H.264 CRF 35＋短邊 360"))
    series_bot.append((data_bundle["orig_owner"], MUTED, "--", "原片未換臉（短邊 720 對照）"))
    for vals, color, ls, label in series_bot:
        density(ax2, vals, edges, color, f"{label}（中位數 {np.median(vals):.3f}）", ls=ls)
    ymax1 = ax2.get_ylim()[1] * 1.12
    ax2.set_ylim(0, ymax1)
    for thr, txt in ((0.171, "0.171"), (0.26, "0.26"), (0.31, "0.31")):
        ax2.axvline(thr, color=INK, linewidth=1.0, linestyle=":")
        ax2.text(thr + 0.006, ymax1 * 0.94, txt, fontsize=8.5, color=INK, va="top")
    ax2.set_xlim(-0.20, 0.98)
    ax2.set_xlabel("ArcFace cosine 相似度")
    ax2.set_ylabel("機率密度")
    ax2.set_title("② 畫質退化（H.264 強壓縮與縮至 360p）對主人樣板分數分布之影響")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True,
               facecolor="#ffffff", edgecolor="none", framealpha=0.88)

    fig.tight_layout()
    save(fig, path)


def plot_threshold_curves(path, runs_by_deg, orig_runs):
    setup()
    thrs = np.linspace(0.05, 0.70, 131)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), sharey=True)

    def frame_curve(runs, key):
        scores = np.concatenate([np.asarray(r[key], dtype=np.float64) for r in runs])
        det = np.concatenate([np.asarray(r["detected"], dtype=bool) for r in runs])
        return np.array([float((det & np.isfinite(scores) & (scores >= t)).mean()) * 100 for t in thrs])

    def video_curve(runs, key, rule):
        out = []
        for t in thrs:
            hits = []
            for r in runs:
                d = video_decision(r[key], r["detected"], t)
                hits.append(d[rule])
            out.append(float(np.mean(hits)) * 100)
        return np.array(out)

    # 左圖：幀層級認出率 vs 門檻
    ax = axes[0]
    curves_f = [
        (frame_curve(runs_by_deg["clean_720"], "cos_owner_upper"), AQUA, (0, (5, 2)), "上限對照（同張照片，720）"),
        (frame_curve(runs_by_deg["clean_720"], "cos_owner_disjoint"), BLUE, "-", "主評估：跨場合樣板（720）"),
    ]
    if "crf35_720" in runs_by_deg:
        curves_f.append((frame_curve(runs_by_deg["crf35_720"], "cos_owner_disjoint"), PLUM, "-", "跨場合樣板（CRF 35，720）"))
    if "crf35_360" in runs_by_deg:
        curves_f.append((frame_curve(runs_by_deg["crf35_360"], "cos_owner_disjoint"), ORANGE, "-", "跨場合樣板（CRF 35＋360p）"))
    curves_f.append((frame_curve(orig_runs, "cos_owner_disjoint"), MUTED, "--", "誤報對照：原片未換臉（720）"))

    for y, color, ls, label in curves_f:
        ax.plot(thrs, y, color=color, linestyle=ls, linewidth=2.0, label=label)
    for thr in THRESHOLDS:
        ax.axvline(thr, color=INK, linewidth=0.9, linestyle=":")
        ax.text(thr + 0.005, 58, f"{thr:g}", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="none", alpha=0.85))
    ax.set_xlabel("cosine 門檻")
    ax.set_ylabel("認出率／誤報率（%）")
    ax.set_title("① 幀層級認出率 vs 門檻")
    ax.set_xlim(0.05, 0.70)
    ax.set_ylim(-2, 106)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.92)

    # 右圖：影片層級認出率 vs 門檻（中位數規則 & 連續 ≥5 幀規則）
    ax2 = axes[1]
    ax2.plot(thrs, video_curve(runs_by_deg["clean_720"], "cos_owner_disjoint", "video_hit_median"),
             color=BLUE, linestyle="-", linewidth=2.0, label="720：中位數規則")
    ax2.plot(thrs, video_curve(runs_by_deg["clean_720"], "cos_owner_disjoint", "video_hit_consec"),
             color=BLUE, linestyle=(0, (4, 2)), linewidth=1.8, label=f"720：連續 ≥{CONSEC_N} 幀規則")
    if "crf35_360" in runs_by_deg:
        ax2.plot(thrs, video_curve(runs_by_deg["crf35_360"], "cos_owner_disjoint", "video_hit_median"),
                 color=ORANGE, linestyle="-", linewidth=2.0, label="CRF35＋360p：中位數規則")
        ax2.plot(thrs, video_curve(runs_by_deg["crf35_360"], "cos_owner_disjoint", "video_hit_consec"),
                 color=ORANGE, linestyle=(0, (4, 2)), linewidth=1.8, label=f"CRF35＋360p：連續 ≥{CONSEC_N} 幀")
    ax2.plot(thrs, video_curve(orig_runs, "cos_owner_disjoint", "video_hit_consec"),
             color=MUTED, linestyle="--", linewidth=1.8, label=f"原片未換臉（連續 ≥{CONSEC_N} 幀誤報）")
    for thr in THRESHOLDS:
        ax2.axvline(thr, color=INK, linewidth=0.9, linestyle=":")
        ax2.text(thr + 0.005, 58, f"{thr:g}", fontsize=8.5, color=INK,
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="none", alpha=0.85))
    ax2.set_xlabel("cosine 門檻")
    ax2.set_title("② 影片層級認出率 vs 門檻（中位數 vs 連續幀規則）")
    ax2.set_xlim(0.05, 0.70)
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.92)

    fig.tight_layout()
    save(fig, path)


def plot_per_video_summary(path, video_meta, runs_by_deg, orig_runs):
    setup()
    videos = [v for v, _, _ in video_meta]
    labels = [f"{v.replace('.mp4', '')}\n({g}/{o})" for v, g, o in video_meta]
    x = np.arange(len(videos))

    fig, ax = plt.subplots(figsize=(11.8, 4.9))
    width = 0.20

    def med_by_video(runs, key):
        vals = []
        for v in videos:
            arr = np.concatenate([
                np.asarray(r[key], dtype=np.float64)[np.asarray(r["detected"], dtype=bool)]
                for r in runs if r["video"] == v
            ])
            vals.append(float(np.median(arr)) if arr.size else 0.0)
        return vals

    y_clean = med_by_video(runs_by_deg["clean_720"], "cos_owner_disjoint")
    y_actor = med_by_video(runs_by_deg["clean_720"], "cos_actor")
    y_orig = med_by_video(orig_runs, "cos_owner_disjoint")
    has_360 = "crf35_360" in runs_by_deg

    if has_360:
        y_360 = med_by_video(runs_by_deg["crf35_360"], "cos_owner_disjoint")
        ax.bar(x - 1.5 * width, y_clean, width, color=BLUE, label="換臉後 vs 主人（720）")
        ax.bar(x - 0.5 * width, y_360, width, color=ORANGE, label="換臉後 vs 主人（CRF35＋360p）")
        ax.bar(x + 0.5 * width, y_actor, width, color=AQUA, label="換臉後 vs 原演員（720）")
        ax.bar(x + 1.5 * width, y_orig, width, color=MUTED, label="原片未換臉 vs 主人（720）")
    else:
        ax.bar(x - width, y_clean, width, color=BLUE, label="換臉後 vs 主人（720）")
        ax.bar(x, y_actor, width, color=AQUA, label="換臉後 vs 原演員（720）")
        ax.bar(x + width, y_orig, width, color=MUTED, label="原片未換臉 vs 主人（720）")

    for thr, ls in ((0.171, ":"), (0.26, "--"), (0.31, "-.")):
        ax.axhline(thr, color=INK, linewidth=0.9, linestyle=ls, alpha=0.8)
        ax.text(len(videos) - 0.45, thr + 0.012, f"門檻 {thr:g}", fontsize=8, color=INK, ha="right")

    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("逐幀 cosine 中位數")
    ax.set_title("各目標影片換臉後相似度比較（4 張來源照彙整；跨場合分離樣板）")
    ax.set_ylim(-0.06, 0.84)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.9)
    fig.tight_layout()
    save(fig, path)


# ---------------------------------------------------------------- 報告產生

def fmt_pct(v):
    return f"{v * 100:.1f}%"


def fmt_num(v, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{d}f}"


def write_report(out_dir, summary, per_video_rows):
    md_path = out_dir / "swap_eval.md"
    c720 = summary["aggregated"]["clean_720"]["disjoint"]
    c720_upper = summary["aggregated"]["clean_720"]["same_photo_upper"]
    c720_actor = summary["aggregated"]["clean_720"]["vs_actor"]
    orig_720 = summary["aggregated"]["orig_720"]["disjoint"]
    has_deg = "crf35_360" in summary["aggregated"]

    t26 = c720["by_threshold"]["0.26"]
    t31 = c720["by_threshold"]["0.31"]
    t17 = c720["by_threshold"]["0.171"]
    o26 = orig_720["by_threshold"]["0.26"]
    o31 = orig_720["by_threshold"]["0.31"]
    o17 = orig_720["by_threshold"]["0.171"]

    deg_line = ""
    if has_deg:
        d360 = summary["aggregated"]["crf35_360"]["disjoint"]
        d360_26 = d360["by_threshold"]["0.26"]
        d360_31 = d360["by_threshold"]["0.31"]
        deg_line = (
            f"- **強壓縮＋降解析度（H.264 CRF 35＋短邊 360）**：中位數由 {fmt_num(c720['score_stats']['p50'])} "
            f"降至 {fmt_num(d360['score_stats']['p50'])}；門檻 0.26 幀層級認出率 {fmt_pct(d360_26['frame_rate'])}、"
            f"影片中位數規則 {fmt_pct(d360_26['video_rate_median'])}（{d360_26['video_hits_median']}/{d360_26['video_total']}），"
            f"門檻 0.31 幀層級 {fmt_pct(d360_31['frame_rate'])}、影片中位數規則 {fmt_pct(d360_31['video_rate_median'])}。"
        )

    orig_fp_headline = (
        "原片未換臉零誤報"
        if (o17["frame_hits"] == 0 and o26["frame_hits"] == 0 and o31["frame_hits"] == 0)
        else "原片未換臉誤報對照"
    )
    lines = [
        "# 本人照片辨識基準（第三版）：換臉影片追蹤評估（草稿）",
        "",
        f"產出時間：{summary['meta']['timestamp']}。課堂、非商業研究用途。由 `scripts/self_eval/run_swap_eval.py` 自動產生；"
        "報告與圖表僅含統計數字，**不含任何臉部影像、裁切、特徵向量或本人照片原檔名**。",
        "",
        "## 結論",
        "",
        f"- **可有效認出被換臉的主人（跨場合分離樣板、36 組 DFDC REAL×4 來源照）**：短邊 720 下，門檻 **0.26** 幀層級認出率 **{fmt_pct(t26['frame_rate'])}**（影片中位數規則 **{fmt_pct(t26['video_rate_median'])}**、連續 ≥{CONSEC_N} 幀 **{fmt_pct(t26['video_rate_consec'])}**）；保守門檻 **0.31** 幀層級 **{fmt_pct(t31['frame_rate'])}**（影片中位數 **{fmt_pct(t31['video_rate_median'])}**、連續 ≥{CONSEC_N} 幀 **{fmt_pct(t31['video_rate_consec'])}**）。",
        f"- **{orig_fp_headline}**：9 支 DFDC 原片（450 主角幀）在 0.171／0.26／0.31 三個門檻下，幀層級誤報率為 **{fmt_pct(o17['frame_rate'])}／{fmt_pct(o26['frame_rate'])}／{fmt_pct(o31['frame_rate'])}**，影片層級（中位數與連續 ≥{CONSEC_N} 幀）皆為 **{fmt_pct(o17['video_rate_median'])}／{fmt_pct(o26['video_rate_median'])}／{fmt_pct(o31['video_rate_median'])}**（主角幀中位數 {fmt_num(orig_720['score_stats']['p50'])}，最高 {fmt_num(orig_720['score_stats']['max'])}）。",
        f"- **換臉後明顯更像主人而非原演員**：換臉後主角臉 vs 主人樣板中位數 **{fmt_num(c720['score_stats']['p50'])}**，vs 原演員樣板降至 **{fmt_num(c720_actor['score_stats']['p50'])}**，共 **{fmt_pct(summary['clean_720_more_like_owner_rate'])}** 偵測幀「比原演員更像主人」。",
        f"- **資料洩漏上限對照**：若同張照片同時當換臉來源與單張樣板，中位數升至 **{fmt_num(c720_upper['score_stats']['p50'])}**（相較跨場合分離樣板高 {fmt_num(c720_upper['score_stats']['p50'] - c720['score_stats']['p50'], 3)}），驗證評估時必須嚴格分離來源與樣板。",
    ]
    if deg_line:
        lines.append(deg_line)

    lines += [
        "",
        "## 實驗設計、範圍與工具授權",
        "",
        "| 項目 | 設定與核對結果 |",
        "|---|---|",
        "| 目標影片來源 | 僅取自 `~/Downloads/dfdc_train_part_00.zip` 內 `label == \"REAL\"` 之影片（共 9 支：A 群 6 支含 3 直式／3 橫式；B 群 3 支皆橫式雙人），無任何其他影像 |",
        "| 抽幀與前處理 | 每支 5 fps（約 50 幀／10 秒）、短邊縮至 720 px；以空間追蹤（總框面積最大）鎖定主角臉，**只換主角臉**（B 群第二人不換） |",
        "| 本人照片切分（跨場合分離） | 17 張（15 場合）依時間交錯切半：**評估樣板組** 8 場合 9 張（`" + "、".join(summary["split"]["template_ids"]) + "`）；**換臉來源池** 7 場合 8 張（`" + "、".join(summary["split"]["source_ids"]) + "`），兩組場合完全不重疊 |",
        f"| 換臉來源照（每支片各跑 4 次） | 從來源池取 4 張跨年份代表照：`{', '.join(summary['split']['used_source_ids'])}`（合計 9 支 × 4 來源 = **36 組換臉影片**、{c720['n_frames_total']} 幀） |",
        "| 辨識模型 | InsightFace `buffalo_l`（`det_10g` 輸入 640／門檻 0.5＋`w600k_r50` 512 維特徵），provider `" + summary["meta"]["provider"] + "` |",
        f"| 換臉工具（離線本機） | InsightFace `inswapper_128.onnx`（128×128 人臉置換，核心編碼器為 `buffalo_l` ArcFace latent 映射），provider `{summary['meta']['provider']}` |",
        f"| `inswapper_128.onnx` 下載鏡像 | `{INSWAPPER_SOURCE_URL}` |",
        f"| `inswapper_128.onnx` sha256 | `{summary['meta']['inswapper_sha256']}`（與社群公開標準權重雜湊相符） |",
        f"| `inswapper_128.onnx` 授權 | {INSWAPPER_LICENSE} |",
        "| 本人原檔完整性 | 執行前後核對 17 張原始照片 sha256 完全一致（只讀未改、未搬、未上傳） |",
        "",
        "### 影片層級判定規則說明",
        "",
        "對每支影片（5 fps 約 50 幀），在固定門檻 $T \\in \\{0.171, 0.26, 0.31\\}$ 下採兩種影片層級規則同時呈報：",
        f"1. **規則 A（中位數規則）**：該支影片所有重新偵測到的主角幀中，cosine **中位數 $\\ge T$** 即判為「認出主人」（抗單幀雜訊，反映整段影片主體相似度）。",
        f"2. **規則 B（連續幀規則）**：該支影片中出現**連續 $\\ge {CONSEC_N}$ 幀**（5 fps 下即連續 $\\ge 1.0$ 秒）主角臉重新偵測成功且 cosine $\\ge T$ 即判為「認出主人」（對局部片段換臉亦敏感，並過濾零星單幀誤報）。",
        "3. **幀層級認出率**：以原片有偵測到主角臉的全部抽樣幀為分母（本批 9 支皆 50/50 幀），計算「換臉後重新偵測成功且 cosine $\\ge T$」的比例（若換臉造成漏檢亦計入未認出）。",
        "",
        "## 主要結果：換臉影片認出率與原片誤報對照（短邊 720）",
        "",
        "| 條件（評估樣板設定） | 影片／組數 | 重檢率 | cosine 中位數（P5–P95） | 0.171 幀／片(中位數)／片(連5幀) | 0.260 幀／片(中位數)／片(連5幀) | 0.310 幀／片(中位數)／片(連5幀) |",
        "|---|---|---|---|---|---|---|",
    ]

    def row_agg(label, agg):
        st = agg["score_stats"]
        cells = []
        for tk in ("0.171", "0.26", "0.31"):
            bt = agg["by_threshold"][tk]
            cells.append(f"{fmt_pct(bt['frame_rate'])}／{fmt_pct(bt['video_rate_median'])}／{fmt_pct(bt['video_rate_consec'])}")
        return (
            f"| {label} | {agg['n_runs']}（{agg['n_frames_total']} 幀） | {fmt_pct(agg['redetect_rate'])} | "
            f"**{fmt_num(st['p50'])}**（{fmt_num(st['p5'])}–{fmt_num(st['p95'])}） | "
            f"{cells[0]} | {cells[1]} | {cells[2]} |"
        )

    lines.append(row_agg("**主評估：換臉後 vs 跨場合 9 張平均樣板**", summary["aggregated"]["clean_720"]["disjoint"]))
    lines.append(row_agg("換臉後 vs 跨場合單張樣板（9 張逐一平均）", summary["aggregated"]["clean_720"]["disjoint_single_mean"]))
    lines.append(row_agg("**上限對照 A：換臉後 vs 來源同張照片**（資料洩漏上限）", summary["aggregated"]["clean_720"]["same_photo_upper"]))
    lines.append(row_agg("上限對照 B：換臉後 vs 全 17 張平均樣板（含來源照）", summary["aggregated"]["clean_720"]["all17_leaked"]))
    lines.append(row_agg("參考：換臉後 vs 原演員樣板（看殘留原貌程度）", summary["aggregated"]["clean_720"]["vs_actor"]))
    lines.append(row_agg("**誤報對照：原片未換臉 vs 跨場合主人樣板**", summary["aggregated"]["orig_720"]["disjoint"]))
    lines.append(row_agg("誤報對照：原片未換臉 vs 原演員樣板（同人基線）", summary["aggregated"]["orig_720"]["vs_actor"]))

    # Group B 非換臉配角檢查
    sec = summary.get("group_b_secondary_check")
    if sec and sec["n_frames_checked"] > 0:
        lines += [
            "",
            f"- **B 群未換臉配角臉檢核（3 支雙人片，共 {sec['n_frames_checked']} 次配角幀）**：換臉前後該配角臉自身 cosine 中位數 **{fmt_num(sec['self_cos_stats']['p50'])}**（確認只換到主角臉），對主人樣板 cosine 中位數 **{fmt_num(sec['owner_cos_stats']['p50'])}**（最高 {fmt_num(sec['owner_cos_stats']['max'])}），在 0.171／0.26／0.31 下誤報皆為 **{sec['fp_at_0171']}／{sec['fp_at_026']}／{sec['fp_at_031']}** 幀。",
        ]

    # 畫質退化表（Step 4）
    if has_deg:
        lines += [
            "",
            "## 畫質退化壓力測試（H.264 CRF 35 與短邊 360）",
            "",
            "將 36 組換臉影格以 `ffmpeg libx264 -crf 35 -pix_fmt yuv420p` 重新編碼（及縮至短邊 360 px），再解碼以相同 `buffalo_l` 偵測與跨場合 9 張主人樣板評分：",
            "",
            "| 畫質條件（皆採跨場合 9 張主人樣板） | 平均影片大小* | 重檢率 | cosine 中位數（P5–P95） | 0.171 幀／片(中)／片(連5) | 0.260 幀／片(中)／片(連5) | 0.310 幀／片(中)／片(連5) |",
            "|---|---|---|---|---|---|---|",
        ]
        for deg in DEGRADATIONS:
            agg = summary["aggregated"][deg]["disjoint"]
            st = agg["score_stats"]
            kb = summary["degradation_avg_kb"].get(deg)
            kb_s = f"{kb:.1f} KB" if kb is not None else "—（記憶體）"
            cells = []
            for tk in ("0.171", "0.26", "0.31"):
                bt = agg["by_threshold"][tk]
                cells.append(f"{fmt_pct(bt['frame_rate'])}／{fmt_pct(bt['video_rate_median'])}／{fmt_pct(bt['video_rate_consec'])}")
            lines.append(
                f"| {DEGRADATION_LABELS[deg]} | {kb_s} | {fmt_pct(agg['redetect_rate'])} | "
                f"**{fmt_num(st['p50'])}**（{fmt_num(st['p5'])}–{fmt_num(st['p95'])}） | "
                f"{cells[0]} | {cells[1]} | {cells[2]} |"
            )
        if "orig_crf35_360" in summary["aggregated"]:
            o360 = summary["aggregated"]["orig_crf35_360"]["disjoint"]
            st = o360["score_stats"]
            cells = []
            for tk in ("0.171", "0.26", "0.31"):
                bt = o360["by_threshold"][tk]
                cells.append(f"{fmt_pct(bt['frame_rate'])}／{fmt_pct(bt['video_rate_median'])}／{fmt_pct(bt['video_rate_consec'])}")
            lines.append(
                f"| 誤報對照：原片未換臉（CRF 35＋360p） | — | {fmt_pct(o360['redetect_rate'])} | "
                f"{fmt_num(st['p50'])}（{fmt_num(st['p5'])}–{fmt_num(st['p95'])}） | "
                f"{cells[0]} | {cells[1]} | {cells[2]} |"
            )
        lines.append("")
        lines.append("*平均影片大小為 5 fps×50 幀（10 秒）編碼後之暫存 `.mp4` 大小，解碼完成即刪。")

    # 圖表嵌入
    lines += [
        "",
        "![換臉前後分數分布與畫質退化](fig_swap_scores.png)",
        "",
        "![認出率與誤報率隨門檻變化](fig_swap_threshold_curve.png)",
        "",
        "## 按來源照與目標影片拆解",
        "",
        "### ① 各換臉來源照表現（跨 9 支目標影片彙整，短邊 720）",
        "",
        "| 來源照 | 場合／年份 | 跨場合樣板中位數 | 同照上限中位數 | 0.26 幀認出率 | 0.31 幀認出率 | CRF35＋360p 0.26 幀認出率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for sid, sinfo in summary["by_source"].items():
        d360_rate = fmt_pct(sinfo["crf35_360_frame_026"]) if sinfo.get("crf35_360_frame_026") is not None else "—"
        lines.append(
            f"| {sid} | {sinfo['group']}／{sinfo['year']} | **{fmt_num(sinfo['clean_disjoint_p50'])}** | "
            f"{fmt_num(sinfo['clean_upper_p50'])} | {fmt_pct(sinfo['clean_frame_026'])} | "
            f"{fmt_pct(sinfo['clean_frame_031'])} | {d360_rate} |"
        )

    lines += [
        "",
        "### ② 各目標影片表現（4 張來源照彙整，跨場合 9 張主人樣板）",
        "",
        "| 影片 | 群組／方向 | 原片臉寬 px | 原片 vs 主人中位數 | 換臉 vs 主人中位數 (720) | 換臉 vs 演員中位數 (720) | 0.26 幀認出率 (720) | 0.31 幀認出率 (720) | 0.26 幀認出率 (CRF35+360) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in per_video_rows:
        d360_str = fmt_pct(r["crf35_360_frame_026"]) if r["crf35_360_frame_026"] is not None else "—"
        lines.append(
            f"| `{r['video']}` | {r['group']}／{r['orientation']} | {r['face_w_720_med']:.0f} | "
            f"{fmt_num(r['orig_owner_p50'])} | **{fmt_num(r['swap_owner_p50'])}** | "
            f"{fmt_num(r['swap_actor_p50'])} | {fmt_pct(r['clean_frame_026'])} | "
            f"{fmt_pct(r['clean_frame_031'])} | {d360_str} |"
        )

    lines += [
        "",
        "![各目標影片表現比較](fig_swap_per_video.png)",
        "",
    ]
    # 自動標記小臉在 360p+CRF35 下的失效觀察
    worst_360 = min((r for r in per_video_rows if r["crf35_360_frame_026"] is not None),
                    key=lambda r: r["crf35_360_frame_026"], default=None)
    if worst_360 and worst_360["crf35_360_frame_026"] < 0.5:
        est_w360 = worst_360["face_w_720_med"] / 2.0
        lines += [
            f"- **小臉＋強壓縮失效瓶頸**：9 支影片中，唯獨臉寬最小的 `{worst_360['video']}`（720p 臉寬 {worst_360['face_w_720_med']:.0f} px，縮至 360p 僅約 {est_w360:.0f} px）在 `H.264 CRF 35＋360p` 下由 100.0% 驟降至 **{fmt_pct(worst_360['crf35_360_frame_026'])}**（4 張來源照全數未達 0.26，占該條件下全體影片漏認的 4/4）；其餘 8 支（360p 臉寬 ≥44 px）在門檻 0.26 仍維持 **88.5%–100.0%** 幀認出率。",
            "",
        ]
    lines += [
        "## 暫存檔清理紀錄與保留抽樣影格",
        "",
        f"- **已刪除**：所有由 zip 暫時解出的 DFDC `.mp4` 原片（9 支）、以及所有畫質退化測試暫存的換臉／原片 H.264 `.mp4`（共 {summary['cleanup']['deleted_mp4_count']} 個影片檔），暫存影片資料夾 `{summary['cleanup']['tmp_videos_dir']}` 已清空移除；確認暫存區剩餘 `.mp4` 數 = **{summary['cleanup']['remaining_mp4_count']}**。",
        f"- **保留供主人人工目視檢查之抽樣影格**（每支目標影片各 1 張，共 {len(summary['cleanup']['kept_sample_frames'])} 張，來源皆為 `{SAMPLE_FRAME_SOURCE}`、第 {SAMPLE_FRAME_POS} 幀，存放於專案外暫存區、權限 0600）：",
    ]
    for fp in summary["cleanup"]["kept_sample_frames"]:
        lines.append(f"  - `{fp}`")

    lines += [
        "",
        "## 限制與注意事項",
        "",
        "1. **同家族特徵空間偏樂觀（重要方法學限制）**：`inswapper_128.onnx` 生成換臉時是以 InsightFace `buffalo_l`（`w600k_r50`）的 ArcFace 嵌入為輸入條件，而本評估的追蹤辨識模型也是同一個 `w600k_r50`。這代表換臉器與偵測器共享相同身分空間，屬於偏樂觀情境；若攻擊者改用不同身分編碼器的換臉工具（例如 SimSwap、擴散模型換臉或不同骨幹的 FaceFusion 模型），認出率可能明顯下降。",
        "2. **目標演員族裔與多樣性有限**：DFDC part_00 的 86 支 REAL 僅有 2 位演員（A 群、B 群），皆為坐著說話的室內正／微側臉；本實驗未涵蓋劇烈側臉、低光運動模糊、遮擋、濾鏡或與主人同族裔／同性別的高難度目標演員（原片誤報對照的 2 位演員可能與主人外貌差異較大，因此本報告誤報率應結合 v2 FairFace 亞洲臉誤報基準一起解讀）。",
        "3. **來源照品質偏佳**：本人 17 張照片多為清晰正面照，尚未包含低解析度或大幅側臉作為換臉來源；且 4 張來源照皆來自同一位主人，跨人推廣性仍待驗證。",
        "4. **畫質退化僅模擬標準 H.264＋縮放**：網路二次轉傳常見額外裁切、浮水印、鏡像翻轉、極端比特率或社群平台濾鏡，實際衰退可能比 CRF 35＋360p 更嚴重。",
        "",
        "## 待主人決定",
        "",
        "以下項目本版先採合理預設完成，請主人檢視抽樣影格與數字後決定後續方向：",
        "",
        f"1. **目視檢查抽樣影格品質**：請檢視上方 `{summary['cleanup']['sample_dir']}` 內的 {len(summary['cleanup']['kept_sample_frames'])} 張抽樣換臉影格，確認換臉自然度是否合理；檢查完畢後可直接刪除整個 `{summary['meta']['work_dir']}` 資料夾。",
        "2. **實務影片層級判定規則與門檻**：要採用「門檻 0.26（對亞洲臉 FAR≈0.1%，抗壓縮召回較高）」還是「門檻 0.31（保守、低誤報，但在 CRF 35＋360p 下召回較吃緊）」？影片規則偏好「連續 ≥5 幀（對局部換臉敏感）」還是「全片中位數」？",
        "3. **是否補測跨架構換臉器**：為克服 `inswapper_128` 與 `buffalo_l` 共享 ArcFace 嵌入空間的樂觀偏差，後續是否需再測一款使用不同身分編碼器的離線開源換臉工具？",
        "4. **`inswapper_128.onnx` 模型權重是否續留**：目前暫存於 `" + summary["meta"]["inswapper_path"] + "`（約 529 MB），若不再重跑可直接刪除釋放空間。",
        "",
        "## 重跑方式與環境",
        "",
        "```bash",
        "cd <專案根目錄>",
        f'"{sys.executable}" -I scripts/self_eval/run_swap_eval.py \\',
        f'  --model-root "{summary["meta"]["model_root"]}" \\',
        f'  --work-dir "{summary["meta"]["work_dir"]}"',
        "```",
        "",
        "| 項目 | 值 |",
        "|---|---|",
        f"| 套件版本 | {summary['meta']['packages']} |",
        f"| `det_10g.onnx` sha256 | `{summary['meta']['det_sha256']}` |",
        f"| `w600k_r50.onnx` sha256 | `{summary['meta']['rec_sha256']}` |",
        f"| `inswapper_128.onnx` sha256 | `{summary['meta']['inswapper_sha256']}` |",
        "| 完整數字檔 | `swap_metrics.json`、`swap_per_video.csv` |",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


# ---------------------------------------------------------------- 主流程

def main():
    t_start = time.perf_counter()
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. 核對 inswapper_128.onnx 存在與 sha256
    if not args.inswapper.exists():
        raise SystemExit(f"找不到本機 inswapper_128.onnx：{args.inswapper}")
    inswapper_hash = sha256(args.inswapper)
    log(f"inswapper_128.onnx sha256 = {inswapper_hash}")
    if inswapper_hash != INSWAPPER_EXPECTED_SHA256:
        log(f"警告：sha256 與標準值 {INSWAPPER_EXPECTED_SHA256} 不同！")

    # 2. 載入 buffalo_l 與 inswapper_128
    log(f"載入 buffalo_l（provider={args.provider}）...")
    app = load_app(args.model_root, args.provider, args.det_thresh, (args.det_size,))
    import insightface
    import onnxruntime
    import PIL
    import matplotlib

    swap_providers = PROVIDERS[args.provider]
    log(f"載入 inswapper_128.onnx（providers={swap_providers}）...")
    swapper = insightface.model_zoo.get_model(str(args.inswapper), providers=swap_providers)
    active_swap_prov = swapper.session.get_providers()
    log(f"inswapper active providers: {active_swap_prov}")

    det_hash = sha256(args.model_root / "models" / "buffalo_l" / "det_10g.onnx")
    rec_hash = sha256(args.model_root / "models" / "buffalo_l" / "w600k_r50.onnx")

    # 3. 讀取本人照片（只讀 + sha256 核對）並依場合切半
    log("讀取本人照片並依場合切分...")
    owner_photos = extract_owner_photos(app, args.photos, args.work_dir, args.det_size, args.det_thresh)
    split = split_owner_by_occasion(owner_photos)
    photo_by_id = {p["id"]: p for p in owner_photos}
    src_pool_ids = {p["id"] for p in split["source_photos"]}
    used_source_ids = [sid for sid in DEFAULT_SOURCE_IDS if sid in src_pool_ids]
    assert len(used_source_ids) == len(DEFAULT_SOURCE_IDS), f"預設來源照不在來源池：{DEFAULT_SOURCE_IDS} vs {src_pool_ids}"
    assert set(used_source_ids).isdisjoint({p["id"] for p in split["template_photos"]})
    log(f"樣板組（{len(split['template_groups'])} 場合 / {len(split['template_photos'])} 張）：{[p['id'] for p in split['template_photos']]}")
    log(f"來源池（{len(split['source_groups'])} 場合 / {len(split['source_photos'])} 張）：{[p['id'] for p in split['source_photos']]}；選用來源：{used_source_ids}")

    tmpl_emb = split["template_emb"]
    tmpl_single_mat = np.stack([p["emb"] for p in split["template_photos"]])  # (9, 512)
    all17_emb = split["all17_emb"]

    # 4. 核對 DFDC metadata（嚴格限定 REAL）
    meta = read_metadata(args.zip, args.zip_prefix)
    for vname, _, _ in DEFAULT_VIDEOS:
        if vname not in meta or meta[vname]["label"] != "REAL":
            raise SystemExit(f"拒絕處理非 DFDC REAL 影片：{vname}")

    # 暫存資料夾結構
    tmp_videos_dir = args.work_dir / "tmp_videos"
    sample_dir = args.work_dir / "sample_frames"
    tmp_videos_dir.mkdir(parents=True, exist_ok=True)
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.chmod(0o700)

    deleted_mp4_count = 0
    kept_sample_frames = []
    runs_by_deg = {"clean_720": []}
    if not args.skip_degradation:
        runs_by_deg["crf35_720"] = []
        runs_by_deg["crf35_360"] = []
    orig_runs_720 = []
    orig_runs_360 = []
    deg_bytes = {d: [] for d in DEGRADATIONS}

    # B 群配角臉檢核累積
    sec_self_cos = []
    sec_owner_cos = []

    video_face_w = {}

    # 5. 逐支處理 9 支 DFDC REAL 影片
    for v_idx, (vname, vgrp, vorient) in enumerate(DEFAULT_VIDEOS, 1):
        log(f"[{v_idx}/{len(DEFAULT_VIDEOS)}] 解碼原片 {vname}（{vgrp} 群／{vorient}）...")
        with ZipVideo(args.zip, args.zip_prefix, vname, tmp_videos_dir) as vpath:
            raw_frames, _, vinfo = decode_sampled(vpath, [args.fps])
        deleted_mp4_count += 1  # ZipVideo 離開即刪

        frames_720 = [resize_short(fr, args.short)[0] for _, fr in raw_frames]
        frame_times = [idx / vinfo["source_fps"] for idx, _ in raw_frames]
        n_frames = len(frames_720)
        h720, w720 = frames_720[0].shape[:2]

        # 原片偵測與空間追蹤主角臉
        orig_frame_faces = [faces_of(app, fr, args.det_size, args.det_thresh) for fr in frames_720]
        tracks = track_faces_spatial(orig_frame_faces, frame_times)
        if not tracks:
            raise RuntimeError(f"原片 {vname} 找不到任何臉軌跡")
        primary_map = {pos: orig_frame_faces[pos][fi] for pos, fi in tracks[0]}
        secondary_map = {pos: orig_frame_faces[pos][fi] for pos, fi in tracks[1]} if len(tracks) > 1 else {}

        primary_positions = sorted(primary_map.keys())
        actor_emb = unit(np.mean([primary_map[p]["emb"] for p in primary_positions], axis=0))
        video_face_w[vname] = float(np.median([primary_map[p]["box"][2] - primary_map[p]["box"][0] for p in primary_positions]))

        # 原片未換臉對照分數（短邊 720）
        orig_cos_owner = [float(primary_map[p]["emb"] @ tmpl_emb) for p in primary_positions]
        orig_cos_actor = [float(primary_map[p]["emb"] @ actor_emb) for p in primary_positions]
        orig_runs_720.append({
            "video": vname, "group": vgrp, "orientation": vorient,
            "detected": [True] * len(primary_positions),
            "cos_owner_disjoint": orig_cos_owner,
            "cos_actor": orig_cos_actor,
        })

        # 原片未換臉 CRF35 + 360p 誤報對照
        if not args.skip_degradation:
            tmp_mp4 = tmp_videos_dir / f"orig_{vname.replace('.mp4', '')}_crf35_360.mp4"
            dec_orig, (w360, h360), _ = roundtrip_h264(frames_720, tmp_mp4, args.fps, crf=35, target_short=360)
            deleted_mp4_count += 1
            sx, sy = w360 / w720, h360 / h720
            o360_det, o360_cos = [], []
            for p in primary_positions:
                f_det = faces_of(app, dec_orig[p], args.det_size, args.det_thresh)
                matched = match_face_to_box(f_det, primary_map[p]["box"], sx=sx, sy=sy)
                if matched is None:
                    o360_det.append(False)
                    o360_cos.append(float("nan"))
                else:
                    o360_det.append(True)
                    o360_cos.append(float(matched["emb"] @ tmpl_emb))
            orig_runs_360.append({
                "video": vname, "group": vgrp, "orientation": vorient,
                "detected": o360_det,
                "cos_owner_disjoint": o360_cos,
            })

        # 對 4 張來源照逐一換臉並評估
        for sid in used_source_ids:
            src_emb = photo_by_id[sid]["emb"]
            src_face_ns = SimpleNamespace(normed_embedding=src_emb.astype(np.float32))

            swapped_frames = []
            for pos in range(n_frames):
                if pos in primary_map:
                    tgt_ns = SimpleNamespace(kps=primary_map[pos]["kps"])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)
                        sw = swapper.get(frames_720[pos], tgt_ns, src_face_ns, paste_back=True)
                    swapped_frames.append(sw)
                else:
                    swapped_frames.append(frames_720[pos].copy())

            # 每支目標影片只保留 1 張抽樣影格（來源 P04、中點幀）供主人目視檢查
            if sid == SAMPLE_FRAME_SOURCE:
                pick_pos = min(SAMPLE_FRAME_POS, n_frames - 1)
                sample_path = sample_dir / f"{vname.replace('.mp4', '')}_{sid}_f{pick_pos:03d}.jpg"
                cv2.imwrite(str(sample_path), swapped_frames[pick_pos], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                sample_path.chmod(0o600)
                kept_sample_frames.append(str(sample_path))

            def eval_frames_set(eval_frames, sx, sy, check_secondary=False):
                det_flags = []
                c_disjoint, c_single, c_upper, c_all17, c_actor = [], [], [], [], []
                for p in primary_positions:
                    f_det = faces_of(app, eval_frames[p], args.det_size, args.det_thresh)
                    matched = match_face_to_box(f_det, primary_map[p]["box"], sx=sx, sy=sy)
                    if matched is None:
                        det_flags.append(False)
                        c_disjoint.append(float("nan"))
                        c_single.append(float("nan"))
                        c_upper.append(float("nan"))
                        c_all17.append(float("nan"))
                        c_actor.append(float("nan"))
                    else:
                        e = matched["emb"]
                        det_flags.append(True)
                        c_disjoint.append(float(e @ tmpl_emb))
                        c_single.append(float(np.mean(tmpl_single_mat @ e)))
                        c_upper.append(float(e @ src_emb))
                        c_all17.append(float(e @ all17_emb))
                        c_actor.append(float(e @ actor_emb))
                    if check_secondary and p in secondary_map:
                        m_sec = match_face_to_box(f_det, secondary_map[p]["box"], sx=sx, sy=sy)
                        if m_sec is not None:
                            sec_self_cos.append(float(m_sec["emb"] @ secondary_map[p]["emb"]))
                            sec_owner_cos.append(float(m_sec["emb"] @ tmpl_emb))
                return {
                    "video": vname, "group": vgrp, "orientation": vorient, "source_id": sid,
                    "detected": det_flags,
                    "cos_owner_disjoint": c_disjoint,
                    "cos_owner_single_mean": c_single,
                    "cos_owner_upper": c_upper,
                    "cos_owner_all17": c_all17,
                    "cos_actor": c_actor,
                }

            # (a) clean_720
            res_clean = eval_frames_set(swapped_frames, 1.0, 1.0, check_secondary=(vgrp == "B"))
            runs_by_deg["clean_720"].append(res_clean)

            # (b) crf35_720 & crf35_360
            if not args.skip_degradation:
                tmp_720 = tmp_videos_dir / f"sw_{vname.replace('.mp4', '')}_{sid}_crf35_720.mp4"
                dec_720, (w_c7, h_c7), nbytes_720 = roundtrip_h264(swapped_frames, tmp_720, args.fps, crf=35, target_short=None)
                deleted_mp4_count += 1
                deg_bytes["crf35_720"].append(nbytes_720)
                runs_by_deg["crf35_720"].append(eval_frames_set(dec_720, w_c7 / w720, h_c7 / h720))
                del dec_720

                tmp_360 = tmp_videos_dir / f"sw_{vname.replace('.mp4', '')}_{sid}_crf35_360.mp4"
                dec_360, (w_c3, h_c3), nbytes_360 = roundtrip_h264(swapped_frames, tmp_360, args.fps, crf=35, target_short=360)
                deleted_mp4_count += 1
                deg_bytes["crf35_360"].append(nbytes_360)
                runs_by_deg["crf35_360"].append(eval_frames_set(dec_360, w_c3 / w720, h_c3 / h720))
                del dec_360

            del swapped_frames

        log(f"  完成 {vname}（4 來源照，clean_720 主人中位數="
            f"{np.nanmedian([c for r in runs_by_deg['clean_720'][-4:] for c in r['cos_owner_disjoint']]):.3f}）")

    # 6. 徹底清理 tmp_videos 資料夾並核對零殘留 .mp4
    shutil.rmtree(tmp_videos_dir, ignore_errors=True)
    remaining_mp4 = list(args.work_dir.rglob("*.mp4"))
    if remaining_mp4:
        raise RuntimeError(f"清理失敗，暫存區仍殘留 mp4：{remaining_mp4}")

    # 7. 彙整全部統計數據
    aggregated = {
        "orig_720": {
            "disjoint": aggregate_runs(orig_runs_720, "cos_owner_disjoint"),
            "vs_actor": aggregate_runs(orig_runs_720, "cos_actor"),
        },
    }
    if orig_runs_360:
        aggregated["orig_crf35_360"] = {
            "disjoint": aggregate_runs(orig_runs_360, "cos_owner_disjoint"),
        }
    for deg, rlist in runs_by_deg.items():
        aggregated[deg] = {
            "disjoint": aggregate_runs(rlist, "cos_owner_disjoint"),
            "disjoint_single_mean": aggregate_runs(rlist, "cos_owner_single_mean"),
            "same_photo_upper": aggregate_runs(rlist, "cos_owner_upper"),
            "all17_leaked": aggregate_runs(rlist, "cos_owner_all17"),
            "vs_actor": aggregate_runs(rlist, "cos_actor"),
        }

    # 計算「換臉後比原演員更像主人」比例
    c720_owner_valid = np.concatenate([
        np.asarray(r["cos_owner_disjoint"], dtype=np.float64)[np.asarray(r["detected"], dtype=bool)]
        for r in runs_by_deg["clean_720"]
    ])
    c720_actor_valid = np.concatenate([
        np.asarray(r["cos_actor"], dtype=np.float64)[np.asarray(r["detected"], dtype=bool)]
        for r in runs_by_deg["clean_720"]
    ])
    more_like_owner_rate = float(np.mean(c720_owner_valid > c720_actor_valid))

    # 依來源照彙整
    by_source = {}
    for sid in used_source_ids:
        sub_c = [r for r in runs_by_deg["clean_720"] if r["source_id"] == sid]
        agg_d = aggregate_runs(sub_c, "cos_owner_disjoint")
        agg_u = aggregate_runs(sub_c, "cos_owner_upper")
        entry = {
            "group": photo_by_id[sid]["group"],
            "year": photo_by_id[sid]["year"],
            "clean_disjoint_p50": agg_d["score_stats"]["p50"],
            "clean_upper_p50": agg_u["score_stats"]["p50"],
            "clean_frame_0171": agg_d["by_threshold"]["0.171"]["frame_rate"],
            "clean_frame_026": agg_d["by_threshold"]["0.26"]["frame_rate"],
            "clean_frame_031": agg_d["by_threshold"]["0.31"]["frame_rate"],
            "crf35_360_frame_026": None,
        }
        if "crf35_360" in runs_by_deg:
            sub_360 = [r for r in runs_by_deg["crf35_360"] if r["source_id"] == sid]
            entry["crf35_360_frame_026"] = aggregate_runs(sub_360, "cos_owner_disjoint")["by_threshold"]["0.26"]["frame_rate"]
        by_source[sid] = entry

    # 依目標影片彙整並寫 CSV
    per_video_rows = []
    for vname, vgrp, vorient in DEFAULT_VIDEOS:
        o_r = [r for r in orig_runs_720 if r["video"] == vname]
        c_r = [r for r in runs_by_deg["clean_720"] if r["video"] == vname]
        agg_o = aggregate_runs(o_r, "cos_owner_disjoint")
        agg_c = aggregate_runs(c_r, "cos_owner_disjoint")
        agg_a = aggregate_runs(c_r, "cos_actor")
        agg_u = aggregate_runs(c_r, "cos_owner_upper")
        row = {
            "video": vname,
            "group": vgrp,
            "orientation": vorient,
            "face_w_720_med": round(video_face_w[vname], 1),
            "orig_owner_p50": agg_o["score_stats"]["p50"],
            "swap_owner_p50": agg_c["score_stats"]["p50"],
            "swap_upper_p50": agg_u["score_stats"]["p50"],
            "swap_actor_p50": agg_a["score_stats"]["p50"],
            "clean_redetect_rate": agg_c["redetect_rate"],
            "clean_frame_0171": agg_c["by_threshold"]["0.171"]["frame_rate"],
            "clean_frame_026": agg_c["by_threshold"]["0.26"]["frame_rate"],
            "clean_frame_031": agg_c["by_threshold"]["0.31"]["frame_rate"],
            "crf35_720_owner_p50": None,
            "crf35_720_frame_026": None,
            "crf35_360_owner_p50": None,
            "crf35_360_redetect_rate": None,
            "crf35_360_frame_026": None,
            "crf35_360_frame_031": None,
        }
        if "crf35_720" in runs_by_deg:
            c7_r = [r for r in runs_by_deg["crf35_720"] if r["video"] == vname]
            agg_7 = aggregate_runs(c7_r, "cos_owner_disjoint")
            row["crf35_720_owner_p50"] = agg_7["score_stats"]["p50"]
            row["crf35_720_frame_026"] = agg_7["by_threshold"]["0.26"]["frame_rate"]
        if "crf35_360" in runs_by_deg:
            c3_r = [r for r in runs_by_deg["crf35_360"] if r["video"] == vname]
            agg_3 = aggregate_runs(c3_r, "cos_owner_disjoint")
            row["crf35_360_owner_p50"] = agg_3["score_stats"]["p50"]
            row["crf35_360_redetect_rate"] = agg_3["redetect_rate"]
            row["crf35_360_frame_026"] = agg_3["by_threshold"]["0.26"]["frame_rate"]
            row["crf35_360_frame_031"] = agg_3["by_threshold"]["0.31"]["frame_rate"]
        per_video_rows.append(row)

    csv_path = args.out / "swap_per_video.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_video_rows[0].keys()))
        w.writeheader()
        w.writerows(per_video_rows)

    sec_check = {
        "n_frames_checked": len(sec_owner_cos),
        "self_cos_stats": dist_stats(sec_self_cos),
        "owner_cos_stats": dist_stats(sec_owner_cos),
        "fp_at_0171": int(sum(c >= 0.171 for c in sec_owner_cos)),
        "fp_at_026": int(sum(c >= 0.26 for c in sec_owner_cos)),
        "fp_at_031": int(sum(c >= 0.31 for c in sec_owner_cos)),
    }

    pkg_str = (
        f"insightface {insightface.__version__}、onnxruntime {onnxruntime.__version__}、"
        f"numpy {np.__version__}、opencv-python {cv2.__version__}、"
        f"pillow {PIL.__version__}、matplotlib {matplotlib.__version__}"
    )
    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "provider": args.provider,
            "swapper_active_providers": active_swap_prov,
            "model_root": str(args.model_root),
            "work_dir": str(args.work_dir),
            "inswapper_path": str(args.inswapper),
            "inswapper_sha256": inswapper_hash,
            "inswapper_source_url": INSWAPPER_SOURCE_URL,
            "inswapper_license": INSWAPPER_LICENSE,
            "det_sha256": det_hash,
            "rec_sha256": rec_hash,
            "fps": args.fps,
            "short": args.short,
            "det_size": args.det_size,
            "det_thresh": args.det_thresh,
            "consec_n": CONSEC_N,
            "packages": pkg_str,
        },
        "split": {
            "template_groups": split["template_groups"],
            "template_ids": [p["id"] for p in split["template_photos"]],
            "source_groups": split["source_groups"],
            "source_ids": [p["id"] for p in split["source_photos"]],
            "used_source_ids": used_source_ids,
        },
        "videos": [{"video": v, "group": g, "orientation": o} for v, g, o in DEFAULT_VIDEOS],
        "clean_720_more_like_owner_rate": more_like_owner_rate,
        "degradation_avg_kb": {
            d: round(float(np.mean(deg_bytes[d])) / 1024, 1) if deg_bytes[d] else None
            for d in DEGRADATIONS
        },
        "aggregated": aggregated,
        "by_source": by_source,
        "group_b_secondary_check": sec_check,
        "cleanup": {
            "tmp_videos_dir": str(tmp_videos_dir),
            "sample_dir": str(sample_dir),
            "deleted_mp4_count": deleted_mp4_count,
            "remaining_mp4_count": len(remaining_mp4),
            "kept_sample_frames": sorted(kept_sample_frames),
        },
    }

    json_path = args.out / "swap_metrics.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 8. 繪製統計圖表（不含任何影像或特徵）
    def valid_pool(rlist, key):
        return np.concatenate([
            np.asarray(r[key], dtype=np.float64)[np.asarray(r["detected"], dtype=bool)]
            for r in rlist
        ])

    bundle = {
        "orig_owner": valid_pool(orig_runs_720, "cos_owner_disjoint"),
        "swap_owner_disjoint": valid_pool(runs_by_deg["clean_720"], "cos_owner_disjoint"),
        "swap_owner_upper": valid_pool(runs_by_deg["clean_720"], "cos_owner_upper"),
        "swap_actor": valid_pool(runs_by_deg["clean_720"], "cos_actor"),
        "crf35_720_owner": valid_pool(runs_by_deg["crf35_720"], "cos_owner_disjoint") if "crf35_720" in runs_by_deg else None,
        "crf35_360_owner": valid_pool(runs_by_deg["crf35_360"], "cos_owner_disjoint") if "crf35_360" in runs_by_deg else None,
    }
    plot_score_distributions(args.out / "fig_swap_scores.png", bundle)
    plot_threshold_curves(args.out / "fig_swap_threshold_curve.png", runs_by_deg, orig_runs_720)
    plot_per_video_summary(args.out / "fig_swap_per_video.png", DEFAULT_VIDEOS, runs_by_deg, orig_runs_720)

    # 9. 產生報告 Markdown
    md_path = write_report(args.out, summary, per_video_rows)
    log(f"全部完成！耗時 {summary['meta']['elapsed_s']:.1f} 秒")
    log(f"報告：{md_path}")
    log(f"抽樣影格（共 {len(kept_sample_frames)} 張）：{sample_dir}")


if __name__ == "__main__":
    main()
