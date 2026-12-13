#!/usr/bin/env python3
"""低畫質（480p／360p）影片端前處理評估腳本。

用法：
    /Users/ming/Desktop/性影像追蹤/face_check_app/.venv/bin/python scripts/lowres_eval/run_eval.py --methods A B C D1 D2 E F1

說明：
- 嚴格使用 face_check_app 現有的 ArcFaceBuffaloLRecognizer、track_faces_spatial、
  compute_hit_and_review_segments，門檻維持 0.26（命中）／0.22（待人工複核）、投票比例 10%、最短軌跡 3 幀。
- 正樣本（本人）：DFDC part_00 的 24 支影片（16 支最小臉 REAL + 8 支中度相似 FAKE），
  樣板來自獨立的 720p REAL 影片（uprwuohbwx.mp4）均勻 6 幀平均（與 err_eval 替身樣板同法）。
- 負樣本（非本人）：同一批影片對 err_eval 既有的 100 個 LFW 替身樣板（每組 24 × 100 = 2,400 次影片×樣板比對）。
- 全程只讀影片與數值快取，不開啟、不輸出任何影像或截圖。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "face_check_app"))
sys.path.insert(0, str(ROOT / "scripts" / "err_eval"))

from face_check_app.engine import (  # noqa: E402
    DEFAULT_MIN_TRACK_LEN,
    DEFAULT_VOTE_RATIO,
    REVIEW_THRESHOLD,
    compute_hit_and_review_segments,
    detect_video_faces,
    resize_short_side,
    track_faces_spatial,
)
from face_check_app.recognizers import ArcFaceBuffaloLRecognizer, DetectedFace  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path.home() / "Desktop" / "性影像追蹤_測試" / "lowres_preprocess_20261213"
ERR_CACHE = Path.home() / "Datasets" / "err_eval_cache"
ERR_RESULTS = Path.home() / "Desktop" / "性影像追蹤" / "results" / "err_eval"
MODEL_ROOT = Path.home() / ".insightface"

FPS = 5.0
SHORT_SIDE = 720
DET_SIZE = 640
DET_THRESH = 0.5
SUSPECT_THR = 0.26
HIGH_THR = 0.31


def load_actor_template(template_video: str) -> np.ndarray:
    p = ERR_CACHE / "dfdc" / f"{Path(template_video).stem}_720.npz"
    d = np.load(p, allow_pickle=False)
    emb = d["emb"].astype(np.float32)
    idx = np.linspace(0, len(emb) - 1, 6, dtype=int)
    tmpl = emb[idx].mean(axis=0)
    tmpl /= max(float(np.linalg.norm(tmpl)), 1e-12)
    return tmpl.astype(np.float32)


def load_lfw_standin_templates() -> np.ndarray:
    """重用 err_eval 既有的 100 個 LFW 替身樣板（6 張平均 L2 正規化）。"""
    from metrics import build_templates

    lists = json.loads((ERR_RESULTS / "manifest_lists.json").read_text(encoding="utf-8"))
    with np.load(ERR_CACHE / "lfw.npz", allow_pickle=False) as data:
        emb = data["emb"].astype(np.float32)
        central = data["central_global"]
    templates, *_ = build_templates({"emb": emb, "central_global": central}, lists)
    return templates.astype(np.float32)


# ---------------------------------------------------------------- 輔助函式：NMS 與前處理方法

def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _nms_faces(faces: list[DetectedFace], iou_thr: float = 0.45) -> list[DetectedFace]:
    ordered = sorted(faces, key=lambda f: float(f.score), reverse=True)
    kept: list[DetectedFace] = []
    for f in ordered:
        if all(_box_iou(f.box, k.box) < iou_thr for k in kept):
            kept.append(f)
    return kept


def _scale_faces(faces: list[DetectedFace], sx: float, sy: float, ox: float = 0.0, oy: float = 0.0) -> list[DetectedFace]:
    out: list[DetectedFace] = []
    for f in faces:
        box = f.box.copy().astype(np.float32)
        box[0] = box[0] * sx + ox
        box[1] = box[1] * sy + oy
        box[2] = box[2] * sx + ox
        box[3] = box[3] * sy + oy
        kps = f.kps.copy().astype(np.float32)
        kps[:, 0] = kps[:, 0] * sx + ox
        kps[:, 1] = kps[:, 1] * sy + oy
        out.append(DetectedFace(box=box, score=float(f.score), kps=kps, emb=f.emb))
    return out


def _denoise_sharpen(bgr: np.ndarray) -> np.ndarray:
    den = cv2.bilateralFilter(bgr, d=5, sigmaColor=25, sigmaSpace=25)
    blur = cv2.GaussianBlur(den, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(den, 1.35, blur, -0.35, 0)


def _detect_tiled(
    rec: ArcFaceBuffaloLRecognizer,
    frame: np.ndarray,
    det_size: int = 640,
    det_thresh: float = 0.5,
    grid: int = 2,
    overlap: float = 0.20,
) -> list[DetectedFace]:
    h, w = frame.shape[:2]
    tile_w = int(round(w * (1.0 + overlap * (grid - 1)) / grid))
    tile_h = int(round(h * (1.0 + overlap * (grid - 1)) / grid))
    xs = [0] if grid == 1 else [int(round(i * (w - tile_w) / (grid - 1))) for i in range(grid)]
    ys = [0] if grid == 1 else [int(round(j * (h - tile_h) / (grid - 1))) for j in range(grid)]

    collected: list[DetectedFace] = []
    for y0 in ys:
        for x0 in xs:
            crop = frame[y0:y0 + tile_h, x0:x0 + tile_w]
            sub = rec.detect_and_embed(crop, det_size=det_size, det_thresh=det_thresh)
            collected.extend(_scale_faces(sub, 1.0, 1.0, ox=float(x0), oy=float(y0)))
    return _nms_faces(collected, iou_thr=0.45)


# ---------------------------------------------------------------- 各前處理方法定義

def method_A(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """A 基準：現行流程（resize_short_side 720 + detect_video_faces det_size=640, det_thresh=0.5）。"""
    resized, _ = resize_short_side(raw_frame, SHORT_SIDE)
    return detect_video_faces(rec, resized, det_size=DET_SIZE, det_thresh=DET_THRESH)


def method_B(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """B：原影格以 Lanczos4 放大 2 倍後偵測（座標轉回 720p 基準座標供追蹤）。"""
    h, w = raw_frame.shape[:2]
    up = cv2.resize(raw_frame, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    faces = detect_video_faces(rec, up, det_size=DET_SIZE, det_thresh=DET_THRESH)
    scale_to_720 = SHORT_SIDE / min(h, w)
    ratio = scale_to_720 / 2.0
    return _scale_faces(faces, ratio, ratio)


def method_C(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """C：去雜訊（bilateral）＋輕度銳化（unsharp mask）後偵測。"""
    resized, _ = resize_short_side(raw_frame, SHORT_SIDE)
    proc = _denoise_sharpen(resized)
    return detect_video_faces(rec, proc, det_size=DET_SIZE, det_thresh=DET_THRESH)


def method_D1(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """D1：偵測尺寸加大至 det_size=960。"""
    resized, _ = resize_short_side(raw_frame, SHORT_SIDE)
    return detect_video_faces(rec, resized, det_size=960, det_thresh=DET_THRESH)


def method_D2(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """D2：偵測尺寸加大至 det_size=1280。"""
    resized, _ = resize_short_side(raw_frame, SHORT_SIDE)
    return detect_video_faces(rec, resized, det_size=1280, det_thresh=DET_THRESH)


def method_E(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """E：2×2 重疊切塊（20% 重疊）分別以 det_size=640 偵測後 NMS 合併。"""
    resized, _ = resize_short_side(raw_frame, SHORT_SIDE)
    faces = _detect_tiled(rec, resized, det_size=DET_SIZE, det_thresh=DET_THRESH, grid=2, overlap=0.20)
    if faces:
        return faces
    return detect_video_faces(rec, resized, det_size=DET_SIZE, det_thresh=DET_THRESH)


def method_F1(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """F1：無臉幀小臉補找（先跑基準 640/0.5；無臉時才補跑 det_size=1280, det_thresh=0.35）。"""
    resized, _ = resize_short_side(raw_frame, SHORT_SIDE)
    faces = rec.detect_and_embed(resized, det_size=DET_SIZE, det_thresh=DET_THRESH)
    if faces:
        return faces
    # 補找小臉（高解析＋較低偵測門檻）
    small = rec.detect_and_embed(resized, det_size=1280, det_thresh=0.35)
    if small:
        return small
    # 保留原本的近拍大臉備援
    return detect_video_faces(rec, resized, det_size=DET_SIZE, det_thresh=DET_THRESH)


def method_F2(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """F2：組合（Lanczos 放大到短邊 720 ＋ 無臉幀補找 det_size=1280, det_thresh=0.35）。"""
    h, w = raw_frame.shape[:2]
    scale = SHORT_SIDE / min(h, w)
    if abs(scale - 1.0) >= 1e-4:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
        resized = cv2.resize(raw_frame, (max(2, int(round(w * scale))), max(2, int(round(h * scale)))), interpolation=interp)
    else:
        resized = raw_frame
    faces = rec.detect_and_embed(resized, det_size=DET_SIZE, det_thresh=DET_THRESH)
    if faces:
        return faces
    small = rec.detect_and_embed(resized, det_size=1280, det_thresh=0.35)
    if small:
        return small
    return detect_video_faces(rec, resized, det_size=DET_SIZE, det_thresh=DET_THRESH)


def method_F3(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """F3：無臉幀補找 2×2 重疊切塊（先跑基準 640/0.5；無臉時才跑 2×2 切塊 640/0.35）。"""
    resized, _ = resize_short_side(raw_frame, SHORT_SIDE)
    faces = rec.detect_and_embed(resized, det_size=DET_SIZE, det_thresh=DET_THRESH)
    if faces:
        return faces
    tiled = _detect_tiled(rec, resized, det_size=DET_SIZE, det_thresh=0.35, grid=2, overlap=0.20)
    if tiled:
        return tiled
    return detect_video_faces(rec, resized, det_size=DET_SIZE, det_thresh=DET_THRESH)


def method_BF1(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """BF1 組合：Lanczos4 放大 2 倍 ＋ 無臉幀補找（det_size=1280, det_thresh=0.35）。"""
    h, w = raw_frame.shape[:2]
    up = cv2.resize(raw_frame, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    scale_to_720 = SHORT_SIDE / min(h, w)
    ratio = scale_to_720 / 2.0
    faces = rec.detect_and_embed(up, det_size=DET_SIZE, det_thresh=DET_THRESH)
    if not faces:
        faces = rec.detect_and_embed(up, det_size=1280, det_thresh=0.35)
    if not faces:
        faces = detect_video_faces(rec, up, det_size=DET_SIZE, det_thresh=DET_THRESH)
    return _scale_faces(faces, ratio, ratio)


def method_BC(rec: ArcFaceBuffaloLRecognizer, raw_frame: np.ndarray) -> list[DetectedFace]:
    """BC 組合：Lanczos4 放大 2 倍 ＋ 極輕度銳化（unsharp 0.25，不做 bilateral 模糊）。"""
    h, w = raw_frame.shape[:2]
    up = cv2.resize(raw_frame, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(up, 1.25, blur, -0.25, 0)
    faces = detect_video_faces(rec, sharp, det_size=DET_SIZE, det_thresh=DET_THRESH)
    scale_to_720 = SHORT_SIDE / min(h, w)
    ratio = scale_to_720 / 2.0
    return _scale_faces(faces, ratio, ratio)


METHODS: dict[str, tuple[str, Callable[[ArcFaceBuffaloLRecognizer, np.ndarray], list[DetectedFace]]]] = {
    "A": ("基準（現行流程：resize 720 + SCRFD 640/0.5 + 近拍備援）", method_A),
    "B": ("影格 Lanczos4 放大 2 倍後偵測（640/0.5）", method_B),
    "C": ("去雜訊（bilateral）＋輕度銳化（unsharp）後偵測", method_C),
    "D1": ("偵測尺寸加大：det_size=960", method_D1),
    "D2": ("偵測尺寸加大：det_size=1280", method_D2),
    "E": ("2×2 重疊切塊（20% 重疊）分別偵測後 NMS 合併", method_E),
    "F1": ("無臉幀小臉補找：原 640/0.5 無臉時才跑 1280/0.35", method_F1),
    "BF1": ("組合 B+F1：Lanczos4 放大 2 倍 ＋ 無臉幀補找 1280/0.35", method_BF1),
    "BC": ("組合 B+輕度銳化：Lanczos4 放大 2 倍 ＋ unsharp(0.25)", method_BC),
}


def vote_score_matrix(embs: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """回傳每個 template 在這條軌跡上的第 ceil(10%*N) 高 cosine 分數。"""
    sims = embs @ templates.T  # (N_frames, N_templates)
    n = sims.shape[0]
    idx = n - math.ceil(DEFAULT_VOTE_RATIO * n - 1e-12)
    return np.partition(sims, idx, axis=0)[idx]


def evaluate_video(
    rec: ArcFaceBuffaloLRecognizer,
    video_path: Path,
    detect_fn: Callable[[ArcFaceBuffaloLRecognizer, np.ndarray], list[DetectedFace]],
    pos_template: np.ndarray,
    neg_templates: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0

    frame_faces: list[list[dict[str, Any]]] = []
    frame_times: list[float] = []
    raw_idx = 0
    next_k = 0
    frames_with_face = 0

    try:
        while cap.grab():
            target_idx = int(round(next_k * src_fps / FPS))
            if raw_idx == target_idx:
                while int(round(next_k * src_fps / FPS)) <= raw_idx:
                    next_k += 1
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                t_sec = raw_idx / src_fps
                faces = detect_fn(rec, frame)
                if faces:
                    frames_with_face += 1
                obs = [
                    {
                        "frame_idx": raw_idx,
                        "box": f.box.copy(),
                        "score": float(f.score),
                        "sim": float(np.dot(f.emb, pos_template)),
                        "emb": f.emb,
                    }
                    for f in faces
                ]
                frame_faces.append(obs)
                frame_times.append(t_sec)
            raw_idx += 1
    finally:
        cap.release()

    elapsed = time.perf_counter() - t0
    n_frames = len(frame_times)
    duration_s = max(raw_idx / src_fps, frame_times[-1] + (1.0 / FPS)) if frame_times else 0.0

    tracks = track_faces_spatial(frame_faces, frame_times, max_gap_s=1.5)
    pos_segs, pos_review, _ = compute_hit_and_review_segments(
        tracks=tracks,
        duration_s=duration_s,
        fps=FPS,
        suspect_thr=SUSPECT_THR,
        high_thr=HIGH_THR,
        vote_ratio=DEFAULT_VOTE_RATIO,
        min_track_len=DEFAULT_MIN_TRACK_LEN,
    )

    pos_hit = len(pos_segs) > 0
    pos_rev = (not pos_hit) and (len(pos_review) > 0)

    # 計算這支影片對 100 個 LFW 替身樣板的誤報與待複核（向量化，與 err_eval/three_way.py 同定義）
    n_neg = len(neg_templates)
    best_neg = np.full(n_neg, -np.inf, dtype=np.float64)
    for tr in tracks:
        if len(tr) < DEFAULT_MIN_TRACK_LEN:
            continue
        embs = np.stack([o["emb"] for o in tr], axis=0).astype(np.float32)
        vscores = vote_score_matrix(embs, neg_templates)
        best_neg = np.maximum(best_neg, vscores)

    neg_hit_pairs = int((best_neg >= SUSPECT_THR).sum())
    neg_review_pairs = int(((best_neg >= REVIEW_THRESHOLD) & (best_neg < SUSPECT_THR)).sum())

    # 取得正樣本最高軌跡投票分（方便分析接近門檻的程度）
    pos_best_vote = -1.0
    for tr in tracks:
        if len(tr) < DEFAULT_MIN_TRACK_LEN:
            continue
        sims = np.sort(np.asarray([o["sim"] for o in tr], dtype=np.float64))
        k = math.ceil(DEFAULT_VOTE_RATIO * len(sims) - 1e-12)
        pos_best_vote = max(pos_best_vote, float(sims[-k]))

    return {
        "n_frames": n_frames,
        "frames_with_face": frames_with_face,
        "n_tracks": len(tracks),
        "pos_hit": pos_hit,
        "pos_review": pos_rev,
        "pos_best_vote": round(pos_best_vote, 4),
        "neg_hit_pairs": neg_hit_pairs,
        "neg_review_pairs": neg_review_pairs,
        "elapsed_s": round(elapsed, 4),
    }


def evaluate_subset(
    rec: ArcFaceBuffaloLRecognizer,
    subset_name: str,
    videos: list[dict],
    method_id: str,
    pos_template: np.ndarray,
    neg_templates: np.ndarray,
) -> dict[str, Any]:
    _, fn = METHODS[method_id]
    per_video = []
    tot_frames = 0
    tot_face_frames = 0
    pos_hits = 0
    pos_reviews = 0
    neg_hits = 0
    neg_reviews = 0
    tot_sec = 0.0

    for item in videos:
        vp = DATA_ROOT / subset_name / f"{item['stem']}.mp4"
        r = evaluate_video(rec, vp, fn, pos_template, neg_templates)
        r["stem"] = item["stem"]
        r["dfdc_label"] = item["dfdc_label"]
        per_video.append(r)
        tot_frames += r["n_frames"]
        tot_face_frames += r["frames_with_face"]
        pos_hits += int(r["pos_hit"])
        pos_reviews += int(r["pos_review"])
        neg_hits += r["neg_hit_pairs"]
        neg_reviews += r["neg_review_pairs"]
        tot_sec += r["elapsed_s"]

    n_vids = len(videos)
    neg_trials = n_vids * len(neg_templates)
    return {
        "subset": subset_name,
        "method": method_id,
        "n_videos": n_vids,
        "face_frame_ratio": round(tot_face_frames / max(tot_frames, 1), 4),
        "tot_frames": tot_frames,
        "tot_face_frames": tot_face_frames,
        "pos_hits": pos_hits,
        "pos_review": pos_reviews,
        "pos_miss": n_vids - pos_hits - pos_reviews,
        "pos_hit_rate": round(pos_hits / max(n_vids, 1), 4),
        "pos_hit_or_review_rate": round((pos_hits + pos_reviews) / max(n_vids, 1), 4),
        "neg_trials": neg_trials,
        "neg_hit_pairs": neg_hits,
        "neg_hit_per_100": round(100.0 * neg_hits / max(neg_trials, 1), 4),
        "neg_review_pairs": neg_reviews,
        "neg_review_per_100": round(100.0 * neg_reviews / max(neg_trials, 1), 4),
        "avg_sec_per_video": round(tot_sec / max(n_vids, 1), 3),
        "total_sec": round(tot_sec, 2),
        "per_video": per_video,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["A", "B", "C", "D1", "D2", "E", "F1"])
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["std_480p", "std_360p", "smallface_480p", "smallface_360p"],
    )
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR / "results.json")
    args = parser.parse_args()

    manifest = json.loads((SCRIPT_DIR / "manifest.json").read_text(encoding="utf-8"))
    pos_template = load_actor_template(manifest["template_video"])
    neg_templates = load_lfw_standin_templates()

    rec = ArcFaceBuffaloLRecognizer(model_root=MODEL_ROOT, prefer_coreml=True)
    rec.load()
    print(f"辨識器已載入：{rec.device_label} ({rec.active_providers})", flush=True)

    if args.out.exists():
        store = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        store = {
            "meta": {
                "data_root": str(DATA_ROOT),
                "n_videos": manifest["n_videos"],
                "n_real": manifest["n_real"],
                "n_fake": manifest["n_fake"],
                "n_neg_templates": int(len(neg_templates)),
                "thresholds": {"hit": SUSPECT_THR, "review": REVIEW_THRESHOLD, "vote_ratio": DEFAULT_VOTE_RATIO, "min_track": DEFAULT_MIN_TRACK_LEN},
                "device": rec.device_label,
            },
            "methods": {k: v[0] for k, v in METHODS.items()},
            "results": {},
        }

    for mid in args.methods:
        if mid not in METHODS:
            raise ValueError(f"未知方法：{mid}")
        store["results"].setdefault(mid, {})
        for sub in args.subsets:
            print(f"[{time.strftime('%H:%M:%S')}] 執行 {mid} @ {sub} ...", flush=True)
            res = evaluate_subset(rec, sub, manifest["videos"], mid, pos_template, neg_templates)
            store["results"][mid][sub] = res
            print(
                f"  -> face={res['face_frame_ratio']*100:.1f}% "
                f"hit={res['pos_hits']}/{res['n_videos']} rev={res['pos_review']} "
                f"neg_hit={res['neg_hit_per_100']:.3f}/100 neg_rev={res['neg_review_per_100']:.3f}/100 "
                f"time={res['avg_sec_per_video']:.2f}s/vid",
                flush=True,
            )
            args.out.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 補算相對於 A 基準的時間差
    if "A" in store["results"]:
        for mid, sub_map in store["results"].items():
            for sub, res in sub_map.items():
                if sub in store["results"]["A"]:
                    base_t = store["results"]["A"][sub]["avg_sec_per_video"]
                    res["delta_sec_per_video"] = round(res["avg_sec_per_video"] - base_t, 3)
        args.out.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
