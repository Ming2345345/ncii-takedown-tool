#!/usr/bin/env python3
"""PDQ / vPDQ 與 pHash 耐受度與誤配率評估腳本（僅使用公開影像與影片素材）。

素材來源（嚴格不含任何私密或個人影像）：
1. LFW（Labeled Faces in the Wild）公開人臉照片：~/Datasets/lfw/extracted/
2. FairFace 公開驗證集照片：~/Datasets/fairface/fairface-img-margin125-trainval.zip（記憶體讀取）
3. DFDC REAL 原片：~/Downloads/dfdc_train_part_00.zip（依 metadata.json 僅挑 REAL，單檔解至暫存目錄、跑完立刻刪除）

執行方式：
  face_check_app/.venv/bin/python scripts/hash_eval/run_hash_eval.py
"""

from __future__ import annotations

import io
import json
import random
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "face_check_app"))

import fingerprint as fp  # noqa: E402


LFW_DIR = Path.home() / "Datasets" / "lfw" / "extracted"
FAIRFACE_ZIP = Path.home() / "Datasets" / "fairface" / "fairface-img-margin125-trainval.zip"
DFDC_ZIP = Path.home() / "Downloads" / "dfdc_train_part_00.zip"
OUT_DIR = REPO_ROOT / "results" / "hash_eval_draft"

RNG_SEED = 20261130
N_LFW = 50
N_FAIRFACE = 50
N_DFDC_REAL = 8


def load_public_images(n_lfw: int = N_LFW, n_fairface: int = N_FAIRFACE) -> list[dict[str, Any]]:
    """從 LFW（每人限取一張）與 FairFace val 各抽樣公開測試圖片。"""
    rng = random.Random(RNG_SEED)
    images: list[dict[str, Any]] = []

    # 1. LFW：每人目錄只取第一張，避免同人不同照混入異圖誤配對
    person_dirs = sorted(p for p in (LFW_DIR / "lfw").iterdir() if p.is_dir())
    rng.shuffle(person_dirs)
    picked_lfw = 0
    for pdir in person_dirs:
        if picked_lfw >= n_lfw:
            break
        jpgs = sorted(pdir.glob("*.jpg"))
        if not jpgs:
            continue
        rgb = fp.load_image_rgb(jpgs[0])
        hx, q = fp.compute_pdq_from_rgb(rgb)
        if q < fp.META_DEFAULT_QUALITY_THRESHOLD:
            continue
        images.append(
            {
                "id": f"lfw_{picked_lfw:03d}",
                "source": "LFW",
                "rgb": rgb,
                "pdq_hex": hx,
                "quality": q,
                "phash_hex": fp.compute_phash64_from_rgb(rgb),
            }
        )
        picked_lfw += 1

    # 2. FairFace val（直接由 zip 讀入記憶體，不在磁碟留下檔案）
    with zipfile.ZipFile(FAIRFACE_ZIP, "r") as zf:
        val_names = sorted(n for n in zf.namelist() if n.startswith("val/") and n.endswith(".jpg"))
        rng.shuffle(val_names)
        picked_ff = 0
        for name in val_names:
            if picked_ff >= n_fairface:
                break
            raw = zf.read(name)
            with Image.open(io.BytesIO(raw)) as im:
                rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
            hx, q = fp.compute_pdq_from_rgb(rgb)
            if q < fp.META_DEFAULT_QUALITY_THRESHOLD:
                continue
            images.append(
                {
                    "id": f"ff_{picked_ff:03d}",
                    "source": "FairFace",
                    "rgb": rgb,
                    "pdq_hex": hx,
                    "quality": q,
                    "phash_hex": fp.compute_phash64_from_rgb(rgb),
                }
            )
            picked_ff += 1

    return images


# ---------------- 影像改動函式 ----------------

def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def _resize_scale(rgb: np.ndarray, scale: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    return np.ascontiguousarray(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA))


def _center_crop_pct(rgb: np.ndarray, crop_pct: float) -> np.ndarray:
    """四邊均勻裁去總寬高的 crop_pct（例如 0.10 代表寬高各剩 90%）。"""
    h, w = rgb.shape[:2]
    dx = int(round(w * crop_pct / 2.0))
    dy = int(round(h * crop_pct / 2.0))
    return np.ascontiguousarray(rgb[dy : h - dy, dx : w - dx])


def _rotate_small(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    im = Image.fromarray(rgb)
    rot = im.rotate(angle_deg, resample=Image.BICUBIC, expand=False, fillcolor=(24, 24, 24))
    return np.ascontiguousarray(np.asarray(rot, dtype=np.uint8))


def _adjust_brightness(rgb: np.ndarray, factor: float) -> np.ndarray:
    im = ImageEnhance.Brightness(Image.fromarray(rgb)).enhance(factor)
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def _adjust_contrast(rgb: np.ndarray, factor: float) -> np.ndarray:
    im = ImageEnhance.Contrast(Image.fromarray(rgb)).enhance(factor)
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def _add_text_watermark(rgb: np.ndarray) -> np.ndarray:
    base = Image.fromarray(rgb).convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", max(14, w // 11))
    except Exception:
        font = ImageFont.load_default()
    # 模擬常見外流站台在底部與中央加半透明網址浮水印
    draw.rectangle([(0, int(h * 0.84)), (w, h)], fill=(0, 0, 0, 115))
    draw.text((int(w * 0.08), int(h * 0.87)), "@DEMO-WATERMARK.NET", fill=(255, 255, 255, 210), font=font)
    draw.text((int(w * 0.15), int(h * 0.45)), "PREVIEW ONLY", fill=(255, 255, 255, 110), font=font)
    comp = Image.alpha_composite(base, overlay).convert("RGB")
    return np.ascontiguousarray(np.asarray(comp, dtype=np.uint8))


def _add_screenshot_frame(rgb: np.ndarray) -> np.ndarray:
    """模擬手機截圖加上下黑邊、頂部狀態列與底部操作條（約增加 20% 高度）。"""
    h, w = rgb.shape[:2]
    top_bar = max(16, int(round(h * 0.11)))
    bot_bar = max(14, int(round(h * 0.09)))
    side_pad = max(4, int(round(w * 0.02)))
    canvas = np.full((h + top_bar + bot_bar, w + 2 * side_pad, 3), 18, dtype=np.uint8)
    canvas[top_bar : top_bar + h, side_pad : side_pad + w] = rgb
    # 簡單繪製頂部時間與底部指示條
    im = Image.fromarray(canvas)
    draw = ImageDraw.Draw(im)
    draw.text((side_pad + 8, max(2, top_bar // 4)), "09:41", fill=(230, 230, 230))
    draw.rectangle([(w // 3, h + top_bar + bot_bar - 6), (2 * w // 3, h + top_bar + bot_bar - 3)], fill=(210, 210, 210))
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def _add_white_chat_frame(rgb: np.ndarray) -> np.ndarray:
    """模擬聊天介面白底截圖框（含頂部標題列、細分隔線與底部輸入欄）。"""
    h, w = rgb.shape[:2]
    top_bar = max(20, int(round(h * 0.14)))
    bot_bar = max(18, int(round(h * 0.12)))
    side = max(8, int(round(w * 0.05)))
    canvas = np.full((h + top_bar + bot_bar, w + 2 * side, 3), 245, dtype=np.uint8)
    canvas[top_bar : top_bar + h, side : side + w] = rgb
    im = Image.fromarray(canvas)
    draw = ImageDraw.Draw(im)
    draw.text((side + 8, max(2, top_bar // 4)), "10:28 < Chat", fill=(40, 40, 40))
    draw.line([(0, top_bar - 2), (w + 2 * side, top_bar - 2)], fill=(210, 210, 210), width=1)
    draw.rectangle(
        [(side, h + top_bar + 4), (w + side, h + top_bar + bot_bar - 4)],
        outline=(200, 200, 200),
        fill=(255, 255, 255),
    )
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def _asymmetric_crop(rgb: np.ndarray) -> np.ndarray:
    """非對稱裁切：只裁左邊 20% 與底部 15%。"""
    h, w = rgb.shape[:2]
    return np.ascontiguousarray(rgb[: int(h * 0.85), int(w * 0.20) :])


IMAGE_TRANSFORMS: list[tuple[str, str, Any]] = [
    ("jpeg_q85", "JPEG 壓縮 Q85", lambda im: _jpeg_roundtrip(im, 85)),
    ("jpeg_q50", "JPEG 壓縮 Q50", lambda im: _jpeg_roundtrip(im, 50)),
    ("jpeg_q20", "JPEG 強壓縮 Q20", lambda im: _jpeg_roundtrip(im, 20)),
    ("resize_50", "縮放 50%", lambda im: _resize_scale(im, 0.50)),
    ("resize_25", "縮放 25%", lambda im: _resize_scale(im, 0.25)),
    ("crop_5", "裁切 5%", lambda im: _center_crop_pct(im, 0.05)),
    ("crop_10", "裁切 10%", lambda im: _center_crop_pct(im, 0.10)),
    ("crop_15", "裁切 15%", lambda im: _center_crop_pct(im, 0.15)),
    ("crop_20", "裁切 20%", lambda im: _center_crop_pct(im, 0.20)),
    ("crop_30", "裁切 30%", lambda im: _center_crop_pct(im, 0.30)),
    ("hflip", "水平翻轉", lambda im: np.ascontiguousarray(im[:, ::-1, :])),
    ("rot_5", "旋轉 5°", lambda im: _rotate_small(im, 5.0)),
    ("rot_15", "旋轉 15°", lambda im: _rotate_small(im, 15.0)),
    ("rot_90", "旋轉 90°（順時針）", lambda im: np.ascontiguousarray(np.rot90(im, k=-1))),
    ("rot_180", "旋轉 180°", lambda im: np.ascontiguousarray(np.rot90(im, k=2))),
    ("brightness_up", "亮度 +25%", lambda im: _adjust_brightness(im, 1.25)),
    ("brightness_down", "亮度 -25%", lambda im: _adjust_brightness(im, 0.75)),
    ("contrast_high", "對比增強 1.4×", lambda im: _adjust_contrast(im, 1.40)),
    ("watermark_text", "加文字浮水印", _add_text_watermark),
    ("screenshot_frame", "截圖加邊框", _add_screenshot_frame),
]

EXTRA_ROBUST_TRANSFORMS: list[tuple[str, str, Any]] = [
    ("screenshot_q50", "截圖加邊框＋JPEG Q50", lambda im: _jpeg_roundtrip(_add_screenshot_frame(im), 50)),
    ("white_chat_frame", "白底聊天介面框", _add_white_chat_frame),
    ("crop_7", "非對齊裁切 7%", lambda im: _center_crop_pct(im, 0.07)),
    ("crop_12", "非對齊裁切 12%", lambda im: _center_crop_pct(im, 0.12)),
    ("crop_17", "非對齊裁切 17%", lambda im: _center_crop_pct(im, 0.17)),
    ("crop_25", "非對齊裁切 25%", lambda im: _center_crop_pct(im, 0.25)),
    ("asym_crop", "非對稱裁切（左20%下15%）", _asymmetric_crop),
]


def _dist_stats(arr: list[int]) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "min": int(np.min(a)),
        "p10": round(float(np.percentile(a, 10)), 1),
        "median": round(float(np.median(a)), 1),
        "mean": round(float(np.mean(a)), 2),
        "p90": round(float(np.percentile(a, 90)), 1),
        "max": int(np.max(a)),
    }


def _hit_rates(arr: list[int], thresholds: list[int], eligible: list[bool] | None = None) -> dict[str, float]:
    n = len(arr)
    distances = arr if eligible is None else [d for d, use in zip(arr, eligible) if use]
    return {str(t): round(100.0 * sum(d <= t for d in distances) / n, 2) for t in thresholds}


def evaluate_images(images: list[dict[str, Any]]) -> dict[str, Any]:
    pdq_thrs = [20, 24, 28, 31, 35, 40, 48]
    phash_thrs = [6, 8, 10, 12, 14, 16]

    print(f"[Image Eval] 已載入 {len(images)} 張公開照片（quality >= 50），開始執行 {len(IMAGE_TRANSFORMS)} 種改動…", flush=True)
    transform_results: list[dict[str, Any]] = []

    for key, label, fn in IMAGE_TRANSFORMS:
        d_pdq_orig: list[int] = []
        d_pdq_dct8: list[int] = []
        d_pdq_pix8: list[int] = []
        d_phash: list[int] = []
        q_mod_list: list[int] = []

        for item in images:
            mod = fn(item["rgb"])
            ref_pdq = item["pdq_hex"]
            ref_ph = item["phash_hex"]

            hx_orig, q_mod = fp.compute_pdq_from_rgb(mod)
            q_mod_list.append(q_mod)
            d_pdq_orig.append(fp.hamming_distance_hex(hx_orig, ref_pdq))

            dct8, _ = fp.compute_pdq_dihedral_dct(mod)
            d_pdq_dct8.append(min(fp.hamming_distance_hex(h, ref_pdq) for _, h in dct8))

            pix8, _ = fp.compute_pdq_dihedral_pixel(mod)
            d_pdq_pix8.append(min(fp.hamming_distance_hex(h, ref_pdq) for _, h in pix8))

            ph_mod = fp.compute_phash64_from_rgb(mod)
            d_phash.append(fp.hamming_distance_hex(ph_mod, ref_ph))

        eligible = [q >= fp.META_DEFAULT_QUALITY_THRESHOLD for q in q_mod_list]
        rec = {
            "key": key,
            "label": label,
            "mod_quality_median": round(float(np.median(q_mod_list)), 1),
            "eligible_count": sum(eligible),
            "pdq_orig": {
                "stats": _dist_stats(d_pdq_orig),
                "hit_rate_pct": _hit_rates(d_pdq_orig, pdq_thrs),
                "quality_gated_hit_rate_pct": _hit_rates(d_pdq_orig, pdq_thrs, eligible),
            },
            "pdq_dct8": {
                "stats": _dist_stats(d_pdq_dct8),
                "hit_rate_pct": _hit_rates(d_pdq_dct8, pdq_thrs),
            },
            "pdq_pix8": {
                "stats": _dist_stats(d_pdq_pix8),
                "hit_rate_pct": _hit_rates(d_pdq_pix8, pdq_thrs),
                "quality_gated_hit_rate_pct": _hit_rates(d_pdq_pix8, pdq_thrs, eligible),
            },
            "phash64": {
                "stats": _dist_stats(d_phash),
                "hit_rate_pct": _hit_rates(d_phash, phash_thrs),
            },
        }
        transform_results.append(rec)
        print(
            f"  - {label:16s} | PDQ原方向 med={rec['pdq_orig']['stats']['median']:5.1f} @31={rec['pdq_orig']['hit_rate_pct']['31']:5.1f}% "
            f"| PDQ8向 med={rec['pdq_pix8']['stats']['median']:5.1f} @31={rec['pdq_pix8']['hit_rate_pct']['31']:5.1f}% "
            f"| pHash med={rec['phash64']['stats']['median']:4.1f} @8={rec['phash64']['hit_rate_pct']['8']:5.1f}% @10={rec['phash64']['hit_rate_pct']['10']:5.1f}%",
            flush=True,
        )

    # 不同圖片之間誤配率（N*(N-1)/2 組異圖配對）
    n = len(images)
    print(f"[Image Eval] 計算不同圖片間誤配率（{n * (n - 1) // 2:,} 組異圖配對）…", flush=True)
    pdq_hexes = [it["pdq_hex"] for it in images]
    phash_hexes = [it["phash_hex"] for it in images]

    # 預先計算每張圖的 pixel-8 與 dct-8 hashes
    pix8_all = [fp.compute_pdq_dihedral_pixel(it["rgb"])[0] for it in images]
    dct8_all = [fp.compute_pdq_dihedral_dct(it["rgb"])[0] for it in images]

    mat_pdq_orig = fp.hamming_distance_matrix(pdq_hexes, pdq_hexes)
    tri_i, tri_j = np.triu_indices(n, k=1)
    neg_pdq_orig = mat_pdq_orig[tri_i, tri_j].tolist()

    # 8 方向對稱下，i 與 j 的異圖最小距離（取查詢端 8 方向對目標端原方向之 min）
    mat_pix8 = np.full((n, n), 256, dtype=np.int32)
    mat_dct8 = np.full((n, n), 256, dtype=np.int32)
    for o_idx in range(8):
        q_pix = [pix8_all[i][o_idx][1] for i in range(n)]
        mat_pix8 = np.minimum(mat_pix8, fp.hamming_distance_matrix(q_pix, pdq_hexes))
        q_dct = [dct8_all[i][o_idx][1] for i in range(n)]
        mat_dct8 = np.minimum(mat_dct8, fp.hamming_distance_matrix(q_dct, pdq_hexes))
    neg_pdq_pix8 = mat_pix8[tri_i, tri_j].tolist()
    neg_pdq_dct8 = mat_dct8[tri_i, tri_j].tolist()

    neg_phash: list[int] = []
    for i, j in zip(tri_i.tolist(), tri_j.tolist()):
        neg_phash.append(fp.hamming_distance_hex(phash_hexes[i], phash_hexes[j]))

    neg_pdq_thrs = [20, 24, 28, 31, 35, 40, 48, 56, 64, 72]
    neg_phash_thrs = [4, 6, 8, 10, 12, 14, 16, 18, 20]

    negatives = {
        "pair_count": int(len(neg_pdq_orig)),
        "pdq_orig": {
            "stats": _dist_stats(neg_pdq_orig),
            "p01": round(float(np.percentile(neg_pdq_orig, 1)), 1),
            "fpr_pct": _hit_rates(neg_pdq_orig, neg_pdq_thrs),
        },
        "pdq_dct8": {
            "stats": _dist_stats(neg_pdq_dct8),
            "p01": round(float(np.percentile(neg_pdq_dct8, 1)), 1),
            "fpr_pct": _hit_rates(neg_pdq_dct8, neg_pdq_thrs),
        },
        "pdq_pix8": {
            "stats": _dist_stats(neg_pdq_pix8),
            "p01": round(float(np.percentile(neg_pdq_pix8, 1)), 1),
            "fpr_pct": _hit_rates(neg_pdq_pix8, neg_pdq_thrs),
        },
        "phash64": {
            "stats": _dist_stats(neg_phash),
            "p01": round(float(np.percentile(neg_phash, 1)), 1),
            "fpr_pct": _hit_rates(neg_phash, neg_phash_thrs),
        },
    }
    print(
        f"  異圖配對({negatives['pair_count']}組): "
        f"PDQ原方向 min={negatives['pdq_orig']['stats']['min']} FPR@31={negatives['pdq_orig']['fpr_pct']['31']}% FPR@48={negatives['pdq_orig']['fpr_pct']['48']}% | "
        f"PDQ8向 min={negatives['pdq_pix8']['stats']['min']} FPR@31={negatives['pdq_pix8']['fpr_pct']['31']}% FPR@48={negatives['pdq_pix8']['fpr_pct']['48']}% | "
        f"pHash min={negatives['phash64']['stats']['min']} FPR@8={negatives['phash64']['fpr_pct']['8']}% FPR@10={negatives['phash64']['fpr_pct']['10']}%",
        flush=True,
    )

    return {
        "sample_counts": {
            "total": len(images),
            "lfw": sum(1 for x in images if x["source"] == "LFW"),
            "fairface": sum(1 for x in images if x["source"] == "FairFace"),
        },
        "transforms": transform_results,
        "negative_pairs": negatives,
    }


def evaluate_image_robust_designs(images: list[dict[str, Any]]) -> dict[str, Any]:
    """評估自動去邊框＋多尺度／多區塊設計（並比較多種防誤配取捨方案）。"""
    n = len(images)
    print(f"\n[Robust Image Eval] 開始評估去邊框與多尺度／多區塊設計（{n} 張圖 × 4,950 組異圖）…", flush=True)

    c3_scales = (0.90, 0.80, 0.70)
    c6_scales = fp.DEFAULT_CENTER_SCALES  # (0.95, 0.90, 0.85, 0.80, 0.75, 0.70)

    t0 = time.perf_counter()
    targets_c6 = []
    queries_orig_c6 = []
    targets_c3 = []
    queries_orig_c3 = []
    for it in images:
        t6 = fp.image_query_frame(it["rgb"], check_dihedral=False, center_scales=c6_scales)
        q6 = fp.image_query_frame(it["rgb"], check_dihedral=True, center_scales=c6_scales)
        targets_c6.append({"id": it["id"], "media_type": "image", "pdq_hex": t6["pdq_hex"], "frames": [t6]})
        queries_orig_c6.append(q6)
        # C3 直接從 C6 過濾出 90/80/70（加上 full、grid2、grid3），不需重複算 PDQ
        keep_c3 = {"full_orig", "full_deborder", "center_90", "center_80", "center_70"}
        t3_regs = [r for r in t6["regions"] if r["name"] in keep_c3 or r["kind"] in ("grid2", "grid3")]
        q3_regs = [r for r in q6["regions"] if r["name"] in keep_c3 or r["kind"] in ("grid2", "grid3")]
        t3 = {**t6, "regions": t3_regs}
        q3 = {**q6, "regions": q3_regs}
        targets_c3.append({"id": it["id"], "media_type": "image", "pdq_hex": t3["pdq_hex"], "frames": [t3]})
        queries_orig_c3.append(q3)

    print(f"  預計算多區塊指紋完成（耗時 {time.perf_counter() - t0:.2f}s，每張 {len(targets_c6[0]['frames'][0]['regions'])} 區）", flush=True)

    design_specs: list[tuple[str, str, str, dict[str, Any]]] = [
        ("baseline_pix8", "舊版基準（原圖八方向 ≤31）", "c6", {"region_mode": "full_only"}),
        ("deborder_only", "僅自動去邊框並列（全圖 ≤31）", "c6", {"region_mode": "deborder_only"}),
        ("c3_any31", "去邊框＋中心(90/80/70)＋2×2/3×3（任一 ≤31）", "c3", {"region_mode": "any_region"}),
        ("c6_any31", "去邊框＋中心(95–70每5%)＋2×2/3×3（任一 ≤31）", "c6", {"region_mode": "any_region"}),
        ("c6_strict26", "去邊框＋C6＋2×2/3×3（全圖 ≤31、子區塊 ≤26）", "c6", {"region_mode": "region_strict", "region_strict_threshold": 26}),
        ("c6_consensus2", "去邊框＋C6＋2×2/3×3（全圖 ≤31 或同方向 ≥2 區塊 ≤31）", "c6", {"region_mode": "consensus_only", "min_region_consensus": 2}),
        ("c6_default", "預設方案（全圖 ≤31、或同方向 ≥2 區塊 ≤31、或單區塊 ≤24）", "c6", {"region_mode": "consensus_or_strict", "region_strict_threshold": 24, "min_region_consensus": 2}),
    ]

    # 1) 4,950 組異圖配對測試
    t_neg = time.perf_counter()
    neg_summary: dict[str, Any] = {}
    for dkey, dlabel, scale_set, kwargs in design_specs:
        q_list = queries_orig_c6 if scale_set == "c6" else queries_orig_c3
        t_list = targets_c6 if scale_set == "c6" else targets_c3
        dists: list[int] = []
        fp_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                r = fp.match_image_regions(
                    q_list[i], t_list[j]["frames"][0], t_list[j],
                    distance_threshold=31, quality_threshold=50, check_dihedral=True, **kwargs,
                )
                if r["min_distance"] is not None:
                    dists.append(r["min_distance"])
                if r["matched"]:
                    fp_count += 1
        pair_count = n * (n - 1) // 2
        neg_summary[dkey] = {
            "label": dlabel,
            "pair_count": pair_count,
            "false_match_count": fp_count,
            "fpr_pct": round(100.0 * fp_count / pair_count, 4),
            "min_dist": int(min(dists)) if dists else 256,
            "p01_dist": round(float(np.percentile(dists, 1)), 1) if dists else 256.0,
            "median_dist": round(float(np.median(dists)), 1) if dists else 256.0,
        }
        print(
            f"  [異圖 4950] {dkey:15s} | 誤配={fp_count:2d} ({neg_summary[dkey]['fpr_pct']:5.2f}%) "
            f"| minDist={neg_summary[dkey]['min_dist']:3d} p01={neg_summary[dkey]['p01_dist']:5.1f}",
            flush=True,
        )
    print(f"  異圖評估耗時 {time.perf_counter() - t_neg:.2f}s", flush=True)

    # 2) 所有標準變形 + 額外抗截圖與非對齊裁切變形
    all_transforms = IMAGE_TRANSFORMS + EXTRA_ROBUST_TRANSFORMS
    keep_c3 = {"full_orig", "full_deborder", "center_90", "center_80", "center_70"}
    transforms_report: list[dict[str, Any]] = []

    for tkey, tlabel, fn in all_transforms:
        per_design_hits: dict[str, int] = {d[0]: 0 for d in design_specs}
        per_design_dists: dict[str, list[int]] = {d[0]: [] for d in design_specs}
        per_design_sources: dict[str, dict[str, int]] = {d[0]: {} for d in design_specs}

        for idx, it in enumerate(images):
            mod = fn(it["rgb"])
            q6 = fp.image_query_frame(mod, check_dihedral=True, center_scales=c6_scales)
            q3 = {**q6, "regions": [r for r in q6["regions"] if r["name"] in keep_c3 or r["kind"] in ("grid2", "grid3")]}
            for dkey, _, scale_set, kwargs in design_specs:
                qf = q6 if scale_set == "c6" else q3
                te = targets_c6[idx] if scale_set == "c6" else targets_c3[idx]
                r = fp.match_image_regions(
                    qf, te["frames"][0], te,
                    distance_threshold=31, quality_threshold=50, check_dihedral=True, **kwargs,
                )
                if r["matched"]:
                    per_design_hits[dkey] += 1
                    src = r.get("match_source", "unknown")
                    per_design_sources[dkey][src] = per_design_sources[dkey].get(src, 0) + 1
                if r["min_distance"] is not None:
                    per_design_dists[dkey].append(r["min_distance"])

        designs_out: dict[str, Any] = {}
        for dkey, _, _, _ in design_specs:
            designs_out[dkey] = {
                "hit_rate_pct": round(100.0 * per_design_hits[dkey] / n, 2),
                "stats": _dist_stats(per_design_dists[dkey]),
                "match_sources": per_design_sources[dkey],
            }
        transforms_report.append({
            "key": tkey,
            "label": tlabel,
            "is_extra": tkey in {k for k, _, _ in EXTRA_ROBUST_TRANSFORMS},
            "designs": designs_out,
        })
        print(
            f"  - {tlabel:22s} | base={designs_out['baseline_pix8']['hit_rate_pct']:5.1f}% "
            f"| deb={designs_out['deborder_only']['hit_rate_pct']:5.1f}% "
            f"| C3={designs_out['c3_any31']['hit_rate_pct']:5.1f}% "
            f"| C6_any={designs_out['c6_any31']['hit_rate_pct']:5.1f}% "
            f"| C6_cons2={designs_out['c6_consensus2']['hit_rate_pct']:5.1f}% "
            f"| C6_def={designs_out['c6_default']['hit_rate_pct']:5.1f}% (med={designs_out['c6_default']['stats']['median']:4.1f})",
            flush=True,
        )

    return {
        "default_design": "c6_default",
        "designs": [{"key": k, "label": lbl} for k, lbl, _, _ in design_specs],
        "negative_pairs": neg_summary,
        "transforms": transforms_report,
    }


# ---------------- 影片 vPDQ 評估 ----------------

def _run_ffmpeg(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg 執行失敗：{' '.join(cmd)}\n{res.stderr[-500:]}")


def _phash_video_match(q_frames: list[dict[str, Any]], t_frames: list[dict[str, Any]], thr: int = 10) -> dict[str, Any]:
    if not q_frames or not t_frames:
        return {"min_dist": 64, "matched_frames": 0, "q_match_pct": 0.0, "matched": False}
    distances = np.asarray([
        [fp.hamming_distance_hex(qf["phash_hex"], tf["phash_hex"]) for tf in t_frames]
        for qf in q_frames
    ])
    hits = distances <= thr
    matched = int(hits.any(axis=1).sum())
    target_matched = int(hits.any(axis=0).sum())
    return {
        "min_dist": int(distances.min()),
        "matched_frames": matched,
        "q_match_pct": round(100.0 * matched / len(q_frames), 1),
        "matched": min(matched, target_matched) >= 2,
    }


def evaluate_videos(n_videos: int = N_DFDC_REAL) -> dict[str, Any]:
    """由 dfdc_train_part_00.zip 挑出 N 部 REAL 原片，單檔解出、算完即刪，測試 vPDQ vs 逐幀 pHash。"""
    with zipfile.ZipFile(DFDC_ZIP, "r") as zf:
        meta = json.loads(zf.read("dfdc_train_part_0/metadata.json"))
        reals = sorted(k for k, v in meta.items() if v.get("label") == "REAL")
        # 挑檔案大小適中（4–13MB）的前 N 部 REAL 原片，確保解碼與轉碼快速穩定
        candidates = []
        for k in reals:
            info = zf.getinfo("dfdc_train_part_0/" + k)
            if 3_000_000 <= info.file_size <= 13_500_000:
                candidates.append(k)
        selected = candidates[:n_videos]

    print(f"[Video Eval] 選定 {len(selected)} 部 DFDC REAL 原片（逐部單檔解出，用完即刪）…", flush=True)

    video_transforms: list[tuple[str, str]] = [
        ("transcode_crf23", "影片轉碼（H.264 CRF 23）"),
        ("transcode_crf35", "影片強壓縮轉碼（H.264 CRF 35）"),
        ("clip_middle", "剪片段（取第 3–8 秒子片段）"),
        ("fps_10", "降影格率至 10 fps"),
        ("fps_5", "降影格率至 5 fps"),
        ("resize_480p", "降解析度至寬度 480px"),
        ("video_hflip", "影片水平翻轉"),
        ("video_letterbox", "影片加手機黑邊／操作條（上下各 14%）"),
        ("video_pillarbox", "影片加左右白邊框（左右各 12%）"),
    ]

    per_transform: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in video_transforms}
    ref_vpdq_entries: list[dict[str, Any]] = []

    for idx, clip_name in enumerate(selected):
        with tempfile.TemporaryDirectory(prefix="dfdc_eval_one_") as tmp_str:
            tmp_dir = Path(tmp_str)
            orig_path = tmp_dir / clip_name
            try:
                with zipfile.ZipFile(DFDC_ZIP, "r") as zf:
                    orig_path.write_bytes(zf.read("dfdc_train_part_0/" + clip_name))

                ref_vpdq = fp.extract_video_vpdq(
                    orig_path,
                    seconds_per_hash=1.0,
                    prune_distance=0,
                    include_phash=True,
                    include_dihedral=True,
                )
                ref_entry = {
                    "id": f"dfdc_real_{idx:02d}",
                    "clip_name": clip_name,
                    "media_type": "video",
                    "duration_s": ref_vpdq["duration_s"],
                    "seconds_per_hash": 1.0,
                    "frames": ref_vpdq["frames"],
                }
                ref_vpdq_entries.append(ref_entry)

                print(
                    f"  [{idx + 1}/{len(selected)}] {clip_name}: 時長 {ref_vpdq['duration_s']:.1f}s, "
                    f"取樣 {ref_vpdq['fingerprint_count']} 幀（高品質 {ref_vpdq['high_quality_count']} 幀）",
                    flush=True,
                )

                # 建立各種改動並即時評測、刪除改動暫存檔
                for tkey, _ in video_transforms:
                    mod_path = tmp_dir / f"mod_{tkey}.mp4"
                    try:
                        if tkey == "transcode_crf23":
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        elif tkey == "transcode_crf35":
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "35", str(mod_path)]
                        elif tkey == "clip_middle":
                            start_s = min(3.0, max(0.0, ref_vpdq["duration_s"] * 0.3))
                            dur_s = min(5.0, max(2.5, ref_vpdq["duration_s"] * 0.5))
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start_s:.2f}", "-i", str(orig_path), "-t", f"{dur_s:.2f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        elif tkey == "fps_10":
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-vf", "fps=10", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        elif tkey == "fps_5":
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-vf", "fps=5", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        elif tkey == "resize_480p":
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-vf", "scale=480:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        elif tkey == "video_hflip":
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-vf", "hflip", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        elif tkey == "video_letterbox":
                            vf = "pad=iw:trunc(ih*1.28/2)*2:0:trunc(ih*0.14/2)*2:color=#121212,drawbox=x=iw*0.33:y=ih-14:w=iw*0.34:h=4:color=white@0.85:t=fill"
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        elif tkey == "video_pillarbox":
                            vf = "pad=trunc(iw*1.24/2)*2:ih:trunc(iw*0.12/2)*2:0:color=#f5f5f5"
                            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_path), "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mod_path)]
                        else:
                            raise ValueError(tkey)

                        _run_ffmpeg(cmd)

                        q_vpdq = fp.extract_video_vpdq(
                            mod_path,
                            seconds_per_hash=1.0,
                            prune_distance=0,
                            include_phash=True,
                            include_dihedral=True,
                            include_deborder=True,
                        )
                        res_orig = fp.match_fingerprint_frames(
                            query_media_type="video",
                            query_frames=q_vpdq["frames"],
                            entry=ref_entry,
                            distance_threshold=31,
                            quality_threshold=50,
                            check_dihedral=False,
                            min_video_match_frames=2,
                            include_video_deborder=False,
                        )
                        res_pix8_base = fp.match_fingerprint_frames(
                            query_media_type="video",
                            query_frames=q_vpdq["frames"],
                            entry=ref_entry,
                            distance_threshold=31,
                            quality_threshold=50,
                            check_dihedral=True,
                            min_video_match_frames=2,
                            include_video_deborder=False,
                        )
                        res_pix8 = fp.match_fingerprint_frames(
                            query_media_type="video",
                            query_frames=q_vpdq["frames"],
                            entry=ref_entry,
                            distance_threshold=31,
                            quality_threshold=50,
                            check_dihedral=True,
                            min_video_match_frames=2,
                            include_video_deborder=True,
                        )
                        res_ph8 = _phash_video_match(q_vpdq["frames"], ref_entry["frames"], thr=8)
                        res_ph10 = _phash_video_match(q_vpdq["frames"], ref_entry["frames"], thr=10)

                        per_transform[tkey].append(
                            {
                                "clip_id": ref_entry["id"],
                                "vpdq_orig_matched": res_orig["matched"],
                                "vpdq_orig_min_dist": res_orig["min_distance"],
                                "vpdq_orig_q_pct": res_orig["query_match_percent"],
                                "vpdq_orig_t_pct": res_orig["target_match_percent"],
                                "vpdq_pix8_base_matched": res_pix8_base["matched"],
                                "vpdq_pix8_base_min_dist": res_pix8_base["min_distance"],
                                "vpdq_pix8_matched": res_pix8["matched"],
                                "vpdq_pix8_min_dist": res_pix8["min_distance"],
                                "vpdq_pix8_q_pct": res_pix8["query_match_percent"],
                                "vpdq_pix8_t_pct": res_pix8["target_match_percent"],
                                "vpdq_pix8_coverage_80": res_pix8["matched"] and max(
                                    res_pix8["query_match_percent"], res_pix8["target_match_percent"]
                                ) >= 80.0,
                                "vpdq_debordered": bool(q_vpdq.get("debordered")),
                                "phash_min_dist": res_ph8["min_dist"],
                                "phash_matched_8": res_ph8["matched"],
                                "phash_q_pct_8": res_ph8["q_match_pct"],
                                "phash_matched_10": res_ph10["matched"],
                                "phash_q_pct_10": res_ph10["q_match_pct"],
                            }
                        )
                    finally:
                        mod_path.unlink(missing_ok=True)
            finally:
                orig_path.unlink(missing_ok=True)
        # TemporaryDirectory 退出時即自動刪除所有殘留檔

    # 彙總每種影片改動指標
    transform_summary: list[dict[str, Any]] = []
    for tkey, label in video_transforms:
        rows = per_transform[tkey]
        n_r = len(rows)
        summary = {
            "key": tkey,
            "label": label,
            "n_videos": n_r,
            "vpdq_orig": {
                "hit_rate_pct": round(100.0 * sum(1 for r in rows if r["vpdq_orig_matched"]) / n_r, 1),
                "min_dist_median": round(float(np.median([r["vpdq_orig_min_dist"] for r in rows])), 1),
                "min_dist_max": int(max(r["vpdq_orig_min_dist"] for r in rows)),
                "query_match_pct_mean": round(float(np.mean([r["vpdq_orig_q_pct"] for r in rows])), 1),
                "target_match_pct_mean": round(float(np.mean([r["vpdq_orig_t_pct"] for r in rows])), 1),
            },
            "vpdq_pix8_base": {
                "hit_rate_pct": round(100.0 * sum(1 for r in rows if r["vpdq_pix8_base_matched"]) / n_r, 1),
                "min_dist_median": round(float(np.median([r["vpdq_pix8_base_min_dist"] for r in rows])), 1),
            },
            "vpdq_pix8": {
                "hit_rate_pct": round(100.0 * sum(1 for r in rows if r["vpdq_pix8_matched"]) / n_r, 1),
                "hit_rate_pct_coverage_80": round(100.0 * sum(r["vpdq_pix8_coverage_80"] for r in rows) / n_r, 1),
                "min_dist_median": round(float(np.median([r["vpdq_pix8_min_dist"] for r in rows])), 1),
                "min_dist_max": int(max(r["vpdq_pix8_min_dist"] for r in rows)),
                "query_match_pct_mean": round(float(np.mean([r["vpdq_pix8_q_pct"] for r in rows])), 1),
                "target_match_pct_mean": round(float(np.mean([r["vpdq_pix8_t_pct"] for r in rows])), 1),
                "deborder_triggered_count": sum(1 for r in rows if r["vpdq_debordered"]),
            },
            "phash64": {
                "hit_rate_pct_8": round(100.0 * sum(1 for r in rows if r["phash_matched_8"]) / n_r, 1),
                "hit_rate_pct_10": round(100.0 * sum(1 for r in rows if r["phash_matched_10"]) / n_r, 1),
                "min_dist_median": round(float(np.median([r["phash_min_dist"] for r in rows])), 1),
                "query_match_pct_mean_8": round(float(np.mean([r["phash_q_pct_8"] for r in rows])), 1),
                "query_match_pct_mean_10": round(float(np.mean([r["phash_q_pct_10"] for r in rows])), 1),
            },
        }
        transform_summary.append(summary)
        print(
            f"  - {label:26s} | vPDQ舊8向={summary['vpdq_pix8_base']['hit_rate_pct']:5.1f}% (med={summary['vpdq_pix8_base']['min_dist_median']:4.1f}) "
            f"| vPDQ去邊8向={summary['vpdq_pix8']['hit_rate_pct']:5.1f}% (med={summary['vpdq_pix8']['min_dist_median']:4.1f}) "
            f"| pHash@8={summary['phash64']['hit_rate_pct_8']:5.1f}% @10={summary['phash64']['hit_rate_pct_10']:5.1f}%",
            flush=True,
        )

    # 不同 REAL 影片配對誤配率（前後對照：不含去邊框 vs 含去邊框並列）
    neg_pairs = []
    for i in range(len(ref_vpdq_entries)):
        for j in range(i + 1, len(ref_vpdq_entries)):
            e_i = ref_vpdq_entries[i]
            e_j = ref_vpdq_entries[j]
            r_v_base = fp.match_fingerprint_frames(
                query_media_type="video",
                query_frames=e_i["frames"],
                entry=e_j,
                distance_threshold=31,
                quality_threshold=50,
                check_dihedral=True,
                min_video_match_frames=2,
                include_video_deborder=False,
            )
            r_v = fp.match_fingerprint_frames(
                query_media_type="video",
                query_frames=e_i["frames"],
                entry=e_j,
                distance_threshold=31,
                quality_threshold=50,
                check_dihedral=True,
                min_video_match_frames=2,
                include_video_deborder=True,
            )
            r_p8 = _phash_video_match(e_i["frames"], e_j["frames"], thr=8)
            r_p10 = _phash_video_match(e_i["frames"], e_j["frames"], thr=10)
            neg_pairs.append(
                {
                    "pair": f"{e_i['id']}_vs_{e_j['id']}",
                    "vpdq_base_false_match": r_v_base["matched"],
                    "vpdq_min_dist": r_v["min_distance"],
                    "vpdq_matched_frames": r_v["matched_frame_count"],
                    "vpdq_false_match": r_v["matched"],
                    "vpdq_max_side_coverage_pct": max(r_v["query_match_percent"], r_v["target_match_percent"]),
                    "phash_min_dist": r_p8["min_dist"],
                    "phash_false_match_8": r_p8["matched"],
                    "phash_false_match_10": r_p10["matched"],
                }
            )

    n_np = len(neg_pairs)
    video_negatives = {
        "pair_count": n_np,
        "vpdq_base_false_match_count": sum(1 for p in neg_pairs if p["vpdq_base_false_match"]),
        "vpdq_base_fpr_pct": round(100.0 * sum(1 for p in neg_pairs if p["vpdq_base_false_match"]) / max(1, n_np), 2),
        "vpdq_min_dist_overall": int(min(p["vpdq_min_dist"] for p in neg_pairs)) if neg_pairs else 256,
        "vpdq_min_dist_median": round(float(np.median([p["vpdq_min_dist"] for p in neg_pairs])), 1) if neg_pairs else 256.0,
        "vpdq_false_match_count": sum(1 for p in neg_pairs if p["vpdq_false_match"]),
        "vpdq_fpr_pct": round(100.0 * sum(1 for p in neg_pairs if p["vpdq_false_match"]) / max(1, n_np), 2),
        "vpdq_coverage_80_count": sum(p["vpdq_false_match"] and p["vpdq_max_side_coverage_pct"] >= 80.0 for p in neg_pairs),
        "phash_min_dist_overall": int(min(p["phash_min_dist"] for p in neg_pairs)) if neg_pairs else 64,
        "phash_false_match_8": sum(1 for p in neg_pairs if p["phash_false_match_8"]),
        "phash_fpr_pct_8": round(100.0 * sum(1 for p in neg_pairs if p["phash_false_match_8"]) / max(1, n_np), 2),
        "phash_false_match_10": sum(1 for p in neg_pairs if p["phash_false_match_10"]),
        "phash_fpr_pct_10": round(100.0 * sum(1 for p in neg_pairs if p["phash_false_match_10"]) / max(1, n_np), 2),
    }
    print(
        f"  不同 REAL 影片配對({n_np}組): "
        f"vPDQ@31 minDist={video_negatives['vpdq_min_dist_overall']} FPR={video_negatives['vpdq_fpr_pct']}% | "
        f"pHash minDist={video_negatives['phash_min_dist_overall']} FPR@8={video_negatives['phash_fpr_pct_8']}% FPR@10={video_negatives['phash_fpr_pct_10']}%",
        flush=True,
    )

    return {
        "video_count": len(ref_vpdq_entries),
        "clips_used": [e["clip_name"] for e in ref_vpdq_entries],
        "transforms": transform_summary,
        "negative_pairs": video_negatives,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    images = load_public_images()
    img_report = evaluate_images(images)
    robust_report = evaluate_image_robust_designs(images)
    vid_report = evaluate_videos()

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": elapsed_s,
        "seed": RNG_SEED,
        "implementations": {
            "pdq": {
                "package": f"pdqhash=={version('pdqhash')}",
                "binding_license": "MIT (faustomorales/pdqhash-python)",
                "core_source": "Meta ThreatExchange C++ PDQ (facebook/ThreatExchange/pdq)",
                "core_license": "BSD-3-Clause",
                "robust_extension": "自動去邊框並列 + 中心多尺度(95%–70%) + 2×2/3×3 重疊網格 + 同方向共識或高信心子區塊(≤24)",
            },
            "vpdq": {
                "source": "Meta ThreatExchange vPDQ (facebook/ThreatExchange/vpdq)",
                "package": f"vpdq=={version('vpdq')}",
                "package_license": "BSD-2-Clause",
                "repository_license": "BSD-3-Clause",
                "note": "官方 C++ 抽幀與 PDQ，預設約 1 fps，並支援跨幀自動去邊框並列比對。影片雙方各需至少兩個品質達標的影格通過距離門檻。",
            },
            "phash": {
                "algorithm": "64-bit DCT pHash (32x32 灰階 → 8x8 DCT → AC 中位數二值化)",
            },
        },
        "image_eval": img_report,
        "image_robust_eval": robust_report,
        "video_eval": vid_report,
    }

    json_path = OUT_DIR / "hash_eval_metrics.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] 評估完成（耗時 {elapsed_s}s），結果已輸出至 {json_path}", flush=True)


if __name__ == "__main__":
    # 收到終止訊號時也讓暫存目錄與解出的原片正常清理。
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
