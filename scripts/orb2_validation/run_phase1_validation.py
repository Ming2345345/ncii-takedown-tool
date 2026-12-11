"""強化版 ORB 第二關（ORB-Full）大規模零誤判複驗腳本（階段一）。

嚴格遵守：
1. 演算法、參數與門檻（>= 22）與上一輪 scripts/sscd_eval/run_stage2_eval.py 之 ORB-Full 完全一致，
   絕不看了結果再調整。
2. 排除上一輪（eval_20261203_v1 / clean / final）用過的所有 FairFace（510 張）與 DFDC（62 支 REAL
   及其 849 支 FAKE 衍生片）與合成圖種子，並以檔案雜湊排除資料集內完全相同的位元組重複檔。
3. 事先定義分組規則，將「無關組」與「同一場景／同一場次／同一人同背景組」完全分開統計。
4. 記憶體串流讀取 FairFace ZIP、單檔暫存即刪抽取 DFDC 影格，絕不整包解壓，亦絕不碰任何私人照片。
5. 一併以同一函式重算上一輪困難案例（results/sscd_eval/samples/eval_20261203_final）的救回率作為對照。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import os
import random
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
FAIRFACE_DIR = Path.home() / "Datasets" / "fairface"
FAIRFACE_ZIP = FAIRFACE_DIR / "fairface-img-margin125-trainval.zip"
FAIRFACE_VAL_CSV = FAIRFACE_DIR / "fairface_label_val.csv"
FAIRFACE_TRAIN_CSV = FAIRFACE_DIR / "fairface_label_train.csv"
LFW_DIR = Path.home() / "Datasets" / "lfw" / "extracted" / "lfw"
DFDC_ZIP = Path.home() / "Downloads" / "dfdc_train_part_00.zip"
PRIOR_SAMPLES_ROOT = ROOT / "results" / "sscd_eval" / "samples"
PRIOR_FINAL_DIR = PRIOR_SAMPLES_ROOT / "eval_20261203_final"
OUT_DIR = ROOT / "results" / "orb2_validation"

# 固定門檻與 ORB-Full 參數（與 scripts/sscd_eval/run_stage2_eval.py 完全一致）
FIXED_THRESHOLD = 22
ORB_NFEATURES = 1000
ORB_MAX_SIDE = 640
ORB_DESC_BYTES = 32  # 256-bit
ORB_FAST_THRESHOLD = 10
ORB_SCALE_FACTOR = 1.2
ORB_RATIO_THRESH = 0.75
ORB_MAX_DESC_DIST = 64
ORB_REPROJ_THRESH = 5.0
ORB_MIN_COV = 0.015

SEED = 20261204


# --------------------------- ORB-Full（與上一輪完全一致） ---------------------------

def extract_orb_from_bgr(bgr: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
    """與 run_stage2_eval.py::extract_orb_features 完全相同的參數與前處理。"""
    if bgr is None or bgr.size == 0:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if max(h, w) > ORB_MAX_SIDE:
        sc = ORB_MAX_SIDE / max(h, w)
        gray = cv2.resize(
            gray,
            (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = gray.shape
    if min(h, w) < 32:
        return None
    det = cv2.ORB_create(
        nfeatures=ORB_NFEATURES,
        scaleFactor=ORB_SCALE_FACTOR,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31,
        fastThreshold=ORB_FAST_THRESHOLD,
    )
    kps, des = det.detectAndCompute(gray, None)
    if des is None or len(kps) < 8:
        return None
    pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
    q_pts = np.rint(pts / 2.0).astype(np.int32)
    _, uniq_idx = np.unique(q_pts, axis=0, return_index=True)
    uniq_idx = np.sort(uniq_idx)[:ORB_NFEATURES]
    if len(uniq_idx) < 8:
        return None
    des_out = np.ascontiguousarray(des[uniq_idx, :ORB_DESC_BYTES])
    return pts[uniq_idx], des_out, (w, h)


def extract_orb_from_path(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return extract_orb_from_bgr(bgr)


def extract_orb_from_jpeg_bytes(raw: bytes, *, crop_34: bool = False) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
    buf = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    if crop_34:
        h, w = bgr.shape[:2]
        cw = int(round(h * 3 / 4))
        x0 = max(0, (w - cw) // 2)
        bgr = bgr[:, x0 : x0 + cw]
    return extract_orb_from_bgr(bgr)


def orb_pair_inliers(
    feat_a: tuple[np.ndarray, np.ndarray, tuple[int, int]] | None,
    feat_b: tuple[np.ndarray, np.ndarray, tuple[int, int]] | None,
    *,
    matcher: cv2.BFMatcher | None = None,
) -> int:
    """與 run_stage2_eval.py::orb_pair_inliers 完全一致的幾何驗證與分數計算。"""
    if feat_a is None or feat_b is None:
        return 0
    pts_a, des_a, (wa, ha) = feat_a
    pts_b, des_b, (wb, hb) = feat_b
    if len(des_a) < 8 or len(des_b) < 8:
        return 0

    bf = matcher if matcher is not None else cv2.BFMatcher(cv2.NORM_HAMMING)
    raw = bf.knnMatch(des_a, des_b, k=2)
    best_by_b: dict[int, tuple[int, float]] = {}
    for pair in raw:
        if len(pair) < 2:
            continue
        m1, m2 = pair
        if m1.distance > ORB_MAX_DESC_DIST or m1.distance >= ORB_RATIO_THRESH * m2.distance:
            continue
        prev = best_by_b.get(m1.trainIdx)
        if prev is None or m1.distance < prev[1]:
            best_by_b[m1.trainIdx] = (m1.queryIdx, m1.distance)

    if len(best_by_b) < 8:
        return 0

    idx_a = [qa for qa, _ in best_by_b.values()]
    idx_b = list(best_by_b.keys())
    src = pts_a[idx_a].reshape(-1, 1, 2)
    dst = pts_b[idx_b].reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, ORB_REPROJ_THRESH, maxIters=1000, confidence=0.995
    )
    if H is None or mask is None:
        return 0
    inlier_mask = mask.ravel().astype(bool)
    n_inliers = int(inlier_mask.sum())
    if n_inliers < 8:
        return 0

    if abs(float(np.linalg.det(H[:2, :2]))) < 1e-4:
        return 0
    in_a = pts_a[idx_a][inlier_mask]
    in_b = pts_b[idx_b][inlier_mask]
    cov_a = cv2.contourArea(cv2.convexHull(in_a)) / float(wa * ha)
    cov_b = cv2.contourArea(cv2.convexHull(in_b)) / float(wb * hb)
    if cov_a < ORB_MIN_COV or cov_b < ORB_MIN_COV:
        return 0
    return n_inliers


# --------------------------- 合成圖生成器（獨立種子） ---------------------------

SYNTH_TEMPLATES = [
    {"size": (640, 480), "bg_top": (32, 54, 92), "bg_bot": (190, 145, 110), "palette": [(230, 88, 72), (242, 198, 78), (68, 178, 152), (245, 240, 228)]},
    {"size": (800, 450), "bg_top": (22, 68, 56), "bg_bot": (132, 186, 150), "palette": [(245, 134, 62), (248, 226, 120), (54, 108, 178), (235, 238, 240)]},
    {"size": (512, 512), "bg_top": (78, 42, 86), "bg_bot": (212, 132, 146), "palette": [(250, 210, 88), (82, 194, 218), (46, 52, 78), (242, 236, 230)]},
    {"size": (480, 640), "bg_top": (48, 56, 68), "bg_bot": (162, 172, 184), "palette": [(222, 74, 96), (72, 152, 222), (238, 186, 66), (40, 44, 52)]},
    {"size": (640, 480), "bg_top": (122, 76, 42), "bg_bot": (228, 196, 156), "palette": [(68, 112, 74), (192, 68, 58), (58, 86, 132), (250, 246, 234)]},
    {"size": (720, 480), "bg_top": (26, 36, 58), "bg_bot": (88, 128, 168), "palette": [(246, 164, 58), (224, 92, 132), (96, 214, 168), (244, 244, 248)]},
    {"size": (600, 600), "bg_top": (92, 34, 48), "bg_bot": (222, 164, 124), "palette": [(56, 142, 168), (244, 214, 92), (48, 88, 66), (248, 242, 234)]},
]


def make_synthetic_bgr(template_idx: int, fg_seed: int, *, shared_bg_seed: int | None = None) -> np.ndarray:
    tpl = SYNTH_TEMPLATES[template_idx % len(SYNTH_TEMPLATES)]
    w, h = tpl["size"]
    bg_seed = shared_bg_seed if shared_bg_seed is not None else (fg_seed * 17 + template_idx * 131)
    rng_bg = random.Random(bg_seed)
    nrng = np.random.default_rng(bg_seed)
    t0 = np.clip(np.array(tpl["bg_top"], dtype=np.float32) + nrng.uniform(-35, 35, 3), 0, 255)
    t1 = np.clip(np.array(tpl["bg_bot"], dtype=np.float32) + nrng.uniform(-35, 35, 3), 0, 255)
    angle = rng_bg.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx / w - 0.5) * math.cos(angle) + (yy / h - 0.5) * math.sin(angle) + 0.5
    grad = np.clip(proj, 0.0, 1.0)[:, :, None]
    arr = t0[None, None, :] * (1.0 - grad) + t1[None, None, :] * grad
    for grid_div, amp in [(24, 28.0), (10, 16.0)]:
        gh, gw = max(4, h // grid_div), max(4, w // grid_div)
        noise = nrng.normal(0.0, amp, (gh, gw, 3)).astype(np.float32)
        arr = arr + cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    rng = random.Random(fg_seed)
    draw = ImageDraw.Draw(img)
    pal = tpl["palette"]
    n_objs = rng.randint(18, 30)
    for i in range(n_objs):
        color = pal[rng.randrange(len(pal))]
        jitter = tuple(max(0, min(255, c + rng.randint(-45, 45))) for c in color)
        outline = tuple(max(0, min(255, c + rng.randint(-60, 60))) for c in pal[(i + 1) % len(pal)])
        cx = rng.randint(int(w * 0.06), int(w * 0.94))
        cy = rng.randint(int(h * 0.06), int(h * 0.94))
        rx = rng.randint(max(14, w // 26), max(38, w // 6))
        ry = rng.randint(max(14, h // 26), max(38, h // 6))
        kind = rng.choice(["poly", "rect", "ellipse", "arc", "lines"])
        if kind == "poly":
            n_v = rng.randint(3, 7)
            pts = []
            base_ang = rng.uniform(0, 2 * math.pi)
            for k in range(n_v):
                ang = base_ang + 2 * math.pi * k / n_v + rng.uniform(-0.2, 0.2)
                rr = rng.uniform(0.55, 1.25)
                pts.append((cx + int(math.cos(ang) * rx * rr), cy + int(math.sin(ang) * ry * rr)))
            draw.polygon(pts, fill=jitter, outline=outline)
        elif kind == "rect":
            draw.rounded_rectangle(
                (cx - rx, cy - ry, cx + rx, cy + ry),
                radius=max(3, min(rx, ry) // 4),
                fill=jitter,
                outline=outline,
                width=rng.randint(2, 4),
            )
        elif kind == "ellipse":
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=jitter, outline=outline, width=rng.randint(2, 4))
        elif kind == "arc":
            draw.pieslice(
                (cx - rx, cy - ry, cx + rx, cy + ry),
                start=rng.randint(0, 180),
                end=rng.randint(185, 355),
                fill=jitter,
                outline=outline,
            )
        else:
            for _ in range(rng.randint(3, 6)):
                x1 = cx + rng.randint(-rx, rx)
                y1 = cy + rng.randint(-ry, ry)
                x2 = cx + rng.randint(-rx, rx)
                y2 = cy + rng.randint(-ry, ry)
                draw.line((x1, y1, x2, y2), fill=jitter, width=rng.randint(2, 5))
    rgb = np.asarray(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# --------------------------- 排除上一輪樣本 ---------------------------

def load_prior_exclusions() -> tuple[set[str], set[str]]:
    """收集上一輪全部 3 個 sscd_eval manifest 用過的 FairFace 與 DFDC 樣本。"""
    used_ff: set[str] = set()
    used_dfdc: set[str] = set()
    for mf in sorted(PRIOR_SAMPLES_ROOT.glob("*/manifest.json")):
        d = json.loads(mf.read_text(encoding="utf-8"))
        for item in d.get("bases", []) + d.get("negatives", []):
            ref = item.get("orig_ref", "")
            src = item.get("source", item.get("group", ""))
            if "fairface" in src or ref.startswith(("train/", "val/")):
                used_ff.add(ref)
            if "dfdc" in src or ref.endswith(".mp4"):
                used_dfdc.add(ref)
    return used_ff, used_dfdc


# --------------------------- 平行工作行程 ---------------------------

_W_KNOWN_FEATS: list[tuple[np.ndarray, np.ndarray, tuple[int, int]] | None] = []
_W_KNOWN_META: list[dict[str, Any]] = []
_W_FF_ZIP: zipfile.ZipFile | None = None
_W_MATCHER: cv2.BFMatcher | None = None


def _init_worker(
    known_feats: list[tuple[np.ndarray, np.ndarray, tuple[int, int]] | None],
    known_meta: list[dict[str, Any]],
    open_ff_zip: bool = False,
) -> None:
    global _W_KNOWN_FEATS, _W_KNOWN_META, _W_FF_ZIP, _W_MATCHER
    cv2.setNumThreads(1)
    _W_KNOWN_FEATS = known_feats
    _W_KNOWN_META = known_meta
    _W_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING)
    if open_ff_zip:
        _W_FF_ZIP = zipfile.ZipFile(FAIRFACE_ZIP, "r")


def _classify_pair(item: dict[str, Any], known: dict[str, Any]) -> str:
    """事前固定好的分組規則（僅依資料來源、人名、影片／腳架群組或合成背景種子判定）。"""
    src = item["source"]
    ksrc = known["source"]

    if src == "fairface":
        return "unrelated:fairface"

    if src == "lfw":
        if ksrc == "lfw" and item["person"] == known["person"]:
            return "same_scene:lfw_same_person"
        return "unrelated:lfw_diff_person"

    if src == "dfdc":
        if ksrc == "dfdc":
            if item["original_clip"] == known["clip_name"]:
                return "same_scene:dfdc_same_clip_or_swap"
            if item["scene_cluster"] == known["scene_cluster"]:
                return "same_scene:dfdc_same_tripod_cluster"
            return "unrelated:dfdc_diff_scene"
        return "unrelated:dfdc_vs_other"

    if src == "synthetic_unrelated":
        return "unrelated:synthetic"

    if src == "synthetic_shared_bg":
        if ksrc == "synthetic" and item["shared_known_id"] == known["id"]:
            return "same_scene:synth_shared_bg"
        return "unrelated:synthetic"

    raise ValueError(f"Unknown source: {src}")


def _score_one_feature_against_known(
    item: dict[str, Any],
    feat: tuple[np.ndarray, np.ndarray, tuple[int, int]] | None,
) -> dict[str, Any]:
    """對單張可疑圖與全部已知清單計算 ORB-Full 分數，回傳各分組統計與門檻命中。"""
    hist_by_group: dict[str, Counter[int]] = defaultdict(Counter)
    hits: list[dict[str, Any]] = []
    top_pairs: dict[str, list[tuple[int, str, str]]] = defaultdict(list)

    for ki, kmeta in enumerate(_W_KNOWN_META):
        group = _classify_pair(item, kmeta)
        sc = orb_pair_inliers(feat, _W_KNOWN_FEATS[ki], matcher=_W_MATCHER)
        hist_by_group[group][sc] += 1
        if sc >= FIXED_THRESHOLD:
            hits.append({
                "group": group,
                "suspicious_id": item["id"],
                "suspicious_ref": item["ref"],
                "known_id": kmeta["id"],
                "known_ref": kmeta["ref"],
                "score": sc,
            })
        elif sc >= 14:
            # 紀錄接近門檻（14..21）的最高分案例供報告附錄檢視
            top_pairs[group].append((sc, item["ref"], kmeta["ref"]))

    return {
        "hist": {g: dict(c) for g, c in hist_by_group.items()},
        "hits": hits,
        "near": {g: v for g, v in top_pairs.items()},
        "valid_feat": feat is not None,
    }


def _eval_fairface_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    assert _W_FF_ZIP is not None
    agg_hist: dict[str, Counter[int]] = defaultdict(Counter)
    agg_hits: list[dict[str, Any]] = []
    agg_near: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    valid_cnt = 0
    hit_images_by_group: dict[str, int] = defaultdict(int)

    for item in items:
        raw = _W_FF_ZIP.read(item["zip_member"])
        feat = extract_orb_from_jpeg_bytes(raw, crop_34=item.get("crop_34", False))
        res = _score_one_feature_against_known(item, feat)
        if res["valid_feat"]:
            valid_cnt += 1
        for g, c in res["hist"].items():
            agg_hist[g].update(c)
        agg_hits.extend(res["hits"])
        hit_groups = {h["group"] for h in res["hits"]}
        for g in hit_groups:
            hit_images_by_group[g] += 1
        for g, nl in res["near"].items():
            agg_near[g].extend(nl)

    # 每批只留各組前 10 高分接近案，節省 IPC 記憶體
    trimmed_near = {g: sorted(v, key=lambda x: -x[0])[:10] for g, v in agg_near.items()}
    return {
        "count": len(items),
        "valid": valid_cnt,
        "hist": {g: dict(c) for g, c in agg_hist.items()},
        "hits": agg_hits,
        "hit_images_by_group": dict(hit_images_by_group),
        "near": trimmed_near,
    }


def _eval_lfw_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    agg_hist: dict[str, Counter[int]] = defaultdict(Counter)
    agg_hits: list[dict[str, Any]] = []
    agg_near: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    valid_cnt = 0
    hit_images_by_group: dict[str, int] = defaultdict(int)

    for item in items:
        feat = extract_orb_from_path(Path(item["path"]))
        res = _score_one_feature_against_known(item, feat)
        if res["valid_feat"]:
            valid_cnt += 1
        for g, c in res["hist"].items():
            agg_hist[g].update(c)
        agg_hits.extend(res["hits"])
        for g in {h["group"] for h in res["hits"]}:
            hit_images_by_group[g] += 1
        for g, nl in res["near"].items():
            agg_near[g].extend(nl)

    trimmed_near = {g: sorted(v, key=lambda x: -x[0])[:15] for g, v in agg_near.items()}
    return {
        "count": len(items),
        "valid": valid_cnt,
        "hist": {g: dict(c) for g, c in agg_hist.items()},
        "hits": agg_hits,
        "hit_images_by_group": dict(hit_images_by_group),
        "near": trimmed_near,
    }


def _eval_synth_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    agg_hist: dict[str, Counter[int]] = defaultdict(Counter)
    agg_hits: list[dict[str, Any]] = []
    agg_near: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    valid_cnt = 0
    hit_images_by_group: dict[str, int] = defaultdict(int)

    for item in items:
        bgr = make_synthetic_bgr(
            item["tpl_idx"],
            item["fg_seed"],
            shared_bg_seed=item.get("shared_bg_seed"),
        )
        feat = extract_orb_from_bgr(bgr)
        res = _score_one_feature_against_known(item, feat)
        if res["valid_feat"]:
            valid_cnt += 1
        for g, c in res["hist"].items():
            agg_hist[g].update(c)
        agg_hits.extend(res["hits"])
        for g in {h["group"] for h in res["hits"]}:
            hit_images_by_group[g] += 1
        for g, nl in res["near"].items():
            agg_near[g].extend(nl)

    trimmed_near = {g: sorted(v, key=lambda x: -x[0])[:10] for g, v in agg_near.items()}
    return {
        "count": len(items),
        "valid": valid_cnt,
        "hist": {g: dict(c) for g, c in agg_hist.items()},
        "hits": agg_hits,
        "hit_images_by_group": dict(hit_images_by_group),
        "near": trimmed_near,
    }


def _eval_dfdc_clip_batch(clip_specs: list[dict[str, Any]]) -> dict[str, Any]:
    """單檔記憶體讀出→暫存抽幀→立刻刪除，並即時跑 ORB-Full 比對。"""
    agg_hist: dict[str, Counter[int]] = defaultdict(Counter)
    agg_hits: list[dict[str, Any]] = []
    agg_near: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    valid_cnt = 0
    total_frames = 0
    hit_images_by_group: dict[str, int] = defaultdict(int)

    with zipfile.ZipFile(DFDC_ZIP, "r") as zf, tempfile.TemporaryDirectory() as td:
        tmp_mp4 = Path(td) / "clip.mp4"
        for spec in clip_specs:
            member = f"dfdc_train_part_0/{spec['clip_name']}"
            try:
                tmp_mp4.write_bytes(zf.read(member))
                cap = cv2.VideoCapture(str(tmp_mp4))
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if n_frames <= 0:
                    cap.release()
                    continue
                for frac in spec["frame_fracs"]:
                    idx = min(max(10, int(round(n_frames * frac))), max(0, n_frames - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        continue
                    # 縮至最大邊 720（與上一輪 DFDC 抽幀一致）
                    h, w = bgr.shape[:2]
                    if max(h, w) > 720:
                        sc = 720 / max(h, w)
                        bgr = cv2.resize(
                            bgr,
                            (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    feat = extract_orb_from_bgr(bgr)
                    frame_item = {
                        "id": f"dfdc_{spec['clip_name']}_f{idx}",
                        "ref": f"{spec['clip_name']}@f{idx}({spec['label']},orig={spec['original_clip']},cl={spec['scene_cluster']})",
                        "source": "dfdc",
                        "clip_name": spec["clip_name"],
                        "original_clip": spec["original_clip"],
                        "scene_cluster": spec["scene_cluster"],
                    }
                    res = _score_one_feature_against_known(frame_item, feat)
                    total_frames += 1
                    if res["valid_feat"]:
                        valid_cnt += 1
                    for g, c in res["hist"].items():
                        agg_hist[g].update(c)
                    agg_hits.extend(res["hits"])
                    for g in {h["group"] for h in res["hits"]}:
                        hit_images_by_group[g] += 1
                    for g, nl in res["near"].items():
                        agg_near[g].extend(nl)
                cap.release()
            finally:
                tmp_mp4.unlink(missing_ok=True)

    trimmed_near = {g: sorted(v, key=lambda x: -x[0])[:15] for g, v in agg_near.items()}
    return {
        "count": total_frames,
        "valid": valid_cnt,
        "hist": {g: dict(c) for g, c in agg_hist.items()},
        "hits": agg_hits,
        "hit_images_by_group": dict(hit_images_by_group),
        "near": trimmed_near,
    }


# --------------------------- 分數分布統計 ---------------------------

def stats_from_hist(hist: dict[int, int]) -> dict[str, Any]:
    total = sum(hist.values())
    if total == 0:
        return {"pairs": 0, "fp_pairs": 0, "max": 0, "p99": 0, "p999": 0, "p9999": 0, "nonzero_pairs": 0}
    items = sorted(hist.items())
    max_v = items[-1][0]
    fp_pairs = sum(cnt for sc, cnt in items if sc >= FIXED_THRESHOLD)
    nonzero_pairs = sum(cnt for sc, cnt in items if sc > 0)

    def _pct(p: float) -> int:
        # 離散上分位數（0-based ceil(p/100 * total) - 1）
        target = max(1, math.ceil((p / 100.0) * total))
        cum = 0
        for sc, cnt in items:
            cum += cnt
            if cum >= target:
                return sc
        return max_v

    return {
        "pairs": total,
        "fp_pairs": fp_pairs,
        "fp_rate": round(fp_pairs / total, 8),
        "nonzero_pairs": nonzero_pairs,
        "max": max_v,
        "p99": _pct(99.0),
        "p999": _pct(99.9),
        "p9999": _pct(99.99),
    }


# --------------------------- 重算上一輪困難案例救回率 ---------------------------

_PRIOR_FEATS: dict[str, Any] = {}


def _init_prior_worker(feats: dict[str, Any]) -> None:
    global _PRIOR_FEATS, _W_MATCHER
    cv2.setNumThreads(1)
    _PRIOR_FEATS = feats
    _W_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING)


def _eval_prior_chunk(pairs: list[tuple[str, str]]) -> list[int]:
    return [orb_pair_inliers(_PRIOR_FEATS[a], _PRIOR_FEATS[b], matcher=_W_MATCHER) for a, b in pairs]


def recompute_prior_hard_cases(workers: int) -> dict[str, Any]:
    """用同一套 ORB-Full 函式重算 eval_20261203_final 的困難案例救回率與多門檻敏感度。"""
    print("\n[對照] 重算上一輪困難案例救回率（results/sscd_eval/samples/eval_20261203_final）...")
    t0 = time.perf_counter()
    manifest = json.loads((PRIOR_FINAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    stage1 = json.loads((PRIOR_FINAL_DIR / "stage1_results.json").read_text(encoding="utf-8"))
    bases = manifest["bases"]
    queries = manifest["queries"]
    specs = manifest["transform_specs"]

    s1_by_id = {r["id"]: r for r in stage1["positive_results"]}
    s1_miss_mask = np.array([not s1_by_id[q["id"]]["hit_correct"] for q in queries], dtype=bool)
    real_mask = np.array([q["base_source"] != "synthetic" for q in queries], dtype=bool)
    base_idx_map = {b["id"]: i for i, b in enumerate(bases)}

    feats: dict[str, Any] = {}
    for item in bases + queries:
        feats[item["id"]] = extract_orb_from_path(PRIOR_FINAL_DIR / item["path"])

    pos_pairs = [(q["id"], b["id"]) for q in queries for b in bases]
    chunk_sz = max(64, len(pos_pairs) // (workers * 6))
    chunks = [pos_pairs[i : i + chunk_sz] for i in range(0, len(pos_pairs), chunk_sz)]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_prior_worker, initargs=(feats,)
    ) as ex:
        nested = list(ex.map(_eval_prior_chunk, chunks))
    scores = np.array([v for ch in nested for v in ch], dtype=np.int32).reshape(len(queries), len(bases))

    true_scores = np.array([scores[qi, base_idx_map[q["base_id"]]] for qi, q in enumerate(queries)], dtype=np.int32)

    def _eval_thr(thr: int) -> dict[str, Any]:
        hits = true_scores >= thr
        wrong = 0
        for qi, q in enumerate(queries):
            bi = base_idx_map[q["base_id"]]
            row = scores[qi]
            wrong += int(np.sum(row >= thr)) - (1 if row[bi] >= thr else 0)
        s1_miss_all = int(np.sum(s1_miss_mask))
        s1_miss_hit_all = int(np.sum(hits & s1_miss_mask))
        s1_miss_real = int(np.sum(s1_miss_mask & real_mask))
        s1_miss_hit_real = int(np.sum(hits & s1_miss_mask & real_mask))
        cascade_all = int(np.sum((~s1_miss_mask) | hits))
        cascade_real = int(np.sum(((~s1_miss_mask) | hits) & real_mask))
        by_tf = {}
        for sp in specs:
            tn = sp["name"]
            m_all = [qi for qi, q in enumerate(queries) if q["transform"] == tn and s1_miss_mask[qi]]
            m_real = [qi for qi, q in enumerate(queries) if q["transform"] == tn and s1_miss_mask[qi] and real_mask[qi]]
            by_tf[tn] = {
                "category": sp["category"],
                "description": sp["description"],
                "all_miss": len(m_all),
                "all_rescued": int(sum(1 for qi in m_all if hits[qi])),
                "real_miss": len(m_real),
                "real_rescued": int(sum(1 for qi in m_real if hits[qi])),
            }
        return {
            "threshold": thr,
            "all_s1_miss_hit": s1_miss_hit_all,
            "all_s1_miss_total": s1_miss_all,
            "all_s1_miss_rate": round(s1_miss_hit_all / s1_miss_all, 4),
            "all_cascade_hit": cascade_all,
            "all_cascade_total": len(queries),
            "all_cascade_rate": round(cascade_all / len(queries), 4),
            "real_s1_miss_hit": s1_miss_hit_real,
            "real_s1_miss_total": s1_miss_real,
            "real_s1_miss_rate": round(s1_miss_hit_real / s1_miss_real, 4),
            "real_cascade_hit": cascade_real,
            "real_cascade_total": int(np.sum(real_mask)),
            "real_cascade_rate": round(cascade_real / int(np.sum(real_mask)), 4),
            "pos_cross_wrong_hits": wrong,
            "by_transform": by_tf,
        }

    fixed_res = _eval_thr(FIXED_THRESHOLD)
    sensitivity = {str(t): _eval_thr(t) for t in [22, 24, 26, 28, 30, 35, 40]}
    dt = time.perf_counter() - t0
    print(
        f"[對照] 完成（{dt:.1f}s）：門檻 {FIXED_THRESHOLD} -> 全集救回 {fixed_res['all_s1_miss_hit']}/{fixed_res['all_s1_miss_total']} "
        f"({100*fixed_res['all_s1_miss_rate']:.1f}%)，純實拍救回 {fixed_res['real_s1_miss_hit']}/{fixed_res['real_s1_miss_total']} "
        f"({100*fixed_res['real_s1_miss_rate']:.1f}%)，跨張誤配={fixed_res['pos_cross_wrong_hits']}"
    )
    return {
        "fixed_22": fixed_res,
        "threshold_sensitivity": {
            k: {kk: vv for kk, vv in v.items() if kk != "by_transform"} for k, v in sensitivity.items()
        },
        "elapsed_sec": round(dt, 2),
    }


# --------------------------- 主流程 ---------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fairface-neg-count", type=int, default=25000, help="FairFace 全新負樣本張數")
    parser.add_argument("--synth-neg-count", type=int, default=3000, help="合成無關負樣本張數")
    parser.add_argument("--workers", type=int, default=max(1, min(7, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args()

    t_start = time.perf_counter()
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("階段一：強化版 ORB 第二關（ORB-Full）大規模零誤判複驗")
    print(f"固定門檻：>= {FIXED_THRESHOLD}（1000 點、256-bit、RANSAC Homography、Lowe 0.75）")
    print(f"平行工作數：{args.workers}")
    print("=================================================================")

    # 1. 排除上一輪所有用過的樣本
    used_ff, used_dfdc = load_prior_exclusions()
    print(f"\n[1/5] 排除上一輪樣本：FairFace={len(used_ff)} 張、DFDC REAL={len(used_dfdc)} 支（及其所有 FAKE 衍生片）")

    # 2. 掃描 FairFace ZIP 並排除 CRC+size 重複檔
    print("[2/5] 建立固定已知清單（60 張，與所有負樣本完全無重疊）與負樣本清單...")
    with zipfile.ZipFile(FAIRFACE_ZIP, "r") as zf:
        ff_info_by_name = {i.filename: i for i in zf.infolist() if i.filename.lower().endswith(".jpg")}
        excluded_ff_crcs: set[tuple[int, int]] = set()
        for name in used_ff:
            if name in ff_info_by_name:
                inf = ff_info_by_name[name]
                excluded_ff_crcs.add((inf.CRC, inf.file_size))

        # 讀取 CSV 以便從不同族群／性別／年齡均勻抽取 30 張 FairFace 已知圖
        with FAIRFACE_VAL_CSV.open("r", encoding="utf-8") as f:
            val_rows = list(csv.DictReader(f))
        with FAIRFACE_TRAIN_CSV.open("r", encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f))

        by_bucket_val: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        for r in val_rows:
            fn = r["file"]
            if fn in used_ff or fn not in ff_info_by_name:
                continue
            inf = ff_info_by_name[fn]
            if (inf.CRC, inf.file_size) in excluded_ff_crcs:
                continue
            by_bucket_val[(r["gender"], r["age"], r["race"])].append(fn)

        buckets = sorted(b for b, lst in by_bucket_val.items() if len(lst) >= 3)
        rng.shuffle(buckets)
        chosen_buckets = buckets[:30]

        known_meta: list[dict[str, Any]] = []
        known_feats: list[tuple[np.ndarray, np.ndarray, tuple[int, int]] | None] = []
        known_ff_names: set[str] = set()

        for idx, b in enumerate(chosen_buckets):
            cands = list(by_bucket_val[b])
            rng.shuffle(cands)
            picked = None
            for fn in cands:
                inf = ff_info_by_name[fn]
                if (inf.CRC, inf.file_size) in excluded_ff_crcs:
                    continue
                crop_34 = (idx % 2 == 1)
                feat = extract_orb_from_jpeg_bytes(zf.read(fn), crop_34=crop_34)
                if feat is not None:
                    picked = (fn, crop_34, feat, (inf.CRC, inf.file_size))
                    break
            assert picked is not None, f"Failed to pick known FairFace for bucket {b}"
            fn, crop_34, feat, sig = picked
            known_ff_names.add(fn)
            excluded_ff_crcs.add(sig)
            known_meta.append({
                "id": f"known_ff_{idx:02d}",
                "source": "fairface",
                "ref": f"fairface:{fn}",
                "crop_34": crop_34,
                "bucket": "|".join(b),
            })
            known_feats.append(feat)

        # 建立全新 FairFace 負樣本清單（排除上一輪、已知清單與 CRC 重複檔）
        ff_neg_pool: list[str] = []
        seen_neg_crcs: set[tuple[int, int]] = set(excluded_ff_crcs)
        all_ff_rows = [r["file"] for r in val_rows] + [r["file"] for r in train_rows]
        rng.shuffle(all_ff_rows)
        for fn in all_ff_rows:
            if fn in used_ff or fn in known_ff_names or fn not in ff_info_by_name:
                continue
            inf = ff_info_by_name[fn]
            sig = (inf.CRC, inf.file_size)
            if sig in seen_neg_crcs:
                continue
            seen_neg_crcs.add(sig)
            ff_neg_pool.append(fn)
            if len(ff_neg_pool) >= args.fairface_neg_count:
                break

        ff_neg_items = [
            {
                "id": f"neg_ff_{i:05d}",
                "ref": f"fairface:{fn}",
                "source": "fairface",
                "zip_member": fn,
                "crop_34": (i % 4 == 1),  # 25% 直式裁切，貼近手機直式照片比例
            }
            for i, fn in enumerate(ff_neg_pool)
        ]

    # 3. LFW：15 位已知名人（8 位多照片 + 7 位單照片），其餘全部納入可疑負樣本（排除 MD5 重複檔）
    lfw_by_person: dict[str, list[Path]] = {}
    for pdir in sorted(LFW_DIR.iterdir()):
        if pdir.is_dir():
            imgs = sorted(pdir.glob("*.jpg"))
            if imgs:
                lfw_by_person[pdir.name] = imgs

    multi_people = [p for p, imgs in lfw_by_person.items() if 10 <= len(imgs) <= 60]
    single_people = [p for p, imgs in lfw_by_person.items() if len(imgs) == 1]
    rng.shuffle(multi_people)
    rng.shuffle(single_people)
    chosen_lfw_people = multi_people[:8] + single_people[:7]

    known_lfw_paths: set[Path] = set()
    known_lfw_md5s: set[str] = set()
    for idx, person in enumerate(chosen_lfw_people):
        imgs = list(lfw_by_person[person])
        rng.shuffle(imgs)
        picked_path = None
        for p in imgs:
            feat = extract_orb_from_path(p)
            if feat is not None:
                picked_path = (p, feat)
                break
        assert picked_path is not None
        p, feat = picked_path
        known_lfw_paths.add(p)
        known_lfw_md5s.add(hashlib.md5(p.read_bytes()).hexdigest())
        known_meta.append({
            "id": f"known_lfw_{idx:02d}",
            "source": "lfw",
            "person": person,
            "ref": f"lfw:{person}/{p.name}",
            "person_photo_count": len(imgs),
        })
        known_feats.append(feat)

    lfw_neg_items: list[dict[str, Any]] = []
    lfw_dup_excluded = 0
    for person, imgs in sorted(lfw_by_person.items()):
        for p in imgs:
            if p in known_lfw_paths:
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if md5 in known_lfw_md5s:
                lfw_dup_excluded += 1
                continue
            lfw_neg_items.append({
                "id": f"neg_lfw_{len(lfw_neg_items):05d}",
                "ref": f"lfw:{person}/{p.name}",
                "source": "lfw",
                "person": person,
                "path": str(p),
            })

    # 4. DFDC：僅用未在上一輪出現過的 24 支 REAL 影片與其 399 支 FAKE 衍生片
    # 事前依 32x32 RGB L1 距離 (< 0.10) 將 24 支 REAL 聚類為獨立拍攝場次／固定腳架群組
    with zipfile.ZipFile(DFDC_ZIP, "r") as zf:
        dfdc_meta = json.loads(zf.read("dfdc_train_part_0/metadata.json"))
        unused_reals = sorted(k for k, v in dfdc_meta.items() if v.get("label") == "REAL" and k not in used_dfdc)
        real_vecs: list[tuple[str, np.ndarray, np.ndarray]] = []
        with tempfile.TemporaryDirectory() as td:
            tmp_mp4 = Path(td) / "clip.mp4"
            for cname in unused_reals:
                try:
                    tmp_mp4.write_bytes(zf.read(f"dfdc_train_part_0/{cname}"))
                    cap = cv2.VideoCapture(str(tmp_mp4))
                    n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    t_idx = min(max(15, n_f // 3), max(0, n_f - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, t_idx)
                    ok, bgr = cap.read()
                    cap.release()
                    if not ok or bgr is None:
                        continue
                    h, w = bgr.shape[:2]
                    if max(h, w) > 720:
                        sc = 720 / max(h, w)
                        bgr = cv2.resize(
                            bgr,
                            (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    small = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    real_vecs.append((cname, small.ravel(), bgr))
                finally:
                    tmp_mp4.unlink(missing_ok=True)

        # 聚類（L1 < 0.10）
        n_r = len(real_vecs)
        seen_r: set[int] = set()
        cluster_of_real: dict[str, int] = {}
        clusters_list: list[list[int]] = []
        for i in range(n_r):
            if i in seen_r:
                continue
            comp: list[int] = []
            q = [i]
            seen_r.add(i)
            while q:
                u = q.pop()
                comp.append(u)
                for v in range(n_r):
                    if v not in seen_r and float(np.mean(np.abs(real_vecs[u][1] - real_vecs[v][1]))) < 0.10:
                        seen_r.add(v)
                        q.append(v)
            cid = len(clusters_list)
            clusters_list.append(comp)
            for u in comp:
                cluster_of_real[real_vecs[u][0]] = cid

        # 每個獨立場景群組取 1 支 REAL 影片作為已知圖（4 個場景 -> 4 張 DFDC 已知圖）
        known_dfdc_clips: set[str] = set()
        for cid, comp in enumerate(clusters_list):
            u = comp[0]
            cname, _, bgr = real_vecs[u]
            feat = extract_orb_from_bgr(bgr)
            assert feat is not None
            known_dfdc_clips.add(cname)
            known_meta.append({
                "id": f"known_dfdc_{cid:02d}",
                "source": "dfdc",
                "clip_name": cname,
                "scene_cluster": cid,
                "ref": f"dfdc:{cname}@1/3(cl={cid})",
            })
            known_feats.append(feat)

        # DFDC 可疑影片抽幀清單：
        # - 其餘 20 支未使用 REAL 影片各抽 2 幀（20%、75%）
        # - 4 支已知 REAL 影片各抽不同時間點 2 幀（10%、85%，避開已知的 33%，歸入同場景／同影片組）
        # - 399 支原始影片在未使用 24 支 REAL 內的 FAKE 影片各抽 2 幀（25%、75%）
        dfdc_clip_specs: list[dict[str, Any]] = []
        for cname in unused_reals:
            if cname not in cluster_of_real:
                continue
            fracs = [0.10, 0.85] if cname in known_dfdc_clips else [0.20, 0.75]
            dfdc_clip_specs.append({
                "clip_name": cname,
                "label": "REAL",
                "original_clip": cname,
                "scene_cluster": cluster_of_real[cname],
                "frame_fracs": fracs,
            })
        unused_real_set = set(cluster_of_real.keys())
        for cname, info in sorted(dfdc_meta.items()):
            if info.get("label") == "FAKE" and info.get("original") in unused_real_set:
                orig = info["original"]
                dfdc_clip_specs.append({
                    "clip_name": cname,
                    "label": "FAKE",
                    "original_clip": orig,
                    "scene_cluster": cluster_of_real[orig],
                    "frame_fracs": [0.25, 0.75],
                })

    # 5. 合成圖：11 張已知圖（湊足 60 張已知清單）+ 3,000 張完全無關合成圖 + 220 張同背景換前景合成圖
    known_synth_bg_seeds: list[tuple[str, int, int]] = []  # (known_id, tpl_idx, bg_seed)
    n_known_synth = 60 - len(known_meta)
    assert n_known_synth >= 10
    for idx in range(n_known_synth):
        tpl_idx = idx % len(SYNTH_TEMPLATES)
        fg_seed = 200000 + idx
        bg_seed = fg_seed * 17 + tpl_idx * 131
        bgr = make_synthetic_bgr(tpl_idx, fg_seed, shared_bg_seed=bg_seed)
        feat = extract_orb_from_bgr(bgr)
        assert feat is not None
        kid = f"known_syn_{idx:02d}"
        known_synth_bg_seeds.append((kid, tpl_idx, bg_seed))
        known_meta.append({
            "id": kid,
            "source": "synthetic",
            "ref": f"synthetic:tpl{tpl_idx}_seed{fg_seed}",
        })
        known_feats.append(feat)

    synth_neg_items: list[dict[str, Any]] = []
    for idx in range(args.synth_neg_count):
        tpl_idx = idx % len(SYNTH_TEMPLATES)
        fg_seed = 300000 + idx
        synth_neg_items.append({
            "id": f"neg_syn_{idx:05d}",
            "ref": f"synthetic:unrelated_tpl{tpl_idx}_seed{fg_seed}",
            "source": "synthetic_unrelated",
            "tpl_idx": tpl_idx,
            "fg_seed": fg_seed,
        })
    for idx in range(220):
        kid, tpl_idx, bg_seed = known_synth_bg_seeds[idx % len(known_synth_bg_seeds)]
        fg_seed = 400000 + idx
        synth_neg_items.append({
            "id": f"neg_syn_bg_{idx:04d}",
            "ref": f"synthetic:shared_bg({kid})_seed{fg_seed}",
            "source": "synthetic_shared_bg",
            "shared_known_id": kid,
            "tpl_idx": tpl_idx,
            "fg_seed": fg_seed,
            "shared_bg_seed": bg_seed,
        })

    print(
        f"已知清單共 {len(known_meta)} 張："
        f"FairFace 30 + LFW 15（8 位多照片＋7 位單照片）+ DFDC {len(known_dfdc_clips)}（{len(clusters_list)} 個獨立場景）+ 合成圖 {n_known_synth}"
    )
    print(
        f"可疑照片規模：FairFace {len(ff_neg_items)} + LFW {len(lfw_neg_items)}（排除 MD5 重複 {lfw_dup_excluded}）"
        f"+ DFDC {len(dfdc_clip_specs)} 支影片抽幀（約 {len(dfdc_clip_specs)*2} 張）"
        f"+ 合成圖 {len(synth_neg_items)}（無關 {args.synth_neg_count} ＋同背景換前景 220）"
    )

    # 總匯容器
    total_hist: dict[str, Counter[int]] = defaultdict(Counter)
    total_hits: list[dict[str, Any]] = []
    total_near: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    total_hit_imgs_by_group: dict[str, int] = defaultdict(int)
    source_summary: dict[str, dict[str, Any]] = {}

    def _merge_batch_results(label: str, results_list: list[dict[str, Any]], dt: float) -> None:
        cnt = sum(r["count"] for r in results_list)
        val = sum(r["valid"] for r in results_list)
        src_hits = 0
        for r in results_list:
            for g, c in r["hist"].items():
                total_hist[g].update({int(k): v for k, v in c.items()})
            total_hits.extend(r["hits"])
            src_hits += len(r["hits"])
            for g, hi in r["hit_images_by_group"].items():
                total_hit_imgs_by_group[g] += hi
            for g, nl in r["near"].items():
                total_near[g].extend(nl)
        source_summary[label] = {"images": cnt, "valid_orb": val, "elapsed_sec": round(dt, 2), "hit_pairs": src_hits}
        print(f"  -> [{label}] 完成：{cnt:,} 張（有效特徵 {val:,}），耗時 {dt:.1f}s，門檻命中配對數={src_hits}")

    # 執行四大資料源評測
    print("\n[3/5] 開始平行跑 ORB-Full 大規模負樣本比對（門檻固定 >= 22）...")

    def _run_pool(label: str, fn, batches: list[Any], *, open_ff_zip: bool = False) -> None:
        t0 = time.perf_counter()
        results_list: list[dict[str, Any]] = []
        done_imgs = 0
        total_b = len(batches)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(known_feats, known_meta, open_ff_zip),
        ) as ex:
            futs = [ex.submit(fn, b) for b in batches]
            for bi, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                results_list.append(r)
                done_imgs += r["count"]
                if bi == 1 or bi % max(1, total_b // 5) == 0 or bi == total_b:
                    dt = time.perf_counter() - t0
                    rate = done_imgs / max(dt, 1e-6)
                    print(f"    [{label}] 進度 {bi}/{total_b} 批（{done_imgs:,} 張，{dt:.1f}s，{rate:.1f} 張/秒）", flush=True)
        _merge_batch_results(label, results_list, time.perf_counter() - t0)

    # A. FairFace
    ff_batches = [ff_neg_items[i : i + 250] for i in range(0, len(ff_neg_items), 250)]
    _run_pool("fairface", _eval_fairface_batch, ff_batches, open_ff_zip=True)

    # B. LFW
    lfw_batches = [lfw_neg_items[i : i + 200] for i in range(0, len(lfw_neg_items), 200)]
    _run_pool("lfw", _eval_lfw_batch, lfw_batches, open_ff_zip=False)

    # C. DFDC
    dfdc_batches = [dfdc_clip_specs[i : i + 12] for i in range(0, len(dfdc_clip_specs), 12)]
    _run_pool("dfdc", _eval_dfdc_clip_batch, dfdc_batches, open_ff_zip=False)

    # D. Synthetic
    syn_batches = [synth_neg_items[i : i + 100] for i in range(0, len(synth_neg_items), 100)]
    _run_pool("synthetic", _eval_synth_batch, syn_batches, open_ff_zip=False)

    # 彙整分組結果
    print("\n[4/5] 彙整無關組與同場景組統計...")
    group_stats: dict[str, Any] = {}
    unrelated_hist: Counter[int] = Counter()
    same_scene_hist: Counter[int] = Counter()
    unrelated_hits: list[dict[str, Any]] = []
    same_scene_hits: list[dict[str, Any]] = []

    for g in sorted(total_hist.keys()):
        st = stats_from_hist(total_hist[g])
        st["hit_images"] = total_hit_imgs_by_group.get(g, 0)
        st["top_near_pairs"] = [
            {"score": sc, "suspicious_ref": sr, "known_ref": kr}
            for sc, sr, kr in sorted(total_near.get(g, []), key=lambda x: -x[0])[:10]
        ]
        group_stats[g] = st
        if g.startswith("unrelated:"):
            unrelated_hist.update(total_hist[g])
        else:
            same_scene_hist.update(total_hist[g])

    for h in total_hits:
        if h["group"].startswith("unrelated:"):
            unrelated_hits.append(h)
        else:
            same_scene_hits.append(h)

    unrelated_hits.sort(key=lambda x: -x["score"])
    same_scene_hits.sort(key=lambda x: -x["score"])
    unrelated_unique_fp_imgs = len({h["suspicious_id"] for h in unrelated_hits})
    same_scene_unique_fp_imgs = len({h["suspicious_id"] for h in same_scene_hits})

    unrelated_overall = stats_from_hist(unrelated_hist)
    unrelated_overall["hit_images"] = unrelated_unique_fp_imgs
    same_scene_overall = stats_from_hist(same_scene_hist)
    same_scene_overall["hit_images"] = same_scene_unique_fp_imgs

    # 檢查 LFW 同人張數與 DFDC 同場景張數，方便報告給出精確比例
    known_lfw_multi_people = {k["person"] for k in known_meta if k["source"] == "lfw" and k["person_photo_count"] > 1}
    lfw_same_person_img_cnt = sum(1 for it in lfw_neg_items if it["person"] in known_lfw_multi_people)
    dfdc_total_frames = source_summary["dfdc"]["images"]

    # 重算上一輪困難案例救回率
    prior_recheck = recompute_prior_hard_cases(args.workers)

    passed = (unrelated_overall["fp_pairs"] == 0 and unrelated_unique_fp_imgs == 0)
    total_images = sum(v["images"] for v in source_summary.values())
    total_pairs = unrelated_overall["pairs"] + same_scene_overall["pairs"]
    elapsed_total = round(time.perf_counter() - t_start, 2)

    print("\n================ 階段一複驗結果摘要 ================")
    print(f"總可疑照片數：{total_images:,} 張 × 固定已知清單 {len(known_meta)} 張 = {total_pairs:,} 組配對（總耗時 {elapsed_total:.1f}s）")
    print(
        f"【無關組總計】配對={unrelated_overall['pairs']:,} | 誤認張數={unrelated_unique_fp_imgs} | 誤認配對={unrelated_overall['fp_pairs']} "
        f"| p99.99={unrelated_overall['p9999']} | 最大值={unrelated_overall['max']}"
    )
    for g, st in group_stats.items():
        if g.startswith("unrelated:"):
            print(
                f"  - {g:32s}: 配對={st['pairs']:10,d} | 誤認張數={st['hit_images']:4d} | 誤認配對={st['fp_pairs']:4d} "
                f"| p99.99={st['p9999']:2d} | max={st['max']:2d}"
            )
    print(
        f"【同場景／同人組總計】配對={same_scene_overall['pairs']:,} | 命中張數={same_scene_unique_fp_imgs} | 命中配對={same_scene_overall['fp_pairs']} "
        f"| p99.99={same_scene_overall['p9999']} | 最大值={same_scene_overall['max']}"
    )
    for g, st in group_stats.items():
        if g.startswith("same_scene:"):
            print(
                f"  - {g:32s}: 配對={st['pairs']:10,d} | 命中張數={st['hit_images']:4d} | 命中配對={st['fp_pairs']:4d} "
                f"| p99.99={st['p9999']:2d} | max={st['max']:2d}"
            )
    print(f"階段一判定：{'✅ 通過（無關組 0 張誤認）' if passed else '❌ 未通過（無關組出現誤認，停止整合）'}")

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "passed": passed,
        "fixed_threshold": FIXED_THRESHOLD,
        "orb_params": {
            "nfeatures": ORB_NFEATURES,
            "max_side": ORB_MAX_SIDE,
            "desc_bytes": ORB_DESC_BYTES,
            "desc_bits": ORB_DESC_BYTES * 8,
            "fast_threshold": ORB_FAST_THRESHOLD,
            "scale_factor": ORB_SCALE_FACTOR,
            "ratio_thresh": ORB_RATIO_THRESH,
            "max_desc_dist": ORB_MAX_DESC_DIST,
            "reproj_thresh": ORB_REPROJ_THRESH,
            "min_cov": ORB_MIN_COV,
        },
        "exclusions": {
            "prior_fairface_refs_excluded": len(used_ff),
            "prior_dfdc_real_clips_excluded": len(used_dfdc),
            "lfw_md5_dups_excluded": lfw_dup_excluded,
            "dfdc_unused_real_clusters": {
                "num_clusters": len(clusters_list),
                "cluster_sizes": [len(c) for c in clusters_list],
                "l1_threshold": 0.10,
            },
        },
        "known_list_count": len(known_meta),
        "known_list": known_meta,
        "total_suspicious_images": total_images,
        "total_pairs": total_pairs,
        "source_summary": source_summary,
        "lfw_same_person_images": lfw_same_person_img_cnt,
        "dfdc_total_frames": dfdc_total_frames,
        "unrelated_overall": unrelated_overall,
        "same_scene_overall": same_scene_overall,
        "group_stats": group_stats,
        "unrelated_hits": unrelated_hits,
        "same_scene_hits_count": len(same_scene_hits),
        "same_scene_hits_top50": same_scene_hits[:50],
        "same_scene_hits_all": same_scene_hits,
        "prior_hard_cases_recheck": prior_recheck,
        "elapsed_total_sec": elapsed_total,
    }
    out_json = OUT_DIR / "phase1_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[5/5] 完整結果已寫入：{out_json}")


if __name__ == "__main__":
    main()
