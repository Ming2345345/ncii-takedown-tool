"""第二關候選方法（ORB-App、ORB-Full、SSCD-ResNet50、SSCD-ResNeXt101、DINOv2 ViT-S/14）公平評測。

特點：
- 全部模型皆以原始 float32 推論（不量化）。
- 所有方法都在完全相同的「長得很像但無關」負樣本配對清單上，各自校準至嚴格「零誤判（0 FP）」門檻。
- 讀取第一關結果（stage1_results.json），分別統計：
  1) 第一關漏接的困難案例命中率（核心評估目標）
  2) 全部 850 張困難變形與「第一關＋第二關」總命中率
  3) 正樣本比對 50 張已知庫時的跨張誤配數（41,650 組異圖配對）

執行方式（需先跑 build_dataset.py 與 run_stage1.py）：
    scripts/sscd_eval/.venv/bin/python scripts/sscd_eval/run_stage2_eval.py \
        --run-dir results/sscd_eval/samples/<run_id>
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
MODELS_DIR = SCRIPT_DIR / "models"
sys.path.insert(0, str(SCRIPT_DIR))

from dinov2_standalone import load_dinov2_vits14  # noqa: E402

SEED = 20261203

# --------------------------- ORB 特徵與幾何驗證 ---------------------------

def extract_orb_features(
    path: Path,
    *,
    nfeatures: int,
    max_side: int,
    desc_bytes: int,
    fast_threshold: int,
    scale_factor: float,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
    """回傳 (coords_float32_Nx2, descriptors_uint8_NxD, (w, h))。"""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if max(h, w) > max_side:
        sc = max_side / max(h, w)
        gray = cv2.resize(
            gray,
            (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = gray.shape
    if min(h, w) < 32:
        return None
    det = cv2.ORB_create(
        nfeatures=nfeatures,
        scaleFactor=scale_factor,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31,
        fastThreshold=fast_threshold,
    )
    kps, des = det.detectAndCompute(gray, None)
    if des is None or len(kps) < 8:
        return None
    pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
    # 去除幾乎重合的重複點（保留先出現的高響應點）
    q_pts = np.rint(pts / 2.0).astype(np.int32)
    _, uniq_idx = np.unique(q_pts, axis=0, return_index=True)
    uniq_idx = np.sort(uniq_idx)[:nfeatures]
    if len(uniq_idx) < 8:
        return None
    des_out = np.ascontiguousarray(des[uniq_idx, :desc_bytes])
    return pts[uniq_idx], des_out, (w, h)


def orb_pair_inliers(
    feat_a: tuple[np.ndarray, np.ndarray, tuple[int, int]] | None,
    feat_b: tuple[np.ndarray, np.ndarray, tuple[int, int]] | None,
    *,
    ratio_thresh: float,
    max_desc_dist: int,
    reproj_thresh: float = 5.0,
    min_cov: float = 0.015,
) -> int:
    """以 Lowe ratio test ＋ 一對一過濾 ＋ RANSAC Homography 回傳幾何一致內點數。"""
    if feat_a is None or feat_b is None:
        return 0
    pts_a, des_a, (wa, ha) = feat_a
    pts_b, des_b, (wb, hb) = feat_b
    if len(des_a) < 8 or len(des_b) < 8:
        return 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw = matcher.knnMatch(des_a, des_b, k=2)
    best_by_b: dict[int, tuple[int, float]] = {}
    for pair in raw:
        if len(pair) < 2:
            continue
        m1, m2 = pair
        if m1.distance > max_desc_dist or m1.distance >= ratio_thresh * m2.distance:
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

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, reproj_thresh, maxIters=1000, confidence=0.995)
    if H is None or mask is None:
        return 0
    inlier_mask = mask.ravel().astype(bool)
    n_inliers = int(inlier_mask.sum())
    if n_inliers < 8:
        return 0

    # 排除退化單應性與共線點（檢查幾何覆蓋面積與矩陣行列式）
    if abs(float(np.linalg.det(H[:2, :2]))) < 1e-4:
        return 0
    in_a = pts_a[idx_a][inlier_mask]
    in_b = pts_b[idx_b][inlier_mask]
    cov_a = cv2.contourArea(cv2.convexHull(in_a)) / float(wa * ha)
    cov_b = cv2.contourArea(cv2.convexHull(in_b)) / float(wb * hb)
    if cov_a < min_cov or cov_b < min_cov:
        return 0
    return n_inliers


_ORB_FEATS_SHARED: dict[str, Any] = {}
_ORB_CFG_SHARED: dict[str, Any] = {}


def _init_orb_worker(feats: dict[str, Any], cfg: dict[str, Any]) -> None:
    global _ORB_FEATS_SHARED, _ORB_CFG_SHARED
    _ORB_FEATS_SHARED = feats
    _ORB_CFG_SHARED = cfg


def _eval_orb_pair_chunk(pairs: list[tuple[str, str]]) -> list[int]:
    out = []
    feats = _ORB_FEATS_SHARED
    ratio = _ORB_CFG_SHARED["ratio_thresh"]
    max_d = _ORB_CFG_SHARED["max_desc_dist"]
    for ka, kb in pairs:
        out.append(orb_pair_inliers(feats[ka], feats[kb], ratio_thresh=ratio, max_desc_dist=max_d))
    return out


def run_orb_scoring(
    name: str,
    run_dir: Path,
    bases: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
    neg_pairs: list[tuple[str, str, str]],
    *,
    target_nfeatures: int,
    query_nfeatures: int,
    max_side: int,
    desc_bytes: int,
    ratio_thresh: float,
    max_desc_dist: int,
    fast_threshold: int,
    scale_factor: float,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (neg_scores [len(neg_pairs)], pos_matrix [len(queries), len(bases)])。"""
    print(f"\n[{name}] 抽取 ORB 特徵（target={target_nfeatures}點, query={query_nfeatures}點, {desc_bytes*8}-bit）...")
    t0 = time.perf_counter()
    feats: dict[str, Any] = {}
    for b in bases:
        feats[b["id"]] = extract_orb_features(
            run_dir / b["path"],
            nfeatures=target_nfeatures,
            max_side=max_side,
            desc_bytes=desc_bytes,
            fast_threshold=fast_threshold,
            scale_factor=scale_factor,
        )
    for item in queries + negatives:
        feats[item["id"]] = extract_orb_features(
            run_dir / item["path"],
            nfeatures=query_nfeatures,
            max_side=max_side,
            desc_bytes=desc_bytes,
            fast_threshold=fast_threshold,
            scale_factor=scale_factor,
        )
    t_feat = time.perf_counter() - t0
    print(f"[{name}] 特徵抽取完成：{len(feats)} 張共 {t_feat:.2f}s")

    cfg = {"ratio_thresh": ratio_thresh, "max_desc_dist": max_desc_dist}

    # 負樣本配對
    neg_key_pairs = [(a, b) for a, b, _ in neg_pairs]
    chunk_sz = max(64, len(neg_key_pairs) // (workers * 8))
    neg_chunks = [neg_key_pairs[i : i + chunk_sz] for i in range(0, len(neg_key_pairs), chunk_sz)]

    # 正樣本查詢 × 50 張已知庫
    pos_key_pairs = [(q["id"], b["id"]) for q in queries for b in bases]
    p_chunk_sz = max(64, len(pos_key_pairs) // (workers * 8))
    pos_chunks = [pos_key_pairs[i : i + p_chunk_sz] for i in range(0, len(pos_key_pairs), p_chunk_sz)]

    t1 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_orb_worker,
        initargs=(feats, cfg),
    ) as ex:
        neg_scores_nested = list(ex.map(_eval_orb_pair_chunk, neg_chunks))
        pos_scores_nested = list(ex.map(_eval_orb_pair_chunk, pos_chunks))
    t_match = time.perf_counter() - t1

    neg_scores = np.array([v for ch in neg_scores_nested for v in ch], dtype=np.int32)
    pos_flat = np.array([v for ch in pos_scores_nested for v in ch], dtype=np.int32)
    pos_mat = pos_flat.reshape(len(queries), len(bases))
    print(f"[{name}] 比對完成：{len(neg_key_pairs) + len(pos_key_pairs)} 組配對共 {t_match:.2f}s")
    return neg_scores, pos_mat


# --------------------------- 神經網路嵌入抽取（原始 float32） ---------------------------

def extract_embeddings(
    model_name: str,
    model: torch.nn.Module,
    img_size: int,
    run_dir: Path,
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    tfm = transforms.Compose([
        transforms.Resize([img_size, img_size], interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    t0 = time.perf_counter()
    embs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            tensors = []
            for it in batch_items:
                with Image.open(run_dir / it["path"]) as im:
                    tensors.append(tfm(im.convert("RGB")))
            x = torch.stack(tensors, dim=0).to(device=device, dtype=torch.float32)
            out = model(x)
            out = torch.nn.functional.normalize(out.float(), p=2, dim=-1).cpu().numpy()
            for it, vec in zip(batch_items, out):
                embs[it["id"]] = vec
    dt = time.perf_counter() - t0
    print(f"[{model_name}] 嵌入抽取完成：{len(items)} 張共 {dt:.2f}s（device={device}, float32, input={img_size}x{img_size}）")
    return embs


def score_embeddings(
    embs: dict[str, np.ndarray],
    bases: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    neg_pairs: list[tuple[str, str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    # 負樣本配對分數
    a_mat = np.stack([embs[a] for a, _, _ in neg_pairs], axis=0)
    b_mat = np.stack([embs[b] for _, b, _ in neg_pairs], axis=0)
    neg_scores = np.sum(a_mat * b_mat, axis=1, dtype=np.float32)

    # 正樣本查詢 × 50 張已知庫矩陣
    q_mat = np.stack([embs[q["id"]] for q in queries], axis=0)
    base_mat = np.stack([embs[b["id"]] for b in bases], axis=0)
    pos_mat = (q_mat @ base_mat.T).astype(np.float32)
    return neg_scores, pos_mat


# --------------------------- 負樣本配對清單與統計 ---------------------------

def build_negative_pairs(
    bases: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    rng = random.Random(SEED + 99)
    pairs: list[tuple[str, str, str]] = []
    counts: dict[str, int] = defaultdict(int)

    # 1. 跨庫配對：每張負樣本 vs 全部 50 張正樣本原圖
    for neg in negatives:
        ptype = f"cross_bank:{neg['group']}"
        for base in bases:
            pairs.append((neg["id"], base["id"], ptype))
            counts[ptype] += 1

    # 2. 負樣本組內高相似困難配對
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for neg in negatives:
        by_group[neg["group"]].append(neg)

    # FairFace 同性別／同年齡／同族群組內配對
    ff_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for neg in by_group["fairface_same_demo"]:
        ff_buckets[neg["subgroup"]].append(neg)
    for sub, items in sorted(ff_buckets.items()):
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pairs.append((items[i]["id"], items[j]["id"], "within:fairface_same_demo"))
                counts["within:fairface_same_demo"] += 1

    # DFDC 其他 REAL 影片組內配對
    dfdc_items = by_group["dfdc_other_real"]
    for i in range(len(dfdc_items)):
        for j in range(i + 1, len(dfdc_items)):
            pairs.append((dfdc_items[i]["id"], dfdc_items[j]["id"], "within:dfdc_other_real"))
            counts["within:dfdc_other_real"] += 1

    # MV 不同鏡頭組內配對
    mv_items = by_group["mv_diff_shot"]
    for i in range(len(mv_items)):
        for j in range(i + 1, len(mv_items)):
            pairs.append((mv_items[i]["id"], mv_items[j]["id"], "within:mv_diff_shot"))
            counts["within:mv_diff_shot"] += 1

    # 同背景連拍不同前景組內配對（相同模板）
    burst_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for neg in by_group["same_scene_burst"]:
        burst_sub[neg["subgroup"]].append(neg)
    for sub, items in sorted(burst_sub.items()):
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pairs.append((items[i]["id"], items[j]["id"], "within:same_scene_burst"))
                counts["within:same_scene_burst"] += 1

    # 合成同構圖同模板組內抽樣配對（每模板 200 組）
    syn_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for neg in by_group["synth_similar_comp"]:
        syn_sub[neg["subgroup"]].append(neg)
    for sub, items in sorted(syn_sub.items()):
        all_p = [(items[i]["id"], items[j]["id"]) for i in range(len(items)) for j in range(i + 1, len(items))]
        rng.shuffle(all_p)
        for a, b in all_p[:200]:
            pairs.append((a, b, "within:synth_similar_comp"))
            counts["within:synth_similar_comp"] += 1

    return pairs, dict(counts)


def summarize_method(
    name: str,
    is_integer_score: bool,
    neg_scores: np.ndarray,
    pos_mat: np.ndarray,
    neg_pairs: list[tuple[str, str, str]],
    bases: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    stage1_miss_mask: np.ndarray,
    transform_specs: list[dict[str, str]],
) -> dict[str, Any]:
    base_idx_map = {b["id"]: i for i, b in enumerate(bases)}

    max_neg = float(np.max(neg_scores))
    p999_neg = float(np.percentile(neg_scores, 99.9))
    p99_neg = float(np.percentile(neg_scores, 99.0))
    med_neg = float(np.median(neg_scores))

    if is_integer_score:
        # 嚴格 0 FP 門檻：高於負樣本最大值 + 1（最低不少於 8 組幾何內點）
        zero_fp_thr = float(max(8, int(max_neg) + 1))
        margin_thr = float(max(10, int(max_neg) + 3))
    else:
        # 嚴格 0 FP 門檻：高於負樣本最大餘弦相似度（無條件進位到小數第 4 位再加 0.0001）
        zero_fp_thr = math.ceil(max_neg * 10000.0) / 10000.0 + 0.0001
        margin_thr = round(zero_fp_thr + 0.02, 4)

    neg_fp_zero = int(np.sum(neg_scores >= zero_fp_thr))
    assert neg_fp_zero == 0, f"{name} zero_fp calibration failed: {neg_fp_zero}"

    # 找出最高分的前 8 組負樣本配對（供人工覆核資料潔淨度與誤判風險）
    top_neg_idx = np.argsort(-neg_scores)[:8]
    top_neg_pairs = [
        {
            "a": neg_pairs[int(i)][0],
            "b": neg_pairs[int(i)][1],
            "pair_type": neg_pairs[int(i)][2],
            "score": round(float(neg_scores[int(i)]), 4),
        }
        for i in top_neg_idx
    ]

    # 依負樣本群組列出各自最大值
    max_by_pair_type: dict[str, float] = {}
    type_buckets: dict[str, list[float]] = defaultdict(list)
    for sc, (_, _, pt) in zip(neg_scores, neg_pairs):
        type_buckets[pt].append(float(sc))
    for pt, vals in sorted(type_buckets.items()):
        max_by_pair_type[pt] = round(max(vals), 4)

    def _eval_at_threshold(thr: float) -> dict[str, Any]:
        true_scores = np.array([pos_mat[qi, base_idx_map[q["base_id"]]] for qi, q in enumerate(queries)], dtype=np.float32)
        hits = true_scores >= thr

        # 檢查跨正樣本庫內誤配（850 × 49 = 41,650 組異圖）
        wrong_hits_total = 0
        wrong_hit_queries = 0
        for qi, q in enumerate(queries):
            bi = base_idx_map[q["base_id"]]
            row = pos_mat[qi]
            w_cnt = int(np.sum(row >= thr)) - (1 if row[bi] >= thr else 0)
            if w_cnt > 0:
                wrong_hits_total += w_cnt
                wrong_hit_queries += 1

        by_transform: dict[str, Any] = {}
        by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"all_total": 0, "all_hit": 0, "miss_total": 0, "miss_hit": 0})
        for spec in transform_specs:
            tname = spec["name"]
            tcat = spec["category"]
            idxs = [qi for qi, q in enumerate(queries) if q["transform"] == tname]
            miss_idxs = [qi for qi in idxs if stage1_miss_mask[qi]]
            all_hit = int(sum(1 for qi in idxs if hits[qi]))
            miss_hit = int(sum(1 for qi in miss_idxs if hits[qi]))
            by_transform[tname] = {
                "category": tcat,
                "description": spec["description"],
                "all_total": len(idxs),
                "all_hit": all_hit,
                "all_rate": round(all_hit / len(idxs), 4) if idxs else 0.0,
                "s1_miss_total": len(miss_idxs),
                "s1_miss_hit": miss_hit,
                "s1_miss_rate": round(miss_hit / len(miss_idxs), 4) if miss_idxs else None,
                "median_pos_score": round(float(np.median(true_scores[idxs])), 4),
            }
            by_category[tcat]["all_total"] += len(idxs)
            by_category[tcat]["all_hit"] += all_hit
            by_category[tcat]["miss_total"] += len(miss_idxs)
            by_category[tcat]["miss_hit"] += miss_hit

        cat_summary = {}
        for cat, st in by_category.items():
            cat_summary[cat] = {
                "all_total": st["all_total"],
                "all_hit": st["all_hit"],
                "all_rate": round(st["all_hit"] / st["all_total"], 4) if st["all_total"] else 0.0,
                "s1_miss_total": st["miss_total"],
                "s1_miss_hit": st["miss_hit"],
                "s1_miss_rate": round(st["miss_hit"] / st["miss_total"], 4) if st["miss_total"] else None,
            }

        s1_miss_total = int(np.sum(stage1_miss_mask))
        s1_miss_hit = int(np.sum(hits & stage1_miss_mask))
        cascade_hit = int(np.sum((~stage1_miss_mask) | hits))

        return {
            "threshold": round(thr, 4),
            "neg_fp": int(np.sum(neg_scores >= thr)),
            "all_total": len(queries),
            "all_hit": int(np.sum(hits)),
            "all_rate": round(float(np.sum(hits)) / len(queries), 4),
            "s1_miss_total": s1_miss_total,
            "s1_miss_hit": s1_miss_hit,
            "s1_miss_rate": round(s1_miss_hit / s1_miss_total, 4) if s1_miss_total else 0.0,
            "cascade_s1_plus_s2_hit": cascade_hit,
            "cascade_s1_plus_s2_rate": round(cascade_hit / len(queries), 4),
            "pos_cross_wrong_hits": wrong_hits_total,
            "pos_cross_wrong_queries": wrong_hit_queries,
            "by_category": cat_summary,
            "by_transform": by_transform,
            "_hit_mask": hits,
        }

    eval_zero = _eval_at_threshold(zero_fp_thr)
    eval_margin = _eval_at_threshold(margin_thr)
    hit_mask = eval_zero.pop("_hit_mask")
    eval_margin.pop("_hit_mask")

    return {
        "name": name,
        "is_integer_score": is_integer_score,
        "neg_stats": {
            "count": int(len(neg_scores)),
            "median": round(med_neg, 4),
            "p99": round(p99_neg, 4),
            "p999": round(p999_neg, 4),
            "max": round(max_neg, 4),
            "max_by_pair_type": max_by_pair_type,
            "top_neg_pairs": top_neg_pairs,
        },
        "zero_fp_eval": eval_zero,
        "safety_margin_eval": eval_margin,
        "_hit_mask": hit_mask,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 1)))
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    stage1 = json.loads((run_dir / "stage1_results.json").read_text(encoding="utf-8"))

    bases = manifest["bases"]
    queries = manifest["queries"]
    negatives = manifest["negatives"]
    transform_specs = manifest["transform_specs"]

    s1_by_id = {r["id"]: r for r in stage1["positive_results"]}
    stage1_miss_mask = np.array([not s1_by_id[q["id"]]["hit_correct"] for q in queries], dtype=bool)
    print(f"載入資料集：{len(bases)} 張原圖、{len(queries)} 張變形查詢（第一關漏接 {int(stage1_miss_mask.sum())} 張）、{len(negatives)} 張負樣本")

    neg_pairs, neg_pair_counts = build_negative_pairs(bases, negatives)
    print(f"建立統一負樣本配對清單：共 {len(neg_pairs)} 組配對")
    for k, v in sorted(neg_pair_counts.items()):
        print(f"  {k:34s}: {v:6d}")

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"神經網路推論裝置：{device}（原始 float32）")

    results: dict[str, Any] = {}
    hit_masks: dict[str, np.ndarray] = {}

    # 1. ORB-App（現行產品參數風格 120/300 點 192-bit + Homography）
    orb_app_neg, orb_app_pos = run_orb_scoring(
        "ORB-App",
        run_dir,
        bases,
        queries,
        negatives,
        neg_pairs,
        target_nfeatures=120,
        query_nfeatures=300,
        max_side=512,
        desc_bytes=24,
        ratio_thresh=0.80,
        max_desc_dist=48,
        fast_threshold=12,
        scale_factor=1.15,
        workers=args.workers,
    )
    res_orb_app = summarize_method(
        "ORB-App", True, orb_app_neg, orb_app_pos, neg_pairs, bases, queries, stage1_miss_mask, transform_specs,
    )
    hit_masks["ORB-App"] = res_orb_app.pop("_hit_mask")
    results["ORB-App"] = res_orb_app

    # 2. ORB-Full（完整第二關規格：1000 點 256-bit + Lowe 0.75 + Homography）
    orb_full_neg, orb_full_pos = run_orb_scoring(
        "ORB-Full",
        run_dir,
        bases,
        queries,
        negatives,
        neg_pairs,
        target_nfeatures=1000,
        query_nfeatures=1000,
        max_side=640,
        desc_bytes=32,
        ratio_thresh=0.75,
        max_desc_dist=64,
        fast_threshold=10,
        scale_factor=1.2,
        workers=args.workers,
    )
    res_orb_full = summarize_method(
        "ORB-Full", True, orb_full_neg, orb_full_pos, neg_pairs, bases, queries, stage1_miss_mask, transform_specs,
    )
    hit_masks["ORB-Full"] = res_orb_full.pop("_hit_mask")
    results["ORB-Full"] = res_orb_full

    all_items = bases + queries + negatives

    # 3. SSCD-ResNet50 (sscd_disc_mixup, 512-dim, float32)
    print("\n[SSCD-ResNet50] 載入 sscd_disc_mixup.torchscript.pt（float32）...")
    m_sscd50 = torch.jit.load(str(MODELS_DIR / "sscd_disc_mixup.torchscript.pt"), map_location=device).eval()
    embs_50 = extract_embeddings("SSCD-ResNet50", m_sscd50, 320, run_dir, all_items, device)
    del m_sscd50
    if device.type == "mps":
        torch.mps.empty_cache()
    s50_neg, s50_pos = score_embeddings(embs_50, bases, queries, neg_pairs)
    res_s50 = summarize_method(
        "SSCD-ResNet50", False, s50_neg, s50_pos, neg_pairs, bases, queries, stage1_miss_mask, transform_specs,
    )
    hit_masks["SSCD-ResNet50"] = res_s50.pop("_hit_mask")
    results["SSCD-ResNet50"] = res_s50

    # 4. SSCD-ResNeXt101 (sscd_disc_large, 1024-dim, float32)
    print("\n[SSCD-ResNeXt101] 載入 sscd_disc_large.torchscript.pt（float32）...")
    m_sscd101 = torch.jit.load(str(MODELS_DIR / "sscd_disc_large.torchscript.pt"), map_location=device).eval()
    embs_101 = extract_embeddings("SSCD-ResNeXt101", m_sscd101, 320, run_dir, all_items, device)
    del m_sscd101
    if device.type == "mps":
        torch.mps.empty_cache()
    s101_neg, s101_pos = score_embeddings(embs_101, bases, queries, neg_pairs)
    res_s101 = summarize_method(
        "SSCD-ResNeXt101", False, s101_neg, s101_pos, neg_pairs, bases, queries, stage1_miss_mask, transform_specs,
    )
    hit_masks["SSCD-ResNeXt101"] = res_s101.pop("_hit_mask")
    results["SSCD-ResNeXt101"] = res_s101

    # 5. DINOv2 ViT-S/14 (Apache-2.0, 384-dim, float32)
    print("\n[DINOv2-ViT-S14] 載入 dinov2_vits14_pretrain.pth（float32）...")
    m_dino = load_dinov2_vits14(MODELS_DIR / "dinov2_vits14_pretrain.pth", device=device)
    embs_dino = extract_embeddings("DINOv2-ViT-S14", m_dino, 224, run_dir, all_items, device)
    del m_dino
    if device.type == "mps":
        torch.mps.empty_cache()
    dino_neg, dino_pos = score_embeddings(embs_dino, bases, queries, neg_pairs)
    res_dino = summarize_method(
        "DINOv2-ViT-S14", False, dino_neg, dino_pos, neg_pairs, bases, queries, stage1_miss_mask, transform_specs,
    )
    hit_masks["DINOv2-ViT-S14"] = res_dino.pop("_hit_mask")
    results["DINOv2-ViT-S14"] = res_dino

    # 6. 組合並用分析（各自在零誤判門檻下聯集，因此總負樣本誤判仍嚴格為 0）
    combos: dict[str, Any] = {}
    for cname, m1, m2 in [
        ("SSCD-ResNet50_OR_ORB-Full", "SSCD-ResNet50", "ORB-Full"),
        ("SSCD-ResNeXt101_OR_ORB-Full", "SSCD-ResNeXt101", "ORB-Full"),
        ("DINOv2-ViT-S14_OR_ORB-Full", "DINOv2-ViT-S14", "ORB-Full"),
    ]:
        u_mask = hit_masks[m1] | hit_masks[m2]
        s1_miss_total = int(np.sum(stage1_miss_mask))
        s1_miss_hit = int(np.sum(u_mask & stage1_miss_mask))
        only_m2_rescued = int(np.sum((~hit_masks[m1]) & hit_masks[m2] & stage1_miss_mask))
        only_m1_rescued = int(np.sum(hit_masks[m1] & (~hit_masks[m2]) & stage1_miss_mask))
        by_tf = {}
        for spec in transform_specs:
            tname = spec["name"]
            miss_idxs = [qi for qi, q in enumerate(queries) if q["transform"] == tname and stage1_miss_mask[qi]]
            by_tf[tname] = {
                "s1_miss_total": len(miss_idxs),
                "s1_miss_hit": int(sum(1 for qi in miss_idxs if u_mask[qi])),
                "s1_miss_rate": round(sum(1 for qi in miss_idxs if u_mask[qi]) / len(miss_idxs), 4) if miss_idxs else None,
            }
        combos[cname] = {
            "neg_fp": 0,
            "all_hit": int(np.sum(u_mask)),
            "all_rate": round(float(np.sum(u_mask)) / len(queries), 4),
            "s1_miss_total": s1_miss_total,
            "s1_miss_hit": s1_miss_hit,
            "s1_miss_rate": round(s1_miss_hit / s1_miss_total, 4),
            "cascade_s1_plus_s2_hit": int(np.sum((~stage1_miss_mask) | u_mask)),
            "cascade_s1_plus_s2_rate": round(float(np.sum((~stage1_miss_mask) | u_mask)) / len(queries), 4),
            "m2_unique_rescues_on_s1_miss": only_m2_rescued,
            "m1_unique_rescues_on_s1_miss": only_m1_rescued,
            "by_transform": by_tf,
        }

    # 列印核心總表
    print("\n================ 第二關零誤判門檻總結（第一關漏接的困難案例） ================")
    for mname, r in results.items():
        z = r["zero_fp_eval"]
        print(
            f"  {mname:16s} | 門檻={z['threshold']:<8} (neg_max={r['neg_stats']['max']:<8}) "
            f"| 漏接補救={z['s1_miss_hit']:3d}/{z['s1_miss_total']} ({100*z['s1_miss_rate']:5.1f}%) "
            f"| S1+S2總計={z['cascade_s1_plus_s2_hit']:3d}/{z['all_total']} ({100*z['cascade_s1_plus_s2_rate']:5.1f}%) "
            f"| 正樣本跨張誤配={z['pos_cross_wrong_hits']}"
        )
    print("--- 並用聯集（0 FP） ---")
    for cname, c in combos.items():
        print(
            f"  {cname:28s} | 漏接補救={c['s1_miss_hit']:3d}/{c['s1_miss_total']} ({100*c['s1_miss_rate']:5.1f}%) "
            f"| ORB獨補={c['m2_unique_rescues_on_s1_miss']:3d} | S1+S2總計={c['cascade_s1_plus_s2_hit']:3d}/{len(queries)} ({100*c['cascade_s1_plus_s2_rate']:5.1f}%)"
        )

    # 7. 分情境零誤判校準對照（說明不同負樣本型態對門檻與補救率的影響）
    def _eval_regime(label: str, allowed_pair_types: set[str], real_queries_only: bool = False) -> dict[str, Any]:
        neg_idx = [i for i, (_, _, pt) in enumerate(neg_pairs) if pt in allowed_pair_types]
        if real_queries_only:
            q_mask = np.array([q["base_source"] != "synthetic" for q in queries], dtype=bool)
        else:
            q_mask = np.ones(len(queries), dtype=bool)
        s1_miss_sub = stage1_miss_mask & q_mask
        sub_neg_pairs = [neg_pairs[i] for i in neg_idx]
        reg_methods: dict[str, Any] = {}
        reg_masks: dict[str, np.ndarray] = {}
        raw_store = {
            "ORB-App": (True, orb_app_neg, orb_app_pos),
            "ORB-Full": (True, orb_full_neg, orb_full_pos),
            "SSCD-ResNet50": (False, s50_neg, s50_pos),
            "SSCD-ResNeXt101": (False, s101_neg, s101_pos),
            "DINOv2-ViT-S14": (False, dino_neg, dino_pos),
        }
        base_idx_map = {b["id"]: i for i, b in enumerate(bases)}
        for mname, (is_int, n_sc, p_mat) in raw_store.items():
            sub_n = n_sc[neg_idx]
            max_n = float(np.max(sub_n))
            thr = float(max(8, int(max_n) + 1)) if is_int else (math.ceil(max_n * 10000.0) / 10000.0 + 0.0001)
            assert int(np.sum(sub_n >= thr)) == 0
            true_sc = np.array([p_mat[qi, base_idx_map[q["base_id"]]] for qi, q in enumerate(queries)], dtype=np.float32)
            hits = true_sc >= thr
            reg_masks[mname] = hits
            # 依變形細分
            by_tf = {}
            for spec in transform_specs:
                tname = spec["name"]
                m_idxs = [qi for qi, q in enumerate(queries) if q["transform"] == tname and s1_miss_sub[qi]]
                if not m_idxs:
                    continue
                h_cnt = int(sum(1 for qi in m_idxs if hits[qi]))
                by_tf[tname] = {
                    "category": spec["category"],
                    "s1_miss_total": len(m_idxs),
                    "s1_miss_hit": h_cnt,
                    "s1_miss_rate": round(h_cnt / len(m_idxs), 4),
                }
            # 計算跨正樣本庫誤配
            wrong_cnt = 0
            for qi, q in enumerate(queries):
                if not q_mask[qi]:
                    continue
                bi = base_idx_map[q["base_id"]]
                row = p_mat[qi]
                wrong_cnt += int(np.sum(row >= thr)) - (1 if row[bi] >= thr else 0)
            reg_methods[mname] = {
                "neg_max": round(max_n, 4),
                "threshold": round(thr, 4),
                "s1_miss_total": int(np.sum(s1_miss_sub)),
                "s1_miss_hit": int(np.sum(hits & s1_miss_sub)),
                "s1_miss_rate": round(float(np.sum(hits & s1_miss_sub)) / int(np.sum(s1_miss_sub)), 4),
                "cascade_hit": int(np.sum(((~stage1_miss_mask) | hits) & q_mask)),
                "cascade_total": int(np.sum(q_mask)),
                "cascade_rate": round(float(np.sum(((~stage1_miss_mask) | hits) & q_mask)) / int(np.sum(q_mask)), 4),
                "pos_cross_wrong_hits": wrong_cnt,
                "by_transform": by_tf,
            }
        # 聯集 ORB-Full ∪ SSCD-ResNet50 / SSCD-ResNeXt101
        reg_combos = {}
        for cname, m1, m2 in [
            ("SSCD-ResNet50_OR_ORB-Full", "SSCD-ResNet50", "ORB-Full"),
            ("SSCD-ResNeXt101_OR_ORB-Full", "SSCD-ResNeXt101", "ORB-Full"),
            ("DINOv2-ViT-S14_OR_ORB-Full", "DINOv2-ViT-S14", "ORB-Full"),
        ]:
            u = reg_masks[m1] | reg_masks[m2]
            by_tf = {}
            for spec in transform_specs:
                tname = spec["name"]
                m_idxs = [qi for qi, q in enumerate(queries) if q["transform"] == tname and s1_miss_sub[qi]]
                if not m_idxs:
                    continue
                h_cnt = int(sum(1 for qi in m_idxs if u[qi]))
                by_tf[tname] = {"s1_miss_total": len(m_idxs), "s1_miss_hit": h_cnt, "s1_miss_rate": round(h_cnt / len(m_idxs), 4)}
            reg_combos[cname] = {
                "s1_miss_total": int(np.sum(s1_miss_sub)),
                "s1_miss_hit": int(np.sum(u & s1_miss_sub)),
                "s1_miss_rate": round(float(np.sum(u & s1_miss_sub)) / int(np.sum(s1_miss_sub)), 4),
                "m1_unique": int(np.sum(reg_masks[m1] & (~reg_masks[m2]) & s1_miss_sub)),
                "m2_unique": int(np.sum((~reg_masks[m1]) & reg_masks[m2] & s1_miss_sub)),
                "cascade_hit": int(np.sum(((~stage1_miss_mask) | u) & q_mask)),
                "cascade_total": int(np.sum(q_mask)),
                "cascade_rate": round(float(np.sum(((~stage1_miss_mask) | u) & q_mask)) / int(np.sum(q_mask)), 4),
                "by_transform": by_tf,
            }
        return {
            "label": label,
            "neg_pair_count": len(sub_neg_pairs),
            "query_total": int(np.sum(q_mask)),
            "s1_miss_total": int(np.sum(s1_miss_sub)),
            "methods": reg_methods,
            "combinations": reg_combos,
        }

    regimes = {
        "all_hard_negatives": _eval_regime(
            "全體困難負樣本（含實拍同條件不同人＋同場景連拍＋合成相似構圖）",
            set(neg_pair_counts.keys()),
            real_queries_only=False,
        ),
        "real_photos_with_same_scene": _eval_regime(
            "純實拍困難負樣本（FairFace 同性別年齡族群不同人＋DFDC／MV 同場景不同張，排除合成幾何圖）",
            {
                "cross_bank:fairface_same_demo",
                "within:fairface_same_demo",
                "cross_bank:dfdc_other_real",
                "within:dfdc_other_real",
                "cross_bank:mv_diff_shot",
                "within:mv_diff_shot",
            },
            real_queries_only=True,
        ),
        "diff_people_portraits_only": _eval_regime(
            "不同人相似構圖負樣本（FairFace 同性別同年齡同族群 480 張不同人，排除同人同場景連拍）",
            {
                "cross_bank:fairface_same_demo",
                "within:fairface_same_demo",
            },
            real_queries_only=True,
        ),
    }

    print("\n================ 三種負樣本情境零誤判校準對照 ================")
    for rkey, reg in regimes.items():
        print(f"\n[{rkey}] {reg['label']}（負配對={reg['neg_pair_count']}，第一關漏接={reg['s1_miss_total']}/{reg['query_total']}）")
        for mname, mr in reg["methods"].items():
            print(
                f"  {mname:16s} | 門檻={mr['threshold']:<8} (neg_max={mr['neg_max']:<8}) "
                f"| 漏接補救={mr['s1_miss_hit']:3d}/{mr['s1_miss_total']} ({100*mr['s1_miss_rate']:5.1f}%) "
                f"| S1+S2={mr['cascade_hit']:3d}/{mr['cascade_total']} ({100*mr['cascade_rate']:5.1f}%) "
                f"| 跨張誤配={mr['pos_cross_wrong_hits']}"
            )
        for cname, cr in reg["combinations"].items():
            print(
                f"  {cname:28s} | 漏接補救={cr['s1_miss_hit']:3d}/{cr['s1_miss_total']} ({100*cr['s1_miss_rate']:5.1f}%) "
                f"| 神經獨補={cr['m1_unique']:3d} | ORB獨補={cr['m2_unique']:3d} "
                f"| S1+S2={cr['cascade_hit']:3d}/{cr['cascade_total']} ({100*cr['cascade_rate']:5.1f}%)"
            )

    out_payload = {
        "run_id": manifest["run_id"],
        "device": str(device),
        "neg_pair_total": len(neg_pairs),
        "neg_pair_counts": neg_pair_counts,
        "stage1_summary": stage1["summary"],
        "stage1_by_transform": stage1["by_transform"],
        "methods": results,
        "combinations": combos,
        "regimes": regimes,
    }
    out_run = run_dir / "stage2_eval_results.json"
    out_main = ROOT / "results" / "sscd_eval" / "stage2_eval_results.json"
    out_text = json.dumps(out_payload, ensure_ascii=False, indent=2)
    out_run.write_text(out_text, encoding="utf-8")
    out_main.write_text(out_text, encoding="utf-8")
    print(f"\n結果已寫入：{out_main}")


if __name__ == "__main__":
    main()
