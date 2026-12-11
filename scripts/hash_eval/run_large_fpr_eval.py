#!/usr/bin/env python3
"""大規模異圖誤配率壓力測試腳本（僅使用公開、非私密影像資料集）。

資料來源（固定種子 20261130）：
1. LFW 公開人臉照片：1,000 張（每人目錄至多抽 1 張，確保不同人物，原圖品質 >= 50）
2. FairFace 驗證集公開人臉照片：1,000 張（由 zip 記憶體讀取，原圖品質 >= 50）
3. DFDC part_00 REAL 原片之獨立 1080p 場景影格與非人臉背景裁塊（逐部解出取 1 幀即刪，
   並以原圖八方向 PDQ > 64 去重排除同場景影片）

總配對數：超過 200 萬組不重複異圖配對。
演算法：使用 float32 +-1 矩陣乘法精確計算 256-bit 漢明距離（數學上與逐位元 XOR+popcount 完全等價，
零近似誤差），針對任一候選區塊距離 <= 35 之配對再完整呼叫 `fingerprint.match_image_regions`
精確檢驗所有方案（含同方向多區塊共識與單區塊門檻）。

執行方式：
  face_check_app/.venv/bin/python scripts/hash_eval/run_large_fpr_eval.py
"""

from __future__ import annotations

import io
import json
import os
import random
import signal
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "face_check_app"))

import fingerprint as fp  # noqa: E402


LFW_DIR = Path.home() / "Datasets" / "lfw" / "extracted"
FAIRFACE_ZIP = Path.home() / "Datasets" / "fairface" / "fairface-img-margin125-trainval.zip"
DFDC_ZIP = Path.home() / "Downloads" / "dfdc_train_part_00.zip"
OUT_DIR = REPO_ROOT / "results" / "hash_eval_draft"

RNG_SEED = 20261130
N_LFW = 1000
N_FAIRFACE = 1000
QUALITY_THR = fp.META_DEFAULT_QUALITY_THRESHOLD


def _hex_to_pm1_row(pdq_hex: str) -> np.ndarray:
    """將 64-char PDQ hex 轉為長度 256 的 {-1.0, +1.0} float32 向量。"""
    raw = np.frombuffer(bytes.fromhex(pdq_hex), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="big")
    return (bits.astype(np.float32) * 2.0) - 1.0


def _extract_worker(task: tuple[str, str, bytes]) -> dict[str, Any] | None:
    """多核心子程序：解碼圖片並計算原圖＋去邊框＋C6＋2x2＋3x3 區域指紋（含 8 方向）。"""
    img_id, source, jpeg_bytes = task
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        primary_hex, primary_q = fp.compute_pdq_from_rgb(rgb)
        if primary_q < QUALITY_THR:
            return None
        q_frame = fp.image_query_frame(
            rgb,
            check_dihedral=True,
            include_regions=True,
            include_deborder=True,
            center_scales=fp.DEFAULT_CENTER_SCALES,
        )
        # 僅保留品質達標的區域供比對，並精簡成純 dict（不含像素）
        valid_regs = [r for r in q_frame["regions"] if int(r["quality"]) >= QUALITY_THR]
        if not valid_regs:
            return None
        return {
            "id": img_id,
            "source": source,
            "quality": primary_q,
            "pdq_hex": primary_hex,
            "debordered": bool(q_frame["debordered"]),
            "regions": valid_regs,
        }
    except Exception:
        return None


def _collect_lfw_tasks(n_target: int, rng: random.Random) -> list[tuple[str, str, bytes]]:
    person_dirs = sorted(p for p in (LFW_DIR / "lfw").iterdir() if p.is_dir())
    rng.shuffle(person_dirs)
    # 預抽多 15% 預備，避免少數低品質圖片被過濾後不足 n_target
    tasks: list[tuple[str, str, bytes]] = []
    for idx, pdir in enumerate(person_dirs):
        if len(tasks) >= int(n_target * 1.15):
            break
        jpgs = sorted(pdir.glob("*.jpg"))
        if not jpgs:
            continue
        tasks.append((f"lfw_{idx:04d}", "LFW", jpgs[0].read_bytes()))
    return tasks


def _collect_fairface_tasks(n_target: int, rng: random.Random) -> list[tuple[str, str, bytes]]:
    tasks: list[tuple[str, str, bytes]] = []
    with zipfile.ZipFile(FAIRFACE_ZIP, "r") as zf:
        val_names = sorted(n for n in zf.namelist() if n.startswith("val/") and n.endswith(".jpg"))
        rng.shuffle(val_names)
        for idx, name in enumerate(val_names):
            if len(tasks) >= int(n_target * 1.15):
                break
            tasks.append((f"ff_{idx:04d}", "FairFace", zf.read(name)))
    return tasks


def _collect_dfdc_scene_tasks() -> list[tuple[str, str, bytes]]:
    """從 DFDC part_00 所有 REAL 影片各抽 1 幀 1080p 真實場景，並額外切出左右非居中背景塊。
    單部解出、取幀即刪；以原圖八方向 PDQ > 64 去除同場景重複影片。
    """
    tasks: list[tuple[str, str, bytes]] = []
    kept_scene_hexes: list[str] = []

    with zipfile.ZipFile(DFDC_ZIP, "r") as zf:
        meta = json.loads(zf.read("dfdc_train_part_0/metadata.json"))
        reals = sorted(k for k, v in meta.items() if v.get("label") == "REAL")

        with tempfile.TemporaryDirectory(prefix="dfdc_scene_fpr_") as tmp_str:
            tmp_dir = Path(tmp_str)
            for idx, clip_name in enumerate(reals):
                vid_path = tmp_dir / clip_name
                try:
                    vid_path.write_bytes(zf.read("dfdc_train_part_0/" + clip_name))
                    cap = cv2.VideoCapture(str(vid_path), cv2.CAP_FFMPEG)
                    # 取第 30 幀（約第 1 秒）
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, bgr = cap.read()
                    cap.release()
                    if not ok or bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    dih, q = fp.compute_pdq_dihedral_pixel(rgb)
                    if q < QUALITY_THR:
                        continue
                    # 排除同場景／同演員重複房間影片（原圖八方向任一 <= 64 視為同場景）
                    if kept_scene_hexes:
                        q_hexes = [h for _, h in dih]
                        dmat = fp.hamming_distance_matrix(q_hexes, kept_scene_hexes)
                        if int(dmat.min()) <= 64:
                            continue
                    kept_scene_hexes.append(dih[0][1])

                    # 儲存為高品質記憶體 JPEG bytes（縮至長邊 640 加速後續多區塊 PDQ，不影響場景特徵）
                    h, w = rgb.shape[:2]
                    scale = min(1.0, 640.0 / max(h, w))
                    scene_rgb = (
                        cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                        if scale < 1.0
                        else rgb
                    )
                    buf = io.BytesIO()
                    Image.fromarray(scene_rgb).save(buf, format="JPEG", quality=92)
                    tasks.append((f"scene_{len(kept_scene_hexes):03d}", "SceneFull", buf.getvalue()))

                    # 另從寬景影片左右兩側切出「非居中純環境背景塊」（寬取左側 38%、高取上方 70%），
                    # 僅保留品質 >= 50 且與已收錄畫面距離 > 64 者，作為非人臉環境場景樣本
                    if w >= h:
                        bg_patch = np.ascontiguousarray(rgb[: int(h * 0.72), : int(w * 0.38)])
                    else:
                        bg_patch = np.ascontiguousarray(rgb[: int(h * 0.38), : int(w * 0.75)])
                    bg_dih, bg_q = fp.compute_pdq_dihedral_pixel(bg_patch)
                    if bg_q >= QUALITY_THR:
                        d_bg = fp.hamming_distance_matrix([hh for _, hh in bg_dih], kept_scene_hexes)
                        if int(d_bg.min()) > 64:
                            kept_scene_hexes.append(bg_dih[0][1])
                            bh, bw = bg_patch.shape[:2]
                            bscale = min(1.0, 480.0 / max(bh, bw))
                            bg_small = (
                                cv2.resize(bg_patch, (int(bw * bscale), int(bh * bscale)), interpolation=cv2.INTER_AREA)
                                if bscale < 1.0
                                else bg_patch
                            )
                            buf2 = io.BytesIO()
                            Image.fromarray(bg_small).save(buf2, format="JPEG", quality=92)
                            tasks.append((f"bg_{len(kept_scene_hexes):03d}", "SceneBG", buf2.getvalue()))
                finally:
                    vid_path.unlink(missing_ok=True)
    return tasks


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(RNG_SEED)
    n_workers = min(8, max(2, (os.cpu_count() or 4) - 1))

    print(f"[Large FPR Eval] 準備公開資料集（LFW {N_LFW} + FairFace {N_FAIRFACE} + DFDC 獨立場景與背景）…", flush=True)
    lfw_tasks = _collect_lfw_tasks(N_LFW, rng)
    ff_tasks = _collect_fairface_tasks(N_FAIRFACE, rng)
    scene_tasks = _collect_dfdc_scene_tasks()
    print(
        f"  候選素材：LFW={len(lfw_tasks)}, FairFace={len(ff_tasks)}, "
        f"DFDC獨立場景/背景={len(scene_tasks)}（耗時 {time.perf_counter() - t0:.1f}s）",
        flush=True,
    )

    t_ext = time.perf_counter()
    items_lfw: list[dict[str, Any]] = []
    items_ff: list[dict[str, Any]] = []
    items_scene: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_extract_worker, lfw_tasks, chunksize=16):
            if res is not None and len(items_lfw) < N_LFW:
                items_lfw.append(res)
        for res in pool.map(_extract_worker, ff_tasks, chunksize=16):
            if res is not None and len(items_ff) < N_FAIRFACE:
                items_ff.append(res)
        for res in pool.map(_extract_worker, scene_tasks, chunksize=8):
            if res is not None:
                items_scene.append(res)

    all_items = items_lfw + items_ff + items_scene
    n_total = len(all_items)
    total_pairs = n_total * (n_total - 1) // 2
    print(
        f"  萃取完成：共 {n_total} 張（LFW={len(items_lfw)}, FairFace={len(items_ff)}, "
        f"SceneFull={sum(1 for x in items_scene if x['source']=='SceneFull')}, "
        f"SceneBG={sum(1 for x in items_scene if x['source']=='SceneBG')}），"
        f"不重複異圖配對 = {total_pairs:,} 組（萃取耗時 {time.perf_counter() - t_ext:.1f}s）",
        flush=True,
    )

    # 建立 Target (原方向) 與 Query (8 方向) 的平展 float32 {-1, +1} 矩陣
    t_mat = time.perf_counter()
    t_rows: list[np.ndarray] = []
    t_img_idx: list[int] = []
    t_is_full: list[bool] = []

    q_rows: list[np.ndarray] = []
    q_img_idx: list[int] = []
    # 記錄每張圖在 q_rows 的起訖區間，方便批次切塊
    q_img_spans: list[tuple[int, int]] = []

    for img_i, it in enumerate(all_items):
        q_start = len(q_rows)
        for reg in it["regions"]:
            t_rows.append(_hex_to_pm1_row(reg["pdq_hex"]))
            t_img_idx.append(img_i)
            t_is_full.append(reg["kind"] == "full")
            for _, dhx in reg["dihedrals"]:
                q_rows.append(_hex_to_pm1_row(dhx))
                q_img_idx.append(img_i)
        q_img_spans.append((q_start, len(q_rows)))

    T_mat = np.ascontiguousarray(np.vstack(t_rows), dtype=np.float32)  # (M_t, 256)
    Q_mat = np.ascontiguousarray(np.vstack(q_rows), dtype=np.float32)  # (M_q, 256)
    t_img_arr = np.asarray(t_img_idx, dtype=np.int32)
    t_full_arr = np.asarray(t_is_full, dtype=bool)
    q_img_arr = np.asarray(q_img_idx, dtype=np.int32)
    print(
        f"  矩陣建置完成：Q={Q_mat.shape}, T={T_mat.shape}（耗時 {time.perf_counter() - t_mat:.1f}s），"
        f"開始精確掃描所有 {total_pairs:,} 組配對…",
        flush=True,
    )

    # 精確 BLAS 分塊掃描：
    # 1) 找出所有任一區塊任一方向距離 <= 35 的候選異圖對 (i < j)
    # 2) 同時精確追蹤所有配對的全局最小距離（全區塊與純全圖）
    CAND_THR = 35
    DOT_THR = 256.0 - 2.0 * CAND_THR - 0.1  # d <= 35 <=> dot >= 186.0

    t_scan = time.perf_counter()
    cand_pairs: set[tuple[int, int]] = set()
    global_any_min = 256
    global_full_min = 256
    # 額外追蹤不同子類配對（人臉-人臉、含場景圖）的全局最小距離
    face_count = len(items_lfw) + len(items_ff)
    min_dist_face_face = 256
    min_dist_with_scene = 256

    batch_imgs = 20
    T_T = np.ascontiguousarray(T_mat.T)  # (256, M_t)

    # 預先算每張圖在 T_mat 的起訖 index，方便上三角遮罩 (j > i)
    t_img_starts = np.searchsorted(t_img_arr, np.arange(n_total), side="left")
    t_img_ends = np.searchsorted(t_img_arr, np.arange(n_total), side="right")

    # 記錄每張圖在 Q_mat 裡屬於 full 區域的列遮罩
    q_is_full_list: list[bool] = []
    for it in all_items:
        for reg in it["regions"]:
            is_f = reg["kind"] == "full"
            q_is_full_list.extend([is_f] * len(reg["dihedrals"]))
    q_full_arr = np.asarray(q_is_full_list, dtype=bool)

    for b_start in range(0, n_total - 1, batch_imgs):
        b_end = min(n_total - 1, b_start + batch_imgs)
        q_lo = q_img_spans[b_start][0]
        q_hi = q_img_spans[b_end - 1][1]
        # 此批所有 i >= b_start，因此 j 只需看 j >= b_start + 1（上三角！）
        t_lo = int(t_img_starts[b_start + 1])
        if t_lo >= len(t_img_arr):
            break

        dots = Q_mat[q_lo:q_hi] @ T_T[:, t_lo:]  # (batch_q, rem_t)
        # 嚴格排除 j <= i（因為 batch 內多個 i 共享 t_lo）
        q_ids = q_img_arr[q_lo:q_hi]
        t_ids = t_img_arr[t_lo:]
        # 針對 b_start..b_end-1 範圍內的少數下三角欄位，把 j <= i 設成 -300
        overlap_t_hi = int(t_img_ends[b_end - 1]) - t_lo
        if overlap_t_hi > 0:
            sub_mask = q_ids[:, None] >= t_ids[None, :overlap_t_hi]
            dots[:, :overlap_t_hi] = np.where(sub_mask, -300.0, dots[:, :overlap_t_hi])

        # 更新全局最大內積（最小距離）
        max_dot_batch = float(dots.max())
        min_d_batch = int(round((256.0 - max_dot_batch) * 0.5))
        if min_d_batch < global_any_min:
            global_any_min = min_d_batch

        # 檢查 full vs full 最大內積
        qf_mask = q_full_arr[q_lo:q_hi]
        tf_mask = t_full_arr[t_lo:]
        if qf_mask.any() and tf_mask.any():
            max_dot_full = float(dots[qf_mask][:, tf_mask].max())
            min_d_full = int(round((256.0 - max_dot_full) * 0.5))
            if min_d_full < global_full_min:
                global_full_min = min_d_full

        # 分組最小距離（人臉-人臉 vs 含場景圖）
        if b_end <= face_count:
            t_face_end = int(t_img_starts[face_count]) - t_lo if face_count < n_total else dots.shape[1]
            if t_face_end > 0:
                d_ff = int(round((256.0 - float(dots[:, :t_face_end].max())) * 0.5))
                if d_ff < min_dist_face_face:
                    min_dist_face_face = d_ff
            if t_face_end < dots.shape[1]:
                d_sc = int(round((256.0 - float(dots[:, t_face_end:].max())) * 0.5))
                if d_sc < min_dist_with_scene:
                    min_dist_with_scene = d_sc
        else:
            if min_d_batch < min_dist_with_scene:
                min_dist_with_scene = min_d_batch

        # 收集所有距離 <= CAND_THR (35) 的候選異圖配對 (i, j)
        hit_r, hit_c = np.nonzero(dots >= DOT_THR)
        if hit_r.size > 0:
            for r_i, c_i in zip(q_ids[hit_r].tolist(), t_ids[hit_c].tolist()):
                if r_i < c_i:
                    cand_pairs.add((r_i, c_i))

        if (b_start // batch_imgs) % 20 == 0:
            print(
                f"    進度 {b_end:4d}/{n_total} | 目前最小距離={global_any_min} (全圖={global_full_min}) "
                f"| 候選(≤{CAND_THR})配對={len(cand_pairs)} ({time.perf_counter() - t_scan:.1f}s)",
                flush=True,
            )

    scan_s = round(time.perf_counter() - t_scan, 2)
    print(
        f"  精確掃描完成（耗時 {scan_s}s）！全局最小距離={global_any_min}（全圖={global_full_min}，"
        f"人臉-人臉={min_dist_face_face}，含場景={min_dist_with_scene}），距離 ≤{CAND_THR} 候選配對={len(cand_pairs)} 組",
        flush=True,
    )

    # 對所有候選配對 (d <= 35) 完整跑正式的 `match_image_regions` 逐方案精確核對！
    keep_c3 = {"full_orig", "full_deborder", "center_90", "center_80", "center_70"}
    design_specs: list[tuple[str, str, bool, dict[str, Any]]] = [
        ("baseline_pix8", "舊版基準（原圖八方向 ≤31）", False, {"region_mode": "full_only"}),
        ("deborder_only", "僅自動去邊框並列（全圖 ≤31）", False, {"region_mode": "deborder_only"}),
        ("c3_any31", "去邊框＋中心(90/80/70)＋2×2/3×3（任一 ≤31）", True, {"region_mode": "any_region"}),
        ("c6_any31", "去邊框＋C6(95–70)＋2×2/3×3（任一 ≤31）", False, {"region_mode": "any_region"}),
        ("c6_strict26", "去邊框＋C6＋2×2/3×3（全圖 ≤31、子區塊 ≤26）", False, {"region_mode": "region_strict", "region_strict_threshold": 26}),
        ("c6_strict24", "去邊框＋C6＋2×2/3×3（全圖 ≤31、子區塊 ≤24）", False, {"region_mode": "region_strict", "region_strict_threshold": 24}),
        ("c6_consensus2", "去邊框＋C6＋2×2/3×3（全圖 ≤31 或同方向 ≥2 區塊 ≤31）", False, {"region_mode": "consensus_only", "min_region_consensus": 2}),
        ("c6_default", "預設方案（全圖 ≤31，或同方向 ≥2 區塊 ≤31，或中心區塊 ≤24）", False, {"region_mode": "consensus_or_strict", "region_strict_threshold": 24, "min_region_consensus": 2}),
    ]

    fp_counts: dict[str, int] = {k: 0 for k, _, _, _ in design_specs}
    fp_counts_face: dict[str, int] = {k: 0 for k, _, _, _ in design_specs}
    fp_counts_scene: dict[str, int] = {k: 0 for k, _, _, _ in design_specs}
    cand_details: list[dict[str, Any]] = []

    for i, j in sorted(cand_pairs):
        it_i = all_items[i]
        it_j = all_items[j]
        qf6 = {"frame_number": 0, "timestamp_s": 0.0, "quality": it_i["quality"], "pdq_hex": it_i["pdq_hex"], "regions": it_i["regions"]}
        tf6 = {"frame_number": 0, "timestamp_s": 0.0, "quality": it_j["quality"], "pdq_hex": it_j["pdq_hex"], "regions": it_j["regions"]}
        entry6 = {"id": it_j["id"], "media_type": "image", "pdq_hex": it_j["pdq_hex"], "frames": [tf6]}

        qf3 = {**qf6, "regions": [r for r in it_i["regions"] if r["name"] in keep_c3 or r["kind"] in ("grid2", "grid3")]}
        tf3 = {**tf6, "regions": [r for r in it_j["regions"] if r["name"] in keep_c3 or r["kind"] in ("grid2", "grid3")]}
        entry3 = {"id": it_j["id"], "media_type": "image", "pdq_hex": it_j["pdq_hex"], "frames": [tf3]}

        is_face_pair = (i < face_count) and (j < face_count)
        pair_rec: dict[str, Any] = {
            "pair": f"{it_i['id']}({it_i['source']})_vs_{it_j['id']}({it_j['source']})",
            "is_face_only": is_face_pair,
            "matched_designs": [],
        }

        for dkey, _, use_c3, kwargs in design_specs:
            r = fp.match_image_regions(
                qf3 if use_c3 else qf6,
                tf3 if use_c3 else tf6,
                entry3 if use_c3 else entry6,
                distance_threshold=31,
                quality_threshold=QUALITY_THR,
                check_dihedral=True,
                **kwargs,
            )
            if dkey == "c6_any31":
                pair_rec["any_min_dist"] = r["min_distance"]
                pair_rec["full_dist"] = r["full_distance"]
                pair_rec["consensus_blocks"] = r["consensus_blocks"]
                pair_rec["matched_region_pair"] = list(r.get("matched_region_pair") or [])
            if r["matched"]:
                fp_counts[dkey] += 1
                if is_face_pair:
                    fp_counts_face[dkey] += 1
                else:
                    fp_counts_scene[dkey] += 1
                pair_rec["matched_designs"].append(dkey)

        if pair_rec["matched_designs"] or (pair_rec.get("any_min_dist") is not None and pair_rec["any_min_dist"] <= 35):
            cand_details.append(pair_rec)

    face_pairs = face_count * (face_count - 1) // 2
    scene_involved_pairs = total_pairs - face_pairs

    print("\n================ 大規模異圖誤配率結果彙總 ================")
    print(f"總圖片數：{n_total:,}（總異圖配對：{total_pairs:,}；人臉-人臉：{face_pairs:,}；含非居中場景／背景：{scene_involved_pairs:,}）")
    results_by_design: dict[str, Any] = {}
    for dkey, dlabel, _, _ in design_specs:
        cnt = fp_counts[dkey]
        fpr = 100.0 * cnt / total_pairs
        results_by_design[dkey] = {
            "label": dlabel,
            "total_false_matches": cnt,
            "total_fpr_pct": round(fpr, 6),
            "face_face_false_matches": fp_counts_face[dkey],
            "face_face_fpr_pct": round(100.0 * fp_counts_face[dkey] / max(1, face_pairs), 6),
            "scene_involved_false_matches": fp_counts_scene[dkey],
            "scene_involved_fpr_pct": round(100.0 * fp_counts_scene[dkey] / max(1, scene_involved_pairs), 6),
        }
        print(
            f"  {dkey:15s} | 總誤配={cnt:4d}/{total_pairs:,} ({fpr:.5f}%) "
            f"| 人臉-人臉={fp_counts_face[dkey]:4d} | 含場景={fp_counts_scene[dkey]:4d}",
            flush=True,
        )

    if cand_details:
        print(f"\n[距離 ≤{CAND_THR} 配對明細（最多顯示前 20 筆）]")
        for rec in sorted(cand_details, key=lambda x: x.get("any_min_dist", 256))[:20]:
            print(" ", rec)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seed": RNG_SEED,
        "dataset_counts": {
            "total_images": n_total,
            "lfw": len(items_lfw),
            "fairface": len(items_ff),
            "dfdc_independent_scenes": sum(1 for x in items_scene if x["source"] == "SceneFull"),
            "dfdc_background_patches": sum(1 for x in items_scene if x["source"] == "SceneBG"),
        },
        "pair_counts": {
            "total_pairs": total_pairs,
            "face_face_pairs": face_pairs,
            "scene_involved_pairs": scene_involved_pairs,
        },
        "min_distances": {
            "global_any_region_min": global_any_min,
            "global_full_min": global_full_min,
            "face_face_any_region_min": min_dist_face_face,
            "scene_involved_any_region_min": min_dist_with_scene,
        },
        "candidate_le_35_count": len(cand_pairs),
        "candidate_details_sample": sorted(cand_details, key=lambda x: x.get("any_min_dist", 256))[:50],
        "designs": results_by_design,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "large_fpr_metrics.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] 大規模誤配率評估完成（耗時 {payload['elapsed_s']}s），結果已輸出至 {out_json}", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
