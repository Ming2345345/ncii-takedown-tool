"""階段二整合後完整流程驗證：前後對照、500+ 負樣本完整流程零誤認（門檻 24）、與清單 1/50/500 張耗時實測。

全程直接呼叫整合後的 face_check_app/fingerprint.py 產品函式（build_fingerprint_entry、match_suspicious_file），
絕不使用私人照片。
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import os
import random
import statistics
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "face_check_app"
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(ROOT / "scripts" / "orb2_validation"))

import fingerprint as fp  # noqa: E402
import photo_orb_features as orb2  # noqa: E402
from run_phase1_validation import (  # noqa: E402
    FAIRFACE_TRAIN_CSV,
    FAIRFACE_VAL_CSV,
    FAIRFACE_ZIP,
    LFW_DIR,
    PRIOR_FINAL_DIR,
    load_prior_exclusions,
    make_synthetic_bgr,
)

OUT_DIR = ROOT / "results" / "orb2_validation"
SEED = 20261205

_W_BANK: list[dict[str, Any]] = []


def _init_bank_worker(bank: list[dict[str, Any]]) -> None:
    global _W_BANK
    cv2.setNumThreads(1)
    _W_BANK = bank


def _eval_full_pipeline_file(item: tuple[str, str, str]) -> dict[str, Any]:
    """對單一檔案跑完整產品流程（門檻 24），回傳是否命中與耗時。"""
    item_id, group, path_str = item
    t0 = time.perf_counter()
    res = fp.match_suspicious_file(
        Path(path_str),
        Path(path_str).name,
        _W_BANK,
        allow_small_rotation=True,
        max_rotation_angle=12,
        enable_stage2_orb=True,
    )
    dt = time.perf_counter() - t0
    best_orb2 = max((c.get("orb2_score") or 0 for c in res["comparisons"]), default=0)
    hits = [
        {
            "entry_id": c["entry_id"],
            "entry_orig": next((b["orig_filename"] for b in _W_BANK if b["id"] == c["entry_id"]), ""),
            "match_source": c["match_source"],
            "min_distance": c["min_distance"],
            "orb2_inliers": c.get("orb2_inliers"),
            "orb2_threshold": c.get("orb2_threshold"),
        }
        for c in res["comparisons"]
        if c["matched"]
    ]
    return {
        "id": item_id,
        "group": group,
        "any_match": res["any_match"],
        "hits": hits,
        "max_orb2_score": best_orb2,
        "elapsed_s": round(dt, 4),
    }


def _eval_before_after_query(item: tuple[str, str, str, str, str]) -> dict[str, Any]:
    qid, base_id, base_source, transform, path_str = item
    p = Path(path_str)
    # 整合前（關閉第二關）
    res_before = fp.match_suspicious_file(
        p, p.name, _W_BANK, allow_small_rotation=True, max_rotation_angle=12, enable_stage2_orb=False,
    )
    # 整合後（開啟第二關，門檻 24）
    res_after = fp.match_suspicious_file(
        p, p.name, _W_BANK, allow_small_rotation=True, max_rotation_angle=12, enable_stage2_orb=True,
    )
    id_to_base = {b["id"]: b["orig_filename"] for b in _W_BANK}
    b_hits = [id_to_base[c["entry_id"]] for c in res_before["comparisons"] if c["matched"]]
    a_hits = [id_to_base[c["entry_id"]] for c in res_after["comparisons"] if c["matched"]]
    a_sources = {id_to_base[c["entry_id"]]: c["match_source"] for c in res_after["comparisons"] if c["matched"]}
    return {
        "id": qid,
        "base_id": base_id,
        "base_source": base_source,
        "transform": transform,
        "before_hit_correct": base_id in b_hits,
        "before_wrong_hits": sum(1 for h in b_hits if h != base_id),
        "after_hit_correct": base_id in a_hits,
        "after_wrong_hits": sum(1 for h in a_hits if h != base_id),
        "after_source": a_sources.get(base_id, "none"),
    }


def run_before_after_comparison(workers: int) -> dict[str, Any]:
    """用整合後的產品程式重跑 eval_20261203_final（900 張困難變形 × 50 張已知庫）前後對照。"""
    print("\n[1/3] 整合前後對照（直接呼叫產品 match_suspicious_file，門檻 24）...")
    t0 = time.perf_counter()
    manifest = json.loads((PRIOR_FINAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    bases = manifest["bases"]
    queries = manifest["queries"]
    specs = manifest["transform_specs"]

    bank = [
        fp.build_fingerprint_entry(PRIOR_FINAL_DIR / b["path"], b["id"])
        for b in bases
    ]
    assert all(e.get("has_orb2_features") for e in bank)

    items = [
        (q["id"], q["base_id"], q["base_source"], q["transform"], str(PRIOR_FINAL_DIR / q["path"]))
        for q in queries
    ]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_bank_worker, initargs=(bank,)
    ) as ex:
        results = list(ex.map(_eval_before_after_query, items, chunksize=8))

    all_total = len(results)
    before_all = sum(1 for r in results if r["before_hit_correct"])
    after_all = sum(1 for r in results if r["after_hit_correct"])
    s1_miss_all = sum(1 for r in results if not r["before_hit_correct"])
    s2_rescued_all = sum(1 for r in results if (not r["before_hit_correct"]) and r["after_hit_correct"])

    real_res = [r for r in results if r["base_source"] != "synthetic"]
    before_real = sum(1 for r in real_res if r["before_hit_correct"])
    after_real = sum(1 for r in real_res if r["after_hit_correct"])
    s1_miss_real = sum(1 for r in real_res if not r["before_hit_correct"])
    s2_rescued_real = sum(1 for r in real_res if (not r["before_hit_correct"]) and r["after_hit_correct"])

    before_wrong = sum(r["before_wrong_hits"] for r in results)
    after_wrong = sum(r["after_wrong_hits"] for r in results)

    by_tf = {}
    for sp in specs:
        tn = sp["name"]
        sub = [r for r in results if r["transform"] == tn]
        sub_r = [r for r in real_res if r["transform"] == tn]
        by_tf[tn] = {
            "category": sp["category"],
            "description": sp["description"],
            "all_total": len(sub),
            "before_all": sum(1 for r in sub if r["before_hit_correct"]),
            "after_all": sum(1 for r in sub if r["after_hit_correct"]),
            "real_total": len(sub_r),
            "before_real": sum(1 for r in sub_r if r["before_hit_correct"]),
            "after_real": sum(1 for r in sub_r if r["after_hit_correct"]),
            "rescued_by_stage2_all": sum(1 for r in sub if (not r["before_hit_correct"]) and r["after_hit_correct"]),
        }

    dt = round(time.perf_counter() - t0, 2)
    print(
        f"  -> 前後對照完成（{dt}s）：全集 {before_all}/{all_total} ({100*before_all/all_total:.1f}%) "
        f"→ {after_all}/{all_total} ({100*after_all/all_total:.1f}%)，"
        f"漏接救回 {s2_rescued_all}/{s1_miss_all} ({100*s2_rescued_all/s1_miss_all:.1f}%)；"
        f"純實拍 {before_real}/{len(real_res)} ({100*before_real/len(real_res):.1f}%) "
        f"→ {after_real}/{len(real_res)} ({100*after_real/len(real_res):.1f}%)，"
        f"跨張誤配：前={before_wrong}、後={after_wrong}"
    )
    return {
        "threshold": fp.DEFAULT_STAGE2_ORB_MIN_INLIERS,
        "all_total": all_total,
        "before_all": before_all,
        "before_all_rate": round(before_all / all_total, 4),
        "after_all": after_all,
        "after_all_rate": round(after_all / all_total, 4),
        "s1_miss_all": s1_miss_all,
        "s2_rescued_all": s2_rescued_all,
        "s2_rescue_all_rate": round(s2_rescued_all / s1_miss_all, 4),
        "real_total": len(real_res),
        "before_real": before_real,
        "before_real_rate": round(before_real / len(real_res), 4),
        "after_real": after_real,
        "after_real_rate": round(after_real / len(real_res), 4),
        "s1_miss_real": s1_miss_real,
        "s2_rescued_real": s2_rescued_real,
        "s2_rescue_real_rate": round(s2_rescued_real / s1_miss_real, 4),
        "before_cross_wrong_hits": before_wrong,
        "after_cross_wrong_hits": after_wrong,
        "by_transform": by_tf,
        "elapsed_sec": dt,
    }


def run_integrated_negative_check(workers: int, n_ff: int = 300, n_lfw: int = 200, n_syn: int = 100) -> dict[str, Any]:
    """用整合後的完整產品流程（第一關含 ±12° 轉正 ＋ 第二關 ORB 門檻 24）跑 600 張全新負樣本 × 50 張已知庫。"""
    print(f"\n[2/3] 整合後完整流程負樣本驗證（{n_ff + n_lfw + n_syn} 張 × 50 張已知庫，門檻 24）...")
    t0 = time.perf_counter()
    rng = random.Random(SEED)
    used_ff, _ = load_prior_exclusions()

    # 也排除階段一已知清單
    p1 = json.loads((OUT_DIR / "phase1_results.json").read_text(encoding="utf-8"))
    for k in p1.get("known_list", []):
        ref = k.get("ref", "")
        if ref.startswith("fairface:"):
            used_ff.add(ref.split(":", 1)[1])

    with tempfile.TemporaryDirectory(prefix="orb2_neg_full_") as td:
        td_path = Path(td)
        bank_dir = td_path / "bank"
        neg_dir = td_path / "negs"
        bank_dir.mkdir()
        neg_dir.mkdir()

        # 建立 50 張已知庫（25 FairFace + 15 LFW 單人 + 10 合成圖）
        bank_entries: list[dict[str, Any]] = []
        used_lfw_people: set[str] = set()
        used_ff_crcs: set[tuple[int, int]] = set()

        with zipfile.ZipFile(FAIRFACE_ZIP, "r") as zf:
            info_map = {i.filename: i for i in zf.infolist() if i.filename.lower().endswith(".jpg")}
            for fn in used_ff:
                if fn in info_map:
                    used_ff_crcs.add((info_map[fn].CRC, info_map[fn].file_size))
            with FAIRFACE_VAL_CSV.open("r", encoding="utf-8") as f:
                ff_rows = [r["file"] for r in csv.DictReader(f)]
            with FAIRFACE_TRAIN_CSV.open("r", encoding="utf-8") as f:
                ff_rows.extend(r["file"] for r in csv.DictReader(f))
            rng.shuffle(ff_rows)

            picked_ff_bank: list[str] = []
            picked_ff_neg: list[str] = []
            for fn in ff_rows:
                if fn in used_ff or fn not in info_map:
                    continue
                sig = (info_map[fn].CRC, info_map[fn].file_size)
                if sig in used_ff_crcs:
                    continue
                used_ff_crcs.add(sig)
                if len(picked_ff_bank) < 25:
                    picked_ff_bank.append(fn)
                elif len(picked_ff_neg) < n_ff:
                    picked_ff_neg.append(fn)
                else:
                    break

            for i, fn in enumerate(picked_ff_bank):
                p = bank_dir / f"bank_ff_{i:02d}.jpg"
                p.write_bytes(zf.read(fn))
                bank_entries.append(fp.build_fingerprint_entry(p, f"fairface:{fn}"))

            neg_items: list[tuple[str, str, str]] = []
            for i, fn in enumerate(picked_ff_neg):
                p = neg_dir / f"neg_ff_{i:03d}.jpg"
                p.write_bytes(zf.read(fn))
                neg_items.append((f"neg_ff_{i:03d}", "fairface", str(p)))

        # LFW：15 位不同人進已知庫，另外 200 位不同人當負樣本（嚴格不同 person_name）
        lfw_people = sorted(d.name for d in LFW_DIR.iterdir() if d.is_dir() and list(d.glob("*.jpg")))
        rng.shuffle(lfw_people)
        for i, person in enumerate(lfw_people[:15]):
            used_lfw_people.add(person)
            img_p = sorted((LFW_DIR / person).glob("*.jpg"))[0]
            bank_entries.append(fp.build_fingerprint_entry(img_p, f"lfw:{person}/{img_p.name}"))
        for i, person in enumerate(lfw_people[15 : 15 + n_lfw]):
            img_p = sorted((LFW_DIR / person).glob("*.jpg"))[0]
            neg_items.append((f"neg_lfw_{i:03d}", "lfw_diff_person", str(img_p)))

        # Synthetic：10 張進已知庫，100 張無關負樣本
        for i in range(10):
            bgr = make_synthetic_bgr(i % 7, fg_seed=500000 + i)
            p = bank_dir / f"bank_syn_{i:02d}.jpg"
            cv2.imwrite(str(p), bgr)
            bank_entries.append(fp.build_fingerprint_entry(p, f"synth_bank_{i:02d}"))
        for i in range(n_syn):
            bgr = make_synthetic_bgr(i % 7, fg_seed=600000 + i)
            p = neg_dir / f"neg_syn_{i:03d}.jpg"
            cv2.imwrite(str(p), bgr)
            neg_items.append((f"neg_syn_{i:03d}", "synthetic", str(p)))

        assert len(bank_entries) == 50
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_init_bank_worker, initargs=(bank_entries,)
        ) as ex:
            neg_results = list(ex.map(_eval_full_pipeline_file, neg_items, chunksize=8))

    fp_items = [r for r in neg_results if r["any_match"]]
    by_group: dict[str, dict[str, Any]] = {}
    for g in ("fairface", "lfw_diff_person", "synthetic"):
        sub = [r for r in neg_results if r["group"] == g]
        by_group[g] = {
            "images": len(sub),
            "pairs": len(sub) * len(bank_entries),
            "fp_images": sum(1 for r in sub if r["any_match"]),
            "max_orb2_score": max((r["max_orb2_score"] for r in sub), default=0),
            "median_elapsed_s": round(statistics.median([r["elapsed_s"] for r in sub]), 3) if sub else 0.0,
        }

    dt = round(time.perf_counter() - t0, 2)
    print(
        f"  -> 完整流程負樣本完成（{dt}s）：{len(neg_results)} 張 × 50 張 = {len(neg_results)*50:,} 組配對，"
        f"誤認張數={len(fp_items)}，各組最大 ORB2 分數="
        + ", ".join(f"{g}:{v['max_orb2_score']}" for g, v in by_group.items())
    )
    return {
        "threshold": fp.DEFAULT_STAGE2_ORB_MIN_INLIERS,
        "known_count": len(bank_entries),
        "negative_images": len(neg_results),
        "total_pairs": len(neg_results) * len(bank_entries),
        "fp_images": len(fp_items),
        "fp_details": fp_items,
        "by_group": by_group,
        "elapsed_sec": dt,
    }


def run_latency_benchmark() -> dict[str, Any]:
    """量測清單 1／50／500 張時，第一關命中、第二關命中與無關照片未命中的實際比對耗時。"""
    print("\n[3/3] 測量清單 1／50／500 張比對耗時（單執行緒端到端，貼近伺服器實際請求）...")
    cv2.setNumThreads(0)  # 恢復預設
    rng = random.Random(SEED + 77)

    with tempfile.TemporaryDirectory(prefix="orb2_bench_") as td:
        td_path = Path(td)
        # 建立 500 張已知照片（從 FairFace 記憶體串流寫暫存建立指紋項目）
        entries_500: list[dict[str, Any]] = []
        with zipfile.ZipFile(FAIRFACE_ZIP, "r") as zf:
            all_jpgs = [i.filename for i in zf.infolist() if i.filename.lower().endswith(".jpg")]
            rng.shuffle(all_jpgs)
            tmp_jpg = td_path / "tmp_bank.jpg"
            # 第 0 張同時存成原圖與翻拍透視查詢圖
            q_orig_path = td_path / "query_orig.jpg"
            q_orig_path.write_bytes(zf.read(all_jpgs[0]))
            entries_500.append(fp.build_fingerprint_entry(q_orig_path, "known_000.jpg"))

            # 產生翻拍透視版（保證第一關漏接、第二關救回）
            import fingerprint_self_test as fst
            with Image.open(q_orig_path) as im0:
                recap_img, recap_raw = fst._recapture_perspective(im0.convert("RGB"))
                _ = recap_img
            q_recap_path = td_path / "query_recap.jpg"
            q_recap_path.write_bytes(recap_raw)

            # 產生無關圖查詢檔
            q_unrel_path = td_path / "query_unrelated.jpg"
            q_unrel_path.write_bytes(zf.read(all_jpgs[600]))

            t_build0 = time.perf_counter()
            for idx in range(1, 500):
                tmp_jpg.write_bytes(zf.read(all_jpgs[idx]))
                entries_500.append(fp.build_fingerprint_entry(tmp_jpg, f"known_{idx:03d}.jpg"))
            build_500_s = time.perf_counter() - t_build0

        # 預先準備 RGB 以額外獨立量測純第二關 ORB 耗時
        rgb_recap = fp.load_image_rgb(q_recap_path)
        rgb_unrel = fp.load_image_rgb(q_unrel_path)

        bench: dict[str, Any] = {
            "build_entry_avg_ms": round(build_500_s / 499 * 1000, 2),
            "bank_sizes": {},
        }

        for size in (1, 50, 500):
            bank = entries_500[:size]
            # 把命中的目標放到最後一筆（worst-case index）來測第二關翻拍命中
            bank_worst = bank[1:] + [bank[0]] if size > 1 else bank
            runs = 5 if size <= 50 else 3

            # 1) 第一關直接命中（原圖，完全不觸發第二關）
            t_s1_hit = []
            for _ in range(runs):
                t0 = time.perf_counter()
                r = fp.match_suspicious_file(q_orig_path, "q_orig.jpg", bank, enable_stage2_orb=True)
                t_s1_hit.append((time.perf_counter() - t0) * 1000)
                assert r["any_match"] and r["comparisons"][0]["match_source"] == "full"

            # 2) 關閉第二關：無關照片（純第一關含 ±12° 轉正）
            t_s1_only_miss = []
            for _ in range(runs):
                t0 = time.perf_counter()
                r = fp.match_suspicious_file(q_unrel_path, "q_unrel.jpg", bank, enable_stage2_orb=False)
                t_s1_only_miss.append((time.perf_counter() - t0) * 1000)
                assert not r["any_match"]

            # 3) 開啟第二關：翻拍透視由第二關救回（完整第一關＋第二關）
            t_s2_hit_e2e = []
            for _ in range(runs):
                t0 = time.perf_counter()
                r = fp.match_suspicious_file(q_recap_path, "q_recap.jpg", bank_worst, enable_stage2_orb=True)
                t_s2_hit_e2e.append((time.perf_counter() - t0) * 1000)
                assert r["any_match"] and r["comparisons"][0]["match_source"] == "stage2_orb"

            # 4) 開啟第二關：無關照片全掃（完整第一關＋第二關最差情況）
            t_s2_miss_e2e = []
            for _ in range(runs):
                t0 = time.perf_counter()
                r = fp.match_suspicious_file(q_unrel_path, "q_unrel.jpg", bank, enable_stage2_orb=True)
                t_s2_miss_e2e.append((time.perf_counter() - t0) * 1000)
                assert not r["any_match"]

            # 5) 純第二關 ORB（不含第一關 PDQ 與旋轉）
            t_s2_only = []
            dummy_pairs = [(i, e, {"matched": False}) for i, e in enumerate(bank)]
            for _ in range(runs):
                t0 = time.perf_counter()
                fp._match_images_with_stage2_orb(rgb_unrel, dummy_pairs, min_inliers=24)
                t_s2_only.append((time.perf_counter() - t0) * 1000)

            rec = {
                "runs": runs,
                "stage1_hit_ms_median": round(statistics.median(t_s1_hit), 1),
                "stage1_only_miss_ms_median": round(statistics.median(t_s1_only_miss), 1),
                "stage2_only_orb_ms_median": round(statistics.median(t_s2_only), 1),
                "full_e2e_stage2_hit_ms_median": round(statistics.median(t_s2_hit_e2e), 1),
                "full_e2e_miss_ms_median": round(statistics.median(t_s2_miss_e2e), 1),
            }
            bench["bank_sizes"][str(size)] = rec
            print(
                f"  -> 清單 {size:3d} 張 | 第一關命中={rec['stage1_hit_ms_median']:6.1f} ms "
                f"| 純第一關未中={rec['stage1_only_miss_ms_median']:6.1f} ms "
                f"| 純第二關 ORB={rec['stage2_only_orb_ms_median']:6.1f} ms "
                f"| 整合後第二關救回={rec['full_e2e_stage2_hit_ms_median']:6.1f} ms "
                f"| 整合後無關全掃={rec['full_e2e_miss_ms_median']:6.1f} ms"
            )
    return bench


def main() -> None:
    workers = max(1, min(6, (os.cpu_count() or 4) - 1))
    print(f"階段二整合後完整驗證（門檻 = {fp.DEFAULT_STAGE2_ORB_MIN_INLIERS}，workers = {workers}）")
    t0 = time.perf_counter()
    before_after = run_before_after_comparison(workers)
    neg_check = run_integrated_negative_check(workers, n_ff=300, n_lfw=200, n_syn=100)
    latency = run_latency_benchmark()
    total_s = round(time.perf_counter() - t0, 2)

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage2_threshold": fp.DEFAULT_STAGE2_ORB_MIN_INLIERS,
        "before_after": before_after,
        "integrated_negative_check": neg_check,
        "latency_benchmark": latency,
        "total_elapsed_sec": total_s,
    }
    out_path = OUT_DIR / "phase2_integrated_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n階段二完整驗證結果已寫入：{out_path}（總耗時 {total_s}s）")
    assert neg_check["fp_images"] == 0, f"整合後負樣本出現誤認：{neg_check['fp_details']}"


if __name__ == "__main__":
    main()
