"""使用現行產品第一關（face_check_app/fingerprint.py，不修改產品碼）篩選出「第一關認不出來」的困難案例。

必須使用產品環境執行：
    face_check_app/.venv/bin/python scripts/sscd_eval/run_stage1.py --run-dir results/sscd_eval/samples/<run_id>
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "face_check_app"
sys.path.insert(0, str(APP_DIR))

import fingerprint as fp  # noqa: E402

_WORKER_BANK: list[dict[str, Any]] = []
_WORKER_ID2BASE: dict[str, str] = {}
_WORKER_RUN_DIR: Path = Path(".")


def _init_worker(bank: list[dict[str, Any]], id2base: dict[str, str], run_dir_str: str) -> None:
    global _WORKER_BANK, _WORKER_ID2BASE, _WORKER_RUN_DIR
    _WORKER_BANK = bank
    _WORKER_ID2BASE = id2base
    _WORKER_RUN_DIR = Path(run_dir_str)


def _eval_query_item(item: dict[str, Any]) -> dict[str, Any]:
    path = _WORKER_RUN_DIR / item["path"]
    t0 = time.perf_counter()
    res = fp.match_suspicious_file(
        path,
        path.name,
        _WORKER_BANK,
        allow_small_rotation=True,
        max_rotation_angle=12,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    hits = [
        {
            "base_id": _WORKER_ID2BASE[c["entry_id"]],
            "min_distance": c["min_distance"],
            "match_source": c.get("match_source"),
            "rotation_matched": bool(c.get("rotation_matched", False)),
            "estimated_tilt_deg": c.get("estimated_tilt_deg"),
        }
        for c in res["comparisons"]
        if c["matched"]
    ]
    base_id = item.get("base_id")
    hit_correct = any(h["base_id"] == base_id for h in hits) if base_id else False
    wrong_hits = [h for h in hits if h["base_id"] != base_id]
    min_any_dist = min(
        (c["min_distance"] for c in res["comparisons"] if c["min_distance"] is not None),
        default=None,
    )
    return {
        "id": item["id"],
        "base_id": base_id,
        "transform": item.get("transform"),
        "group": item.get("group"),
        "hit_correct": hit_correct,
        "wrong_hit_count": len(wrong_hits),
        "wrong_hits": wrong_hits,
        "hits": hits,
        "min_any_distance": min_any_dist,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="build_dataset.py 產出的 samples/<run_id> 資料夾")
    parser.add_argument("--out", default=None, help="輸出 JSON 路徑（預設寫在 <run-dir>/stage1_results.json）")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    out_path = Path(args.out).resolve() if args.out else (run_dir / "stage1_results.json")

    print(f"[Stage1] 建立 {len(manifest['bases'])} 張已知正樣本指紋庫（現行 PDQ 多尺度＋去邊框）...")
    t_bank0 = time.perf_counter()
    bank: list[dict[str, Any]] = []
    id2base: dict[str, str] = {}
    for b in manifest["bases"]:
        p = run_dir / b["path"]
        entry = fp.build_fingerprint_entry(p, p.name)
        bank.append(entry)
        id2base[entry["id"]] = b["id"]
    bank_s = time.perf_counter() - t_bank0
    print(f"[Stage1] 建庫完成：{bank_s:.2f}s")

    print(f"[Stage1] 跑 {len(manifest['queries'])} 張變形正樣本（workers={args.workers}）...")
    t_pos0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(bank, id2base, str(run_dir)),
    ) as ex:
        pos_results = list(ex.map(_eval_query_item, manifest["queries"], chunksize=8))
    pos_s = time.perf_counter() - t_pos0

    pos_hits = sum(1 for r in pos_results if r["hit_correct"])
    pos_misses = len(pos_results) - pos_hits
    pos_wrong = sum(r["wrong_hit_count"] for r in pos_results)
    print(f"[Stage1] 正樣本完成（{pos_s:.1f}s）：命中 {pos_hits}/{len(pos_results)}，漏掉（困難案例）{pos_misses}/{len(pos_results)}，誤配庫內別張 {pos_wrong} 次")

    print(f"[Stage1] 跑 {len(manifest['negatives'])} 張困難負樣本對 50 張正樣本庫（{len(manifest['negatives']) * len(bank)} 組配對）...")
    t_neg0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(bank, id2base, str(run_dir)),
    ) as ex:
        neg_results = list(ex.map(_eval_query_item, manifest["negatives"], chunksize=8))
    neg_s = time.perf_counter() - t_neg0
    neg_fp = sum(r["wrong_hit_count"] for r in neg_results)
    neg_fp_imgs = sum(1 for r in neg_results if r["wrong_hit_count"] > 0)
    print(f"[Stage1] 負樣本完成（{neg_s:.1f}s）：誤判圖片 {neg_fp_imgs}/{len(neg_results)}，誤判配對 {neg_fp}/{len(neg_results) * len(bank)}")

    # 依變形類型彙整
    by_transform: dict[str, dict[str, int]] = {}
    for spec in manifest["transform_specs"]:
        by_transform[spec["name"]] = {"total": 0, "hit": 0, "miss": 0, "wrong_hits": 0}
    for r in pos_results:
        st = by_transform[r["transform"]]
        st["total"] += 1
        if r["hit_correct"]:
            st["hit"] += 1
        else:
            st["miss"] += 1
        st["wrong_hits"] += r["wrong_hit_count"]

    print("\n--- 第一關各變形命中與漏接統計 ---")
    for name, st in by_transform.items():
        print(f"  {name:26s}: 命中 {st['hit']:2d}/{st['total']:2d} ({100*st['hit']/st['total']:5.1f}%), 漏接 {st['miss']:2d}")

    payload = {
        "run_id": manifest["run_id"],
        "bank_build_s": round(bank_s, 3),
        "positive_eval_s": round(pos_s, 3),
        "negative_eval_s": round(neg_s, 3),
        "summary": {
            "total_positive_queries": len(pos_results),
            "stage1_hit": pos_hits,
            "stage1_miss": pos_misses,
            "stage1_hit_rate": round(pos_hits / len(pos_results), 4),
            "positive_wrong_hits": pos_wrong,
            "negative_images": len(neg_results),
            "negative_pairs_vs_bank": len(neg_results) * len(bank),
            "negative_fp_images": neg_fp_imgs,
            "negative_fp_pairs": neg_fp,
        },
        "by_transform": by_transform,
        "positive_results": pos_results,
        "negative_results": neg_results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Stage1] 結果已寫入：{out_path}")


if __name__ == "__main__":
    main()
