#!/usr/bin/env python
"""人臉流程誤判評估（第一輪）：一個指令重跑全部。

用法（在專案根目錄）：
    face_check_app/.venv/bin/python -I scripts/err_eval/run.py            # 全部：補特徵快取 → 算指標 → 寫報告
    face_check_app/.venv/bin/python -I scripts/err_eval/run.py --stage dfdc --shard 0/3   # 只跑某階段（長時間批次用 nohup）
    face_check_app/.venv/bin/python -I scripts/err_eval/run.py --metrics-only            # 只用現有快取算指標

輸出：results/err_eval/metrics.json、results/err_eval/README.md。
不改產品程式與門檻；只讀公開資料集與專案既有評估產物；不讀本人照片；不連雲端。
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
OUT = ROOT / "results" / "err_eval"

import extract as ex  # noqa: E402
import manifest as mf  # noqa: E402


def stage_lfw(lists):
    keys = lists["lfw_keys"]
    ex.run_image_stage("lfw", keys, lambda k: (mf.LFW_DIR / k).read_bytes(), want_central=True)


def stage_fairface(lists):
    keys = lists["fairface_asian"]
    zf = zipfile.ZipFile(mf.FF_ZIP)
    ex.run_image_stage("fairface_asian", keys, lambda k: zf.read(k), want_central=True)


def stage_coco(lists):
    keys = lists["coco_nonperson_sample"]
    zf = zipfile.ZipFile(mf.COCO_ZIP)
    ex.run_image_stage("coco_nonperson", keys, lambda k: zf.read(k), want_central=False)


def stage_dfdc(lists, shard, nshard):
    ex.run_dfdc(mf.DFDC_ZIP, lists["dfdc_videos"], set(lists["dfdc_360_subset"]), shard, nshard)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "lfw", "fairface", "coco", "dfdc"], default="all")
    ap.add_argument("--shard", default="0/1", help="DFDC 分片 i/n，用來開多個背景程序")
    ap.add_argument("--metrics-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    man = mf.load_or_create(OUT)
    lists = man["lists"]
    si, sn = (int(x) for x in args.shard.split("/"))

    if not args.metrics_only:
        if args.stage in ("all", "lfw"):
            stage_lfw(lists)
        if args.stage in ("all", "fairface"):
            stage_fairface(lists)
        if args.stage in ("all", "coco"):
            stage_coco(lists)
        if args.stage in ("all", "dfdc"):
            stage_dfdc(lists, si, sn)
        if args.stage != "all":
            return
    import metrics as mt  # 延後匯入：只在算指標時需要

    mt.compute_and_write(man, OUT, ROOT)


if __name__ == "__main__":
    main()
