#!/usr/bin/env python3
"""以既有快取評估「待人工複核」。在專案根目錄執行：

    face_check_app/.venv/bin/python -I scripts/err_eval/three_way.py

使用 err_eval 固定清單的 LFW 替身樣板與 DFDC 特徵快取（720p、360p 縮放
子集）。輸出為單一樣板比對一支無關影片的平均工作量，單位為每百支影片。
一條軌跡可能在產品中分成多段，這裡計的是軌跡數。

v5 未將換臉片分數寫出。如鑑識另有分數快取，加 --swap-scores PATH：
JSON 為 {換臉器: {v5 畫質鍵: v5 該組 runs 清單}}。每個 run 須有 scenario
（V01-S01 等代號）與 primary_tracks（若無合格軌跡則為 []）。舊格式可提供
video 與 source_id。每條軌跡須有 length，
以及 frame_scores.X 或 scores.frac_k01.X（第 ceil(幀數/10) 大的分數）。
只需要 ArcFace X 與換臉主角的軌跡，不需提供特徵、影格或配角分數。
可在離線 v5 的 run_swaps_and_track_eval 回傳後，從記憶體擷取上述欄位。

只寫 results/err_eval/three_way.json，內容限彙總數字，省略未量測的換臉項目。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 支援 python -I
from extract import CACHE, ROOT
from manifest import N_DFDC_360, N_STANDIN, SEED, sha
from metrics import MIN_TRACK, THR, VOTE, build_templates
from swap_scores import SOURCES, TARGETS, scenario_codes


LOWERS = (0.18, 0.20, 0.22, 0.24)
SWAPPERS = ("A", "B")
QUALITIES = {"clean_720": "720p", "crf28_480": "480p", "crf35_360": "360p"}
OUT = ROOT / "results" / "err_eval"


class InputMismatch(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InputMismatch(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_lists(out):
    """核對既有清單，分析時不必讀原始資料集，也不會重建清單。"""
    manifest = read_json(out / "manifest.json")
    lists = read_json(out / "manifest_lists.json")
    require(manifest["seed"] == SEED, "固定測試集的種子不符")
    require(set(lists) == set(manifest["counts"]) == set(manifest["list_sha256"]),
            "固定測試集的清單欄位不符")
    for name, values in lists.items():
        if isinstance(values, dict):
            items = [f"{key}:{','.join(value)}" for key, value in sorted(values.items())]
        else:
            items = [str(value) for value in values]
        require(len(values) == manifest["counts"][name] and sha(items) == manifest["list_sha256"][name],
                "固定測試集的清單數量或雜湊不符")
    videos, subset = lists["dfdc_videos"], lists["dfdc_360_subset"]
    require(len({Path(video).stem for video in videos}) == len(videos)
            and len(subset) == len(set(subset)) == N_DFDC_360 and set(subset) <= set(videos),
            "固定 DFDC 測試集或 360p 子集不符")
    require(len(lists["standins"]) == len(set(lists["standins"])) == N_STANDIN
            and set(lists["standin_templates"]) == set(lists["standins"])
            and len(lists["lfw_keys"]) == len(set(lists["lfw_keys"])),
            "固定 LFW 樣板清單不符")
    return lists


def load_templates(cache, lists):
    with np.load(cache / "lfw.npz", allow_pickle=False) as data:
        emb = data["emb"].astype(np.float32)
        central = data["central_global"]
    require(emb.ndim == 2 and emb.shape[1] == 512
            and central.shape == (len(lists["lfw_keys"]),)
            and central.dtype.kind in "iu" and np.all((central >= -1) & (central < len(emb))),
            "LFW 特徵快取與固定清單不符")
    templates, *_ = build_templates({"emb": emb, "central_global": central}, lists)
    require(templates.shape == (N_STANDIN, 512) and np.isfinite(templates).all(),
            "無法由快取建立所有固定 LFW 樣板")
    return templates


def vote_score(scores):
    """至少 ceil(10% × 幀數) 幀過門檻，等價於比較這個分數。"""
    index = len(scores) - math.ceil(VOTE * len(scores) - 1e-12)
    return np.partition(scores, index, axis=0)[index]


def track_scores(path, templates):
    with np.load(path, allow_pickle=False) as data:
        emb = data["emb"].astype(np.float32)
        tid = data["tid"]
        pos = data["pos"]
        n_frames = int(data["n_frames"])
    require(emb.shape == (len(tid), 512) and tid.ndim == 1 and tid.dtype.kind in "iu"
            and pos.shape == tid.shape and pos.dtype.kind in "iu"
            and n_frames > 0 and np.all((pos >= 0) & (pos < n_frames))
            and np.isfinite(emb).all(), "DFDC 軌跡快取格式不符")
    for track_id, count in zip(*np.unique(tid, return_counts=True)):
        if count >= MIN_TRACK:
            mask = tid == track_id
            require(len(np.unique(pos[mask])) == count, "DFDC 同一軌跡的幀序號重複")
            yield vote_score(emb[mask] @ templates.T).astype(np.float64)


def negative_summary(cache, videos, quality, templates):
    paths = {cache / "dfdc" / f"{Path(video).stem}_{quality}.npz" for video in videos}
    found = set((cache / "dfdc").glob(f"*_{quality}.npz"))
    require(paths == found, f"DFDC {quality}p 快取與固定清單不符（缺 {len(paths - found)}，多 {len(found - paths)}）")
    n_tracks = 0
    track_review_count = np.zeros(len(LOWERS), dtype=np.int64)
    video_review_count = np.zeros(len(LOWERS), dtype=np.int64)
    video_with_review_track_count = np.zeros(len(LOWERS), dtype=np.int64)
    video_hit_count = 0
    lower_bounds = np.asarray(LOWERS)[:, None]
    for path in sorted(paths):
        best = np.full(len(templates), -np.inf, dtype=np.float64)
        video_has_review_track = np.zeros((len(LOWERS), len(templates)), dtype=bool)
        for scores in track_scores(path, templates):
            n_tracks += 1
            best = np.maximum(best, scores)
            review = (lower_bounds <= scores) & (scores < THR)
            track_review_count += review.sum(axis=1)
            video_has_review_track |= review
        video_hit_count += int((best >= THR).sum())
        video_review_count += ((lower_bounds <= best) & (best < THR)).sum(axis=1)
        video_with_review_track_count += video_has_review_track.sum(axis=1)
    trials = len(videos) * len(templates)  # 含沒有合格軌跡的影片
    return {
        "videos": len(videos),
        "tracks": n_tracks,
        "standin_templates": len(templates),
        "baseline_hit_video_template_pairs": video_hit_count,
        "by_lower_threshold": {
            f"{lower:.2f}": {
                "review_track_template_pairs": int(tracks),
                "review_only_video_template_pairs": int(review_only),
                "videos_with_review_track_template_pairs": int(with_review_track),
                "review_tracks_per_100_videos": 100 * int(tracks) / trials,
                "review_only_videos_per_100_videos": 100 * int(review_only) / trials,
                "videos_with_review_tracks_per_100_videos": 100 * int(with_review_track) / trials,
            }
            for lower, tracks, review_only, with_review_track in
            zip(LOWERS, track_review_count, video_review_count, video_with_review_track_count)
        },
    }


def swap_track_score(track):
    length = track["length"]
    require(type(length) is int and length >= MIN_TRACK, "換臉軌跡長度不符")
    if track.get("frame_scores") is not None:
        scores = np.asarray(track["frame_scores"]["X"], dtype=np.float64)
        require(scores.shape == (length,) and np.isfinite(scores).all()
                and np.all(np.abs(scores) <= 1.000001), "換臉逐幀分數格式不符")
        return float(vote_score(scores))
    score = float(track["scores"]["frac_k01"]["X"])
    require(math.isfinite(score) and abs(score) <= 1.000001, "換臉投票等價分數格式不符")
    return score


def swap_summary(data):
    codes = scenario_codes(TARGETS, SOURCES)
    expected = set(codes.values())
    require(set(data) == set(SWAPPERS), "固定換臉器不符")
    summary = {}
    for swapper in SWAPPERS:
        require(set(data[swapper]) == set(QUALITIES), "固定換臉畫質不符")
        summary[swapper] = {}
        for quality, label in QUALITIES.items():
            runs = data[swapper][quality]
            keys = {run["scenario"] if "scenario" in run else codes.get((run["video"], run["source_id"]))
                    for run in runs}
            require(keys == expected and len(runs) == len(expected), "固定換臉情境組合不符")
            best = [
                max((swap_track_score(track) for track in run["primary_tracks"]), default=-math.inf)
                for run in runs
            ]
            hits = sum(score >= THR for score in best)
            summary[swapper][label] = {
                "videos": len(best),
                "baseline_hits": hits,
                "baseline_misses": len(best) - hits,
                "rescued_to_review_by_lower_threshold": {
                    f"{lower:.2f}": sum(lower <= score < THR for score in best) for lower in LOWERS
                },
            }
    return summary


def write_aggregate(out, result):
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            tmp.write(output)
            tmp.close()
            path.replace(out / "three_way.json")
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--swap-scores", type=Path, help="鑑識提供的固定 v5 換臉分數快取")
    args = parser.parse_args()
    try:
        lists = fixed_lists(OUT)
        result = {"hit_threshold": THR, "vote_ratio": VOTE, "min_track_frames": MIN_TRACK}
        if args.swap_scores is not None:
            result["swap_v5"] = swap_summary(read_json(args.swap_scores))
        templates = load_templates(CACHE, lists)
        result["dfdc_lfw_standin"] = {
            "720p": negative_summary(CACHE, lists["dfdc_videos"], 720, templates),
            "360p": negative_summary(CACHE, lists["dfdc_360_subset"], 360, templates),
        }
        write_aggregate(OUT, result)
    except FileNotFoundError:
        parser.exit(1, "中止：找不到固定清單或必要快取。\n")
    except InputMismatch as error:
        parser.exit(1, f"中止：{error}。\n")
    except (KeyError, TypeError, ValueError, OSError, AttributeError, IndexError, BadZipFile, EOFError):
        parser.exit(1, "中止：固定清單、快取或輸出格式無效。\n")
    if args.swap_scores is None:
        print("換臉 v5 分數未提供，報表僅含 DFDC 替身樣板複核量。", file=sys.stderr)


if __name__ == "__main__":
    main()
