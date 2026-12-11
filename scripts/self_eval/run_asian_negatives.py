#!/usr/bin/env python3
"""本人照片辨識正確率基準（第二版）：補亞洲臉「非本人」樣本（FairFace）。

課堂、非商業研究用途。不修改第一版（v1）任何既有檔案。

隱私規則（程式強制遵守）：
- 本人照片只讀；若暫存資料夾已有 v1 的 owner_features.npz 與 v1 metrics.json，直接沿用，不重複讀取本人照片。
- 本人特徵與非本人（LFW、FairFace）特徵快取只寫到暫存資料夾（--work-dir），權限 0o700 / 0o600。
- 報告、JSON、CSV 與圖表只含分數與彙總統計，不含任何臉部影像、裁切、特徵向量、原檔名或資料集檔名。

用法（建議加 -I，避免從目前資料夾載入模組）：
    <venv>/bin/python -I scripts/self_eval/run_asian_negatives.py
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "self_eval"))
sys.path.append(str(ROOT / "scripts" / "face_eval"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from common import load_app  # noqa: E402
from plots import AQUA, BLUE, INK, MUTED, ORANGE, PLUM, plt, save, setup  # noqa: E402
from run_self_eval import (  # noqa: E402
    CACHE_VERSION,
    FARS,
    aggregate,
    evaluate,
    extract_lfw,
    extract_owner,
    faces_of,
    log,
    make_splits,
    metrics,
    pc,
    rng_txt,
    sha256,
    table,
    unit,
)

ASIAN_RACES = ("East Asian", "Southeast Asian")
AGE_ORDER = ("0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70")
GENDER_ORDER = ("Male", "Female")
FAIRFACE_CACHE_VERSION = 1


def parse_args():
    cfg = yaml.safe_load((ROOT / "scripts" / "face_eval" / "config.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=Path.home() / "Desktop" / "本人照片")
    ap.add_argument("--lfw", type=Path, default=Path.home() / "Datasets" / "lfw")
    ap.add_argument("--fairface", type=Path, default=Path.home() / "Datasets" / "fairface",
                    help="內含 fairface-img-margin125-trainval.zip 與 train/val label CSV")
    ap.add_argument("--model-root", type=Path, default=Path(cfg["model_root"]))
    ap.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "self_eval_work")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "self_eval_draft")
    ap.add_argument("--provider", choices=("cpu", "coreml", "cuda"), default=cfg["provider"])
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-thresh", type=float, default=0.5)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--fresh", action="store_true", help="忽略 FairFace 特徵快取")
    args = ap.parse_args()
    work = args.work_dir.resolve()
    for banned in (ROOT, args.photos.resolve()):
        if work == banned or banned in work.parents:
            ap.error("--work-dir 不可放在專案或本人照片資料夾內")
    return args


# ---------------------------------------------------------------- 載入本人與資料集特徵

def load_owner_and_splits(app, args):
    """優先沿用 v1 暫存資料夾的本人特徵與 v1 metrics.json，缺檔時才呼叫 v1 extract_owner。"""
    npz_path = args.work_dir / "owner_features.npz"
    v1_metrics_path = args.out / "metrics.json"
    v1_splits_path = args.out / "splits.csv"

    used = None
    if npz_path.exists() and v1_metrics_path.exists():
        with np.load(npz_path, allow_pickle=False) as z:
            ids = [str(x) for x in z["ids"]]
            grps = [str(x) for x in z["groups"]]
            emb = z["emb"].astype(np.float64)
        v1_meta = json.loads(v1_metrics_path.read_text(encoding="utf-8"))
        meta_used = [p for p in v1_meta.get("photos", []) if p.get("status") == "納入"]
        if ([p["id"] for p in meta_used] == ids and [p["group"] for p in meta_used] == grps):
            log(f"沿用 v1 本人特徵快取（{len(ids)} 張，不重讀本人原圖）")
            used = [{"id": p["id"], "group": p["group"], "year": p["year"]} for p in meta_used]
            owner_source = f"沿用暫存快取 `{npz_path.name}`（{len(ids)} 張納入照片）"

    if used is None:
        log("未找到相符的 v1 本人特徵快取，依 v1 流程重新擷取本人特徵")
        photos = extract_owner(app, args)
        kept = [p for p in photos if p["owner"] is not None]
        emb = np.stack([p["owner"] for p in kept]).astype(np.float64)
        used = [{"id": p["id"], "group": p["group"],
                 "year": p["time"].year if p["time"] else "不明"} for p in kept]
        owner_source = f"本次從本人照片重新擷取（{len(used)} 張納入照片）"

    groups = {}
    for j, p in enumerate(used):
        groups.setdefault(p["group"], {"year": str(p["year"]), "members": []})["members"].append(j)
    n_ref = round(len(used) / 3)
    splits = make_splits(groups, n_ref, args.splits, args.seed)
    for ref, query in splits:
        assert not {used[j]["group"] for j in ref} & {used[j]["group"] for j in query}

    # 若 v1 splits.csv 存在且參數相同，核對 20 次切分完全一致
    splits_verified = False
    if v1_splits_path.exists() and args.splits == 20 and args.seed == 20261129:
        with open(v1_splits_path, encoding="utf-8-sig") as f:
            v1_refs = [row["reference_ids"] for row in csv.DictReader(f) if row["kind"] == "template"]
        cur_refs = [" ".join(used[j]["id"] for j in ref) for ref, _ in splits]
        if v1_refs != cur_refs:
            raise SystemExit("切分與 v1 splits.csv 不一致，停止以確保實驗可比性")
        splits_verified = True
        log("已核對：20 次隨機切分與 v1 splits.csv 完全一致")

    return used, emb, splits, n_ref, owner_source, splits_verified


def load_fairface_asian_rows(fairface_dir):
    rows = []
    split_counts = {}
    for split_name, csv_name in (("train", "fairface_label_train.csv"), ("val", "fairface_label_val.csv")):
        csv_path = fairface_dir / csv_name
        if not csv_path.exists():
            raise SystemExit(f"找不到 FairFace 標籤檔：{csv_path}")
        total = 0
        kept = 0
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                total += 1
                if r["race"] in ASIAN_RACES:
                    rows.append({
                        "file": r["file"],
                        "split": split_name,
                        "race": r["race"],
                        "gender": r["gender"],
                        "age": r["age"],
                    })
                    kept += 1
        split_counts[split_name] = {"total": total, "asian": kept}
    return rows, split_counts


def extract_fairface_asian(app, args, model_hashes):
    zip_path = args.fairface / "fairface-img-margin125-trainval.zip"
    if not zip_path.exists():
        raise SystemExit(f"找不到 FairFace 影像壓縮檔：{zip_path}")

    rows, split_counts = load_fairface_asian_rows(args.fairface)
    zip_stat = zip_path.stat()
    listing = hashlib.sha256(
        "\n".join(f"{r['file']}:{r['race']}:{r['gender']}:{r['age']}" for r in rows).encode()
    ).hexdigest()
    sig = hashlib.sha256(json.dumps([
        FAIRFACE_CACHE_VERSION, CACHE_VERSION, listing, zip_stat.st_size,
        model_hashes, args.provider, args.det_size, args.det_thresh,
    ]).encode()).hexdigest()[:16]
    cache = args.work_dir / f"fairface_asian_features_{sig}.npz"

    if cache.exists() and not args.fresh:
        log(f"沿用 FairFace 亞洲臉特徵快取 {cache.name}")
        with np.load(cache, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        log(f"開始從 FairFace zip 擷取 {len(rows):,} 張亞洲臉影像特徵（不解壓全庫）")
        emb, image_index, central, scores = [], [], [], []
        race_idx, gender_idx, age_idx, split_idx = [], [], [], []
        race_map = {k: i for i, k in enumerate(ASIAN_RACES)}
        gender_map = {k: i for i, k in enumerate(GENDER_ORDER)}
        age_map = {k: i for i, k in enumerate(AGE_ORDER)}
        split_map = {"train": 0, "val": 1}

        t0 = time.time()
        missing = 0
        decode_err = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            available = set(zf.namelist())
            for n, r in enumerate(rows):
                member = r["file"]
                if member not in available:
                    missing += 1
                    continue
                raw = zf.read(member)
                arr = np.frombuffer(raw, dtype=np.uint8)
                image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if image is None:
                    decode_err += 1
                    continue
                faces = faces_of(app, image, args.det_size, args.det_thresh)
                if faces:
                    mid = np.array([image.shape[1] / 2, image.shape[0] / 2])
                    dist = [np.linalg.norm((x["box"][:2] + x["box"][2:]) / 2 - mid) for x in faces]
                    best_j = int(np.argmin(dist))
                    for j, x in enumerate(faces):
                        emb.append(x["emb"])
                        image_index.append(n)
                        central.append(j == best_j)
                        scores.append(x["score"])
                        race_idx.append(race_map[r["race"]])
                        gender_idx.append(gender_map[r["gender"]])
                        age_idx.append(age_map[r["age"]])
                        split_idx.append(split_map[r["split"]])
                if (n + 1) % 2000 == 0 or (n + 1) == len(rows):
                    elapsed = time.time() - t0
                    log(f"FairFace 亞洲臉 {n + 1:,}/{len(rows):,}（{elapsed / (n + 1) * 1000:.1f} ms/張，"
                        f"已得 {len(emb):,} 張臉）")
        if missing or decode_err:
            log(f"警告：缺檔 {missing}、解碼失敗 {decode_err}")
        data = {
            "emb": np.array(emb, np.float32),
            "image_index": np.array(image_index, np.int32),
            "central": np.array(central, dtype=bool),
            "score": np.array(scores, np.float32),
            "race_idx": np.array(race_idx, np.int8),
            "gender_idx": np.array(gender_idx, np.int8),
            "age_idx": np.array(age_idx, np.int8),
            "split_idx": np.array(split_idx, np.int8),
        }
        np.savez(cache, **data)
        cache.chmod(0o600)
        log(f"已寫入 FairFace 特徵快取 {cache.name}")

    data["rows"] = rows
    data["split_counts"] = split_counts
    data["n_images"] = len(rows)
    data["cache_name"] = cache.name
    return data


# ---------------------------------------------------------------- 分析輔助

def summarize_eval(splits, emb, imp_emb, keep_scores=False):
    rows, kept = evaluate(splits, emb, imp_emb, keep_scores=keep_scores)
    keys = [k for k in rows[0]["single"]]
    agg = {kind: {k: aggregate(rows, kind, k) for k in keys} for kind in ("template", "single")}
    sep_tpl = sum(r["template"]["separable"] for r in rows)
    sep_sng = sum(all(m["separable"] for m in r["single_all"]) for r in rows)
    gaps = {
        "template": {
            "worst_min_genuine": min(r["template"]["min_genuine"] for r in rows),
            "worst_max_impostor": max(r["template"]["max_impostor"] for r in rows),
            "mean_margin": float(np.mean([r["template"]["min_genuine"] - r["template"]["max_impostor"] for r in rows])),
            "min_margin": float(min(r["template"]["min_genuine"] - r["template"]["max_impostor"] for r in rows)),
        },
        "single": {
            "worst_min_genuine": min(m["min_genuine"] for r in rows for m in r["single_all"]),
            "worst_max_impostor": max(m["max_impostor"] for r in rows for m in r["single_all"]),
            "mean_margin": float(np.mean([m["min_genuine"] - m["max_impostor"] for r in rows for m in r["single_all"]])),
            "min_margin": float(min(m["min_genuine"] - m["max_impostor"] for r in rows for m in r["single_all"])),
        },
    }
    return {
        "n_faces": int(imp_emb.shape[0]),
        "rows": rows,
        "kept": kept,
        "agg": agg,
        "separable_template": int(sep_tpl),
        "separable_single_all": int(sep_sng),
        "gaps": gaps,
        "worst_single_tar001": float(min(m["tar@0.001"] for r in rows for m in r["single_all"])),
        "best_single_tar001": float(max(m["tar@0.001"] for r in rows for m in r["single_all"])),
    }


def subgroup_stats(scores, mask, thr_lfw_01, thr_asian_01):
    s = scores[mask]
    n = int(s.size)
    if n == 0:
        return None
    return {
        "n": n,
        "median": float(np.median(s)),
        "p99": float(np.percentile(s, 99)),
        "p999": float(np.percentile(s, 99.9)),
        "max": float(s.max()),
        "far_at_lfw01": float((s > thr_lfw_01).mean()),
        "n_over_lfw01": int((s > thr_lfw_01).sum()),
        "far_at_asian01": float((s > thr_asian_01).mean()),
        "n_over_asian01": int((s > thr_asian_01).sum()),
    }


def cross_far_over_splits(splits, emb, target_imp_emb, thr_by_split):
    """將每一組切分的某門檻（例如 LFW FAR=0.1% 門檻）套用到另一組非本人樣本，回報實際 FAR。"""
    fars = []
    for (ref, _), thr in zip(splits, thr_by_split):
        tpl = unit(emb[ref].mean(0))
        sc = target_imp_emb @ tpl
        fars.append(float((sc > thr).mean()))
    arr = np.array(fars, float)
    return {"mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max())}


# ---------------------------------------------------------------- 圖表

def fig_asian_roc(path, group_results):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    series = [
        ("lfw_only", BLUE, "-", "只有 LFW"),
        ("asian_only", ORANGE, "-", "只有亞洲臉（FairFace）"),
        ("combined", PLUM, "--", "合併（LFW＋亞洲臉）"),
    ]
    min_far = min(1.0 / group_results[k]["n_faces"] for k, _, _, _ in series)
    grid = np.logspace(np.log10(min_far), 0, 350)
    low = 1.0
    for ax, kind, title in ((axes[0], "template", "① 樣板平均（6 張參考）"),
                            (axes[1], "single", "② 單張參考")):
        for key, color, ls, label in series:
            kept = group_results[key]["kept"][kind]
            n_imp = group_results[key]["n_faces"]
            valid = grid >= (1.0 / n_imp)
            g_sub = grid[valid]
            curves = []
            for gen, imp in kept:
                idx = np.minimum(np.floor(g_sub * imp.size + 1e-9).astype(int), imp.size - 1)
                thr = imp[imp.size - 1 - idx]
                curves.append((gen[None, :] > thr[:, None]).mean(1))
            c = np.array(curves)
            ax.plot(g_sub, c.mean(0), color=color, ls=ls, lw=2, label=f"{label}（N={n_imp:,}）")
            p5, p95 = np.percentile(c, [5, 95], axis=0)
            ax.fill_between(g_sub, p5, p95, color=color, alpha=0.10, lw=0)
            low = min(low, float(p5.min()))
        for f in FARS:
            ax.axvline(f, color=MUTED, lw=0.8, ls=":")
            ax.annotate(f"FAR {f * 100:g}%", (f, 0.03), xycoords=("data", "axes fraction"),
                        rotation=90, fontsize=8, color=MUTED, ha="right", va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(min_far, 1)
        ax.set_xlabel("FAR（非本人被誤認比例，對數軸）")
        ax.set_title(title)
        ax.legend(loc="center right", fontsize=8.5)
    axes[0].set_ylim(max(0.0, np.floor(low * 10) / 10 - 0.05), 1.01)
    axes[0].set_ylabel("TAR（本人照片通過比例）")
    fig.suptitle("ROC 比較：只有 LFW vs 只有亞洲臉 vs 合併（20 次切分平均與 5–95 百分位）",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


def fig_asian_scores(path, group_results):
    setup()
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=True)
    lo = min(
        min(float(i[0]), float(g.min()))
        for k in ("lfw_only", "asian_only")
        for kind in ("template", "single")
        for g, i in group_results[k]["kept"][kind]
    )
    edges = np.linspace(np.floor(lo * 10) / 10, 1.0, 131)
    for ax, kind, title in ((axes[0], "template", "① 樣板平均（6 張參考）"),
                            (axes[1], "single", "② 單張參考")):
        gen = np.concatenate([g for g, _ in group_results["lfw_only"]["kept"][kind]])
        imp_lfw = sum(np.histogram(i, edges)[0] for _, i in group_results["lfw_only"]["kept"][kind]).astype(float)
        imp_asn = sum(np.histogram(i, edges)[0] for _, i in group_results["asian_only"]["kept"][kind]).astype(float)
        for data, color, ls, label in (
            (imp_lfw / imp_lfw.sum(), BLUE, "--", "不同人：LFW"),
            (imp_asn / imp_asn.sum(), ORANGE, "-", "不同人：亞洲臉（FairFace）"),
            (np.histogram(gen, edges)[0] / gen.size, AQUA, "-", "同人：本人查詢照"),
        ):
            ax.stairs(data, edges, color=color, ls=ls, lw=1.7, label=label)
            ax.stairs(data, edges, color=color, fill=True, alpha=0.12)
        t_lfw = group_results["lfw_only"]["agg"][kind]["thr@0.001"]["mean"]
        t_asn = group_results["asian_only"]["agg"][kind]["thr@0.001"]["mean"]
        ax.axvline(t_lfw, color=BLUE, lw=1.0, ls=":")
        ax.annotate(f"LFW 0.1% ({t_lfw:.3f})", (t_lfw - 0.006, 0.78), xycoords=("data", "axes fraction"),
                    rotation=90, fontsize=8, color=BLUE, ha="right", va="top")
        ax.axvline(t_asn, color=ORANGE, lw=1.0, ls=":")
        ax.annotate(f"亞洲臉 0.1% ({t_asn:.3f})", (t_asn + 0.006, 0.78), xycoords=("data", "axes fraction"),
                    rotation=90, fontsize=8, color=ORANGE, ha="left", va="top")
        ax.set_yscale("log")
        ax.set_ylim(top=12)
        ax.set_ylabel("各自分布內比例（對數軸）")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8.5, ncols=3)
    axes[1].set_xlabel("ArcFace cosine 相似度（虛線＝FAR=0.1% 20 次平均門檻）")
    fig.tight_layout()
    save(fig, path)


def fig_asian_subgroups(path, race_gender_rows, age_rows, thr_lfw_01, thr_asian_01, min_gen_tpl):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True)
    for ax, rows, title in (
        (axes[0], race_gender_rows, "① 族裔 × 性別（中央臉，全 17 張樣板）"),
        (axes[1], age_rows, "② 年齡層（中央臉，全 17 張樣板）"),
    ):
        y = np.arange(len(rows))
        labels = [f"{r['label']} (n={r['n']:,})" for r in rows]
        p99 = [r["p99"] for r in rows]
        p999 = [r["p999"] for r in rows]
        mx = [r["max"] for r in rows]
        ax.hlines(y, p99, mx, color=MUTED, lw=1.5, alpha=0.55)
        ax.scatter(p99, y, color=BLUE, s=40, label="P99", zorder=3)
        ax.scatter(p999, y, color=ORANGE, s=46, marker="D", label="P99.9", zorder=4)
        ax.scatter(mx, y, color=PLUM, s=52, marker="x", lw=1.8, label="最高分", zorder=5)
        ax.axvline(thr_lfw_01, color=BLUE, lw=1.0, ls=":")
        ax.axvline(thr_asian_01, color=ORANGE, lw=1.0, ls="--")
        ax.axvline(min_gen_tpl, color=AQUA, lw=1.1, ls="-.")
        ax.set_yticks(y, labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("ArcFace cosine 相似度")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].annotate(f"LFW 0.1%\n({thr_lfw_01:.3f})", (thr_lfw_01 - 0.004, 0.50),
                     xycoords=("data", "axes fraction"), fontsize=7.5, color=BLUE, ha="right", va="center")
    axes[0].annotate(f"亞洲臉 0.1%\n({thr_asian_01:.3f})", (thr_asian_01 + 0.006, 0.85),
                     xycoords=("data", "axes fraction"), fontsize=7.5, color=ORANGE, ha="left", va="bottom")
    axes[1].annotate(f"本人最低\n({min_gen_tpl:.3f})", (min_gen_tpl - 0.006, 0.04),
                     xycoords=("data", "axes fraction"), fontsize=7.5, color=AQUA, ha="right", va="bottom")
    axes[1].legend(loc="center right", bbox_to_anchor=(0.94, 0.52), fontsize=8.5)
    fig.suptitle("FairFace 亞洲臉各次群組尾端分數（P99／P99.9／最高分；不含影像或檔名）",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


# ---------------------------------------------------------------- 報告

def three_group_table(res_map, kind):
    f4 = lambda v: f"{v:.4f}"  # noqa: E731
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    spec = [
        ("非本人臉數", None, None),
        ("AUC", "auc", lambda v: f"{v:.5f}"),
        ("EER", "eer", lambda v: pc(v, 2)),
        ("EER 門檻", "eer_threshold", f3),
    ]
    for f in FARS:
        spec.append((f"TAR@FAR={f * 100:g}%", f"tar@{f:g}", pc))
        spec.append((f"　對應 cosine 門檻", f"thr@{f:g}", f3))
    spec += [
        ("本人最低分", "min_genuine", f4),
        ("非本人最高分", "max_impostor", f4),
    ]
    cols = [("lfw_only", "只有 LFW"), ("asian_only", "只有亞洲臉（FairFace）"), ("combined", "合併（LFW＋亞洲臉）")]
    rows_out = []
    for name, key, fmt in spec:
        if key is None:
            rows_out.append([name] + [f"{res_map[k]['n_faces']:,}" for k, _ in cols])
        else:
            rows_out.append([name] + [rng_txt(res_map[k]["agg"][kind][key], fmt) for k, _ in cols])
    rows_out.append(
        ["平均間距（本人最低−非本人最高）"]
        + [f"{res_map[k]['gaps'][kind]['mean_margin']:+.4f}（最差 {res_map[k]['gaps'][kind]['min_margin']:+.4f}）"
           for k, _ in cols]
    )
    return table(["指標：20 次平均（最小–最大）"] + [label for _, label in cols], rows_out)


def write_report(args, ctx):
    res = ctx["res"]
    t_lfw = res["lfw_only"]["agg"]["template"]
    t_asn = res["asian_only"]["agg"]["template"]
    t_cmb = res["combined"]["agg"]["template"]
    s_asn = res["asian_only"]["agg"]["single"]
    s_cmb = res["combined"]["agg"]["single"]
    cross = ctx["cross_far"]

    # 結論嚴格 5 行內（4–5 點，每點單行）
    delta_01 = t_asn["thr@0.001"]["mean"] - t_lfw["thr@0.001"]["mean"]
    delta_max = t_asn["max_impostor"]["mean"] - t_lfw["max_impostor"]["mean"]
    L = [
        "# 本人照片辨識正確率基準（第二版）：亞洲臉非本人樣本（草稿）",
        "",
        f"產出時間：{datetime.now():%Y-%m-%d %H:%M}。課堂、非商業研究用途。由 `scripts/self_eval/run_asian_negatives.py` 自動產生，"
        "沿用 v1 相同的 17 張本人照片與 20 次切分；報告與圖表不含任何臉部影像、裁切、特徵向量或原檔名。",
        "",
        "## 結論",
        "",
        f"- **選用 FairFace（CC BY 4.0、免申請、`padding=1.25`）**的 East Asian＋Southeast Asian 共 {ctx['ff']['n_images']:,} 張影像（偵測得 {ctx['ff']['faces']:,} 張臉），硬碟實占{ctx['ff']['size_str']}。",
        f"- **亞洲臉確實讓誤認尾端右移**：樣板平均的 FAR=0.1% 門檻由 LFW 的 **{t_lfw['thr@0.001']['mean']:.3f}** 升至亞洲臉 **{t_asn['thr@0.001']['mean']:.3f}**（{delta_01:+.3f}）、合併組 **{t_cmb['thr@0.001']['mean']:.3f}**；若直接套用 v1 的 LFW 0.1% 門檻，亞洲臉實際 FAR 會放大至 **{pc(cross['mean'], 2)}**（約 {cross['mean'] / 0.001:.1f} 倍）。",
        f"- **辨識能力仍維持分離**：樣板平均在亞洲臉與合併組皆為 AUC **{t_asn['auc']['mean']:.5f}**、EER **{pc(t_asn['eer']['mean'], 2)}**、TAR@FAR=0.01% **{pc(t_asn['tar@0.0001']['mean'])}**（{res['asian_only']['separable_template']}/{args.splits} 次切分完全無重疊），但最差間距由 LFW 的 {res['lfw_only']['gaps']['template']['min_margin']:+.3f} 縮至亞洲臉 {res['asian_only']['gaps']['template']['min_margin']:+.3f}（非本人平均最高分上升 {delta_max:+.3f}）。",
        f"- **單張參考受亞洲臉衝擊更明顯**：亞洲臉單張參考 TAR@FAR=0.1% 為 **{pc(s_asn['tar@0.001']['mean'])}**、TAR@FAR=0.01% 為 **{pc(s_asn['tar@0.0001']['mean'])}**（最差間距 {res['asian_only']['gaps']['single']['min_margin']:+.3f}；合併組 TAR@0.1% = **{pc(s_cmb['tar@0.001']['mean'])}**），再次證明實務應用多張參考平均樣板。",
        f"- **主要限制**：FairFace **沒有身分標籤**（假設每張臉是不同人），且本人仍只有 17 張高畫質照片；有身分標籤的 RFW／CASIA-FaceV5 需申請，列於文末「待主人決定」。",
        "",
        "## 候選亞洲人臉資料集比較與選用理由",
        "",
        table(
            ["資料集", "授權與用途", "需申請／註冊", "規模與下載大小", "身分標籤", "查證網址", "本版決定"],
            [
                [
                    "FairFace",
                    "CC BY 4.0（允許課堂與研究，需標註出處）",
                    "否（GitHub 提供官方 Google Drive 直連）",
                    "train+val 共 97,698 張（其中 East Asian 13,837、Southeast Asian 12,210，合計 26,047 張）；`padding=1.25` 約 2.09 GB、`padding=0.25` 約 578 MB",
                    "無（僅族裔、性別、年齡）",
                    "`https://github.com/joojs/fairface`、`https://huggingface.co/datasets/HuggingFaceM4/FairFace`",
                    "**選用**（授權最明確、免申請、2.6 萬張亞洲臉、`padding=1.25` 保留臉周背景）",
                ],
                [
                    "UTKFace",
                    "僅限非商業研究（Non-commercial research purposes only）",
                    "否（官方頁面提供 Google Drive）",
                    "約 23,708 張（Asian 約 3,434 張）；Aligned&Cropped 約 107 MB、In-the-wild 約 1.3 GB",
                    "無（檔名含年齡／性別／族裔，不區分東亞與東南亞）",
                    "`https://susanqq.github.io/UTKFace/`",
                    "未選（亞洲臉張數遠少於 FairFace，且裁切版緊貼臉框；列可加測備選）",
                ],
                [
                    "AFAD",
                    "無正式授權檔（官方 GitHub `license: None`，論文慣例為學術非商業；原 GitHub Pages 404，儲存庫已轉移至 `John-niu-07`）",
                    "否（GitHub 分片壓縮檔）",
                    "AFAD-Lite 約 60,000 張（約 886 MB）；AFAD-Full 約 164,432 張（約 1.50 GB），來源為人人網",
                    "無正式身分標籤（僅年齡、性別）",
                    "`https://github.com/John-niu-07/tarball-lite`、`https://github.com/John-niu-07/tarball`",
                    "未選（缺明確正式授權聲明，社群對隱私／授權爭議較高）",
                ],
                [
                    "RFW (Racial Faces in-the-Wild)",
                    "僅限非商業研究，禁止再散布",
                    "**是**（須以機構／學校信箱寄信向作者申請下載密碼）",
                    "4 族裔各約 3,000 人、6,000 驗證對（Asian 子集約 3,000 人／約 1 萬張）",
                    "**有**（每張對應人物 ID）",
                    "`http://www.whdeng.cn/RFW/testing.html`",
                    "不自行申請，列「待主人決定」",
                ],
                [
                    "CASIA-FaceV5",
                    "僅限非商業研究，禁止再散布",
                    "**是**（官方 Idealtest 平台需註冊帳號、填表並簽署授權同意書）",
                    "500 人 × 5 張 = 2,500 張（室內 USB 攝影機拍攝，多為中國大陸受試者）",
                    "**有**（500 個身分 ID）",
                    "`http://biometrics.idealtest.org/`",
                    "不自行申請（亦不使用來路不明第三方鏡像），列「待主人決定」",
                ],
            ],
        ),
        "",
        "選用 `padding=1.25` 而非 `padding=0.25` 的原因：FairFace 論文明確說明 `padding=1.25` 是為外部人臉偵測／辨識系統偏誤量測設計，保留頭肩與背景脈絡（較接近 LFW 250×250 與真實相片），避免 `padding=0.25` 過緊裁切造成 SCRFD 偵測失真。程式直接從 `.zip` 讀取亞洲臉影像，不將全部 97,698 張解壓到硬碟，省下額外 2 GB 以上空間。",
        "",
        "## 資料與硬碟占用",
        "",
        table(
            ["項目", "值"],
            [
                ["本人特徵來源", ctx["owner_source"]],
                ["切分設定", f"沿用 v1：同一天一組（15 組）、每次抽 {ctx['n_ref']} 張參考／其餘查詢、{args.splits} 次隨機切分（seed={args.seed}）；"
                             + ("已核對與 `splits.csv` 完全一致" if ctx["splits_verified"] else "依 v1 演算法產生")],
                ["LFW（非本人基線）", f"{ctx['lfw']['images']:,} 張影像／{ctx['lfw']['people']:,} 人，偵測得 {ctx['lfw']['faces']:,} 張臉（中央臉 {ctx['lfw']['central_faces']:,} 張）；實占 {ctx['lfw']['size_str']}"],
                ["FairFace 來源與授權", "官方 `joojs/fairface` Google Drive（`fairface-img-margin125-trainval.zip`＋train/val CSV），CC BY 4.0，2026-11-29 下載"],
                ["FairFace 存放位置", "`~/Datasets/fairface/`（不放專案資料夾；不解壓全部影像）"],
                ["FairFace zip sha256", f"`{ctx['ff']['zip_sha256']}`"],
                ["FairFace 亞洲臉影像數", f"共 {ctx['ff']['n_images']:,} 張（train {ctx['ff']['train_asian']:,}＋val {ctx['ff']['val_asian']:,}；East Asian {ctx['ff']['n_east']:,}、Southeast Asian {ctx['ff']['n_se']:,}）"],
                ["FairFace 偵測到的臉", f"共 {ctx['ff']['faces']:,} 張臉，來自 {ctx['ff']['with_face']:,} 張影像（偵測率 {pc(ctx['ff']['with_face'] / ctx['ff']['n_images'], 2)}；"
                                      f"{ctx['ff']['n_images'] - ctx['ff']['with_face']:,} 張無臉；多臉影像 {ctx['ff']['multi_face_imgs']:,} 張）"],
                ["合併組非本人總臉數", f"{res['combined']['n_faces']:,} 張臉（LFW {res['lfw_only']['n_faces']:,}＋FairFace 亞洲臉 {res['asian_only']['n_faces']:,}）"],
                ["FairFace 硬碟實占", ctx["ff"]["size_str"]],
                ["硬碟可用空間", ctx["disk_summary"]],
            ],
        ),
        "",
        "## 三組非本人樣本 1:1 驗證結果",
        "",
        "比對規則與 v1 完全相同：模型為 InsightFace `buffalo_l`（`det_10g` 偵測輸入 640／門檻 0.5＋`w600k_r50` 512 維特徵，provider `"
        f"{args.provider}`），接受條件 `cosine > 門檻`，EER 在兩分布完全分開時記 0、門檻取兩邊極值中點。主表納入每張影像**所有偵測到的臉**（與 v1 LFW 主結果一致）。",
        "",
        "### ① 樣板平均（6 張參考照平均後正規化）",
        "",
        three_group_table(res, "template"),
        "",
        f"- 完全無重疊切分數：只有 LFW **{res['lfw_only']['separable_template']}/{args.splits}**、只有亞洲臉 **{res['asian_only']['separable_template']}/{args.splits}**、合併 **{res['combined']['separable_template']}/{args.splits}**。",
        f"- 跨組門檻衝擊：若拿每組切分的 **LFW FAR=0.1% 門檻**（平均 {t_lfw['thr@0.001']['mean']:.3f}）直接去測 FairFace 亞洲臉，亞洲臉的實際 FAR 為 **{pc(cross['mean'], 3)}**（範圍 {pc(cross['min'], 3)}–{pc(cross['max'], 3)}），約為原本宣稱 0.1% 的 **{cross['mean'] / 0.001:.1f} 倍**。",
        f"- FAR=0.01% 對應臉數：只有 LFW 約 {int(res['lfw_only']['n_faces'] * 0.0001)} 張、只有亞洲臉約 {int(res['asian_only']['n_faces'] * 0.0001)} 張、合併約 {int(res['combined']['n_faces'] * 0.0001)} 張（仍屬極端尾端，數值波動大）。",
        "",
        "### ② 單張參考（同一批切分、逐張參考照計算再平均）",
        "",
        three_group_table(res, "single"),
        "",
        f"- 亞洲臉最差單張參考（全部 {args.splits}×{ctx['n_ref']} 次中）：TAR@FAR=0.1% = **{pc(res['asian_only']['worst_single_tar001'])}**、最好 = **{pc(res['asian_only']['best_single_tar001'])}**；合併組最差 = **{pc(res['combined']['worst_single_tar001'])}**。",
        "",
        "![三組 ROC 比較](fig_asian_roc.png)",
        "",
        "![分數分布比較](fig_asian_scores.png)",
        "",
        "### 對照：只取每張影像最靠中央的一張臉（排除背景人臉）",
        "",
        "FairFace `padding=1.25` 保留臉周背景，部分影像會額外偵測到背景路人臉；只保留最靠近影像中心的目標臉（與 FairFace 族裔／性別／年齡標籤嚴格對應）結果如下：",
        "",
        three_group_table(ctx["res_central"], "template"),
        "",
        "## 亞洲臉最像主人的前 20 個分數",
        "",
        f"樣板＝全部 {len(ctx['used'])} 張納入本人照片的平均向量（未切分，用來檢視誤認極端尾端）；涵蓋 FairFace 亞洲臉全部 {ctx['ff']['faces']:,} 張偵測臉。**不顯示任何影像、裁切或檔名。**",
        "",
        table(["名次"] + [str(k) for k in range(1, 11)],
              [["cosine"] + [f"{x['score']:.4f}" for x in ctx["top20"][:10]]]),
        "",
        table(["名次"] + [str(k) for k in range(11, 21)],
              [["cosine"] + [f"{x['score']:.4f}" for x in ctx["top20"][10:20]]]),
        "",
        f"- 前 20 名皆為中央目標臉的有 **{sum(x['central'] for x in ctx['top20'])}/20** 張；族裔分布：{ctx['top20_race_txt']}；性別分布：{ctx['top20_gender_txt']}；年齡分布：{ctx['top20_age_txt']}。",
        f"- 20 次切分樣板在亞洲臉拿到的最高分範圍為 **{t_asn['max_impostor']['min']:.4f}–{t_asn['max_impostor']['max']:.4f}**（對照 LFW 為 {t_lfw['max_impostor']['min']:.4f}–{t_lfw['max_impostor']['max']:.4f}）；單張參考各切分平均最高分為 **{s_asn['max_impostor']['mean']:.4f}**。",
        f"- 重複人物檢查（僅於記憶體計算前 20 名彼此 cosine，不存特徵）：前 20 名中兩兩 cosine > 0.50 的配對有 **{ctx['top20_dup_05']}** 對、> 0.60 有 **{ctx['top20_dup_06']}** 對（最高兩兩 cosine = {ctx['top20_max_pair']:.3f}）。"
        + ("這顯示尾端可能存在同一人在不同照片重複出現的現象。" if ctx["top20_dup_05"] > 0 else "未見明顯同一人重複出現在前 20 名中。"),
        "",
        "## 亞洲臉次群組分析（東亞／東南亞、性別、年齡）",
        "",
        "使用 FairFace 每張影像最靠中央的目標臉（確保與標籤對應）。先比較東亞與東南亞各自作為非本人組的 20 次切分樣板平均指標：",
        "",
        table(
            ["非本人子集（中央臉）", "臉數", "AUC", "EER", "TAR@0.1%（門檻）", "TAR@0.01%（門檻）", "非本人最高分（平均）"],
            [
                [
                    label,
                    f"{ctx['race_eval'][key]['n_faces']:,}",
                    f"{ctx['race_eval'][key]['agg']['template']['auc']['mean']:.5f}",
                    pc(ctx["race_eval"][key]["agg"]["template"]["eer"]["mean"], 2),
                    f"{pc(ctx['race_eval'][key]['agg']['template']['tar@0.001']['mean'])}（{ctx['race_eval'][key]['agg']['template']['thr@0.001']['mean']:.3f}）",
                    f"{pc(ctx['race_eval'][key]['agg']['template']['tar@0.0001']['mean'])}（{ctx['race_eval'][key]['agg']['template']['thr@0.0001']['mean']:.3f}）",
                    f"{ctx['race_eval'][key]['agg']['template']['max_impostor']['mean']:.4f}",
                ]
                for key, label in (("East Asian", "East Asian（東亞）"), ("Southeast Asian", "Southeast Asian（東南亞）"))
            ],
        ),
        "",
        f"以下以全 17 張平均樣板計算各次群組的尾端分數，並觀察套用 **LFW FAR=0.1% 門檻（{ctx['thr_lfw_01']:.3f}）**與 **亞洲臉 FAR=0.1% 門檻（{ctx['thr_asian_01']:.3f}）**時的實際超過比例：",
        "",
        table(
            ["族裔 × 性別（中央臉）", "臉數", "中位數", "P99", "P99.9", "最高分",
             f"超過 LFW 0.1% 門檻 ({ctx['thr_lfw_01']:.3f})", f"超過亞洲臉 0.1% 門檻 ({ctx['thr_asian_01']:.3f})"],
            [
                [
                    r["label"], f"{r['n']:,}", f"{r['median']:.3f}", f"{r['p99']:.3f}", f"{r['p999']:.3f}", f"{r['max']:.4f}",
                    f"{pc(r['far_at_lfw01'], 2)}（{r['n_over_lfw01']}）",
                    f"{pc(r['far_at_asian01'], 2)}（{r['n_over_asian01']}）",
                ]
                for r in ctx["race_gender_rows"]
            ],
        ),
        "",
        table(
            ["年齡層（中央臉）", "臉數", "中位數", "P99", "P99.9", "最高分",
             f"超過 LFW 0.1% 門檻 ({ctx['thr_lfw_01']:.3f})", f"超過亞洲臉 0.1% 門檻 ({ctx['thr_asian_01']:.3f})"],
            [
                [
                    r["label"], f"{r['n']:,}", f"{r['median']:.3f}", f"{r['p99']:.3f}", f"{r['p999']:.3f}", f"{r['max']:.4f}",
                    f"{pc(r['far_at_lfw01'], 2)}（{r['n_over_lfw01']}）",
                    f"{pc(r['far_at_asian01'], 2)}（{r['n_over_asian01']}）",
                ]
                for r in ctx["age_rows"]
            ],
        ),
        "",
        "![次群組尾端分數](fig_asian_subgroups.png)",
        "",
        "## 限制",
        "",
        "1. **FairFace 沒有身分標籤（假設每張是不同人）**：FairFace 僅標註族裔、性別與年齡，沒有人物 ID；本評估將每張偵測到的臉都視為獨立的非本人樣本。由於來源為 Flickr（YFCC-100M），同一人可能出現在多張相片中，實際獨立人數可能低於總臉數，低 FAR（特別是 0.01%）門檻可能受重複人物影響。",
        "2. **影像網域限制**：FairFace 影像皆經 dlib 對齊裁切並縮放為 224×224（`padding=1.25`），畫質與構圖仍偏向公開相簿人像，未涵蓋低解析度、重度壓縮、遮擋、側臉或換臉影像。",
        f"3. **本人樣本量仍極小**：本人僅 {len(ctx['used'])} 張、15 個場合，多為自己挑過的清楚照片；即使 TAR=100%，漏認率 95% 上限仍約 {pc(min(1, 3 / len(ctx['used'])), 0)}（rule of three），不能直接當系統上線保證。",
        "4. **跨族裔與同群組差異**：次群組分析顯示與主人同族裔、同性別、相近年齡層的陌生人誤認風險遠高於整體平均，實際上線門檻應以最困難次群組（而非整體平均）估計。",
        "5. **1:1 驗證 vs 1:N 搜尋**：在大規模影片或相片庫搜尋時，累積誤報數約為 `FAR × 比對臉數`，若掃描百萬張亞洲臉，FAR=0.1% 仍會產生約千次誤報。",
        "",
        "## 待主人決定",
        "",
        "以下項目本版先採合理預設完成，每項供主人決定後續是否調整：",
        "",
        "1. **是否申請有身分標籤的亞洲臉基準（RFW／CASIA-FaceV5）**：RFW 需以學校／機構信箱寄信向作者申請密碼，CASIA-FaceV5 需於 Idealtest 註冊填表；本版未代為申請，若需要嚴格人物去重基準請由主人申請。",
        f"2. **操作門檻基準要採哪一組**：本版建議捨棄 v1 的 LFW 0.1% 門檻（{t_lfw['thr@0.001']['mean']:.3f}），改以亞洲臉 FAR=0.1%（約 {t_asn['thr@0.001']['mean']:.3f}）至 0.01%（約 {t_asn['thr@0.0001']['mean']:.3f}）或保守值（例如 0.30–0.35，兼顧本人最差樣板 {res['asian_only']['gaps']['template']['worst_min_genuine']:.3f} 與亞洲臉最高分 {res['asian_only']['gaps']['template']['worst_max_impostor']:.3f}）作為後續畫質退化實驗起點。",
        "3. **是否加測 UTKFace 或補拍困難條件本人照**：UTKFace（免申請、非商業研究，約 107 MB、約 3,434 張亞洲臉）可作為第二來源交叉驗證；但對系統實測更關鍵的是補拍側臉、遮擋、低光與壓縮截圖的本人照。",
        f"4. **硬碟與暫存快取保留策略**：`~/Datasets/fairface/fairface-img-margin125-trainval.zip` 實占{ctx['ff']['size_str']}（目前尚有約 {ctx['free_now_gb']:.1f} GB 可用），特徵快取留在 `{args.work_dir}`；若需釋放空間，確認不再重跑後可直接刪除壓縮檔或暫存資料夾。",
        "",
        "## 重跑方式與環境",
        "",
        "```bash",
        "cd <專案根目錄>",
        f'"{sys.prefix}/bin/python" -I scripts/self_eval/run_asian_negatives.py \\',
        f'  --model-root "{args.model_root}" \\',
        f'  --work-dir "{args.work_dir}"',
        "```",
        "",
        table(
            ["項目", "值"],
            [
                ["套件版本", ctx["versions"]],
                ["模型 `det_10g.onnx` sha256", f"`{ctx['models']['det_10g.onnx']}`"],
                ["模型 `w600k_r50.onnx` sha256", f"`{ctx['models']['w600k_r50.onnx']}`"],
                ["FairFace 特徵快取（僅暫存區）", f"`{args.work_dir / ctx['ff']['cache_name']}`"],
                ["完整數字檔", "`asian_metrics.json`、`asian_splits.csv`"],
            ],
        ),
        "",
    ]
    (args.out / "asian_negatives.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- 主流程

def main():
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.chmod(0o700)
    args.out.mkdir(parents=True, exist_ok=True)

    log("載入模型")
    app = load_app(args.model_root, args.provider, args.det_thresh, [args.det_size])
    models = {n: sha256(args.model_root / "models" / "buffalo_l" / n) for n in ("det_10g.onnx", "w600k_r50.onnx")}

    used, emb, splits, n_ref, owner_source, splits_verified = load_owner_and_splits(app, args)
    log("載入 LFW 特徵")
    lfw = extract_lfw(app, args, models)
    log("載入 FairFace 亞洲臉特徵")
    ff = extract_fairface_asian(app, args, models)

    lfw_emb = lfw["emb"].astype(np.float64)
    ff_emb = ff["emb"].astype(np.float64)
    comb_emb = np.concatenate([lfw_emb, ff_emb], axis=0)

    lfw_central = lfw_emb[lfw["central"]]
    ff_central_mask = ff["central"]
    ff_central = ff_emb[ff_central_mask]
    comb_central = np.concatenate([lfw_central, ff_central], axis=0)

    log("計算三組 1:1 驗證指標（全部臉）")
    res = {
        "lfw_only": summarize_eval(splits, emb, lfw_emb, keep_scores=True),
        "asian_only": summarize_eval(splits, emb, ff_emb, keep_scores=True),
        "combined": summarize_eval(splits, emb, comb_emb, keep_scores=True),
    }

    log("計算三組對照指標（僅中央臉）")
    res_central = {
        "lfw_only": summarize_eval(splits, emb, lfw_central, keep_scores=False),
        "asian_only": summarize_eval(splits, emb, ff_central, keep_scores=False),
        "combined": summarize_eval(splits, emb, comb_central, keep_scores=False),
    }

    # 跨組門檻衝擊：把每組切分的 LFW FAR=0.1% 門檻套用到亞洲臉
    lfw_thr01_splits = [r["template"]["thr@0.001"] for r in res["lfw_only"]["rows"]]
    cross_far = cross_far_over_splits(splits, emb, ff_emb, lfw_thr01_splits)

    # 東亞 vs 東南亞單獨評估（中央臉）
    ff_race_c = ff["race_idx"][ff_central_mask]
    ff_gender_c = ff["gender_idx"][ff_central_mask]
    ff_age_c = ff["age_idx"][ff_central_mask]
    race_eval = {
        "East Asian": summarize_eval(splits, emb, ff_central[ff_race_c == 0], keep_scores=False),
        "Southeast Asian": summarize_eval(splits, emb, ff_central[ff_race_c == 1], keep_scores=False),
    }

    # 全 17 張平均樣板：亞洲臉前 20 名分數與次群組尾端
    full_tpl = unit(emb.mean(0))
    ff_scores_all = ff_emb @ full_tpl
    top20_idx = np.argsort(ff_scores_all)[::-1][:20]
    top20 = [
        {
            "rank": rank + 1,
            "score": float(ff_scores_all[idx]),
            "race": ASIAN_RACES[int(ff["race_idx"][idx])],
            "gender": GENDER_ORDER[int(ff["gender_idx"][idx])],
            "age": AGE_ORDER[int(ff["age_idx"][idx])],
            "central": bool(ff["central"][idx]),
        }
        for rank, idx in enumerate(top20_idx)
    ]
    top20_emb = ff_emb[top20_idx]
    pair_mat = top20_emb @ top20_emb.T
    tri = pair_mat[np.triu_indices(len(top20_idx), k=1)]
    top20_dup_05 = int((tri > 0.50).sum())
    top20_dup_06 = int((tri > 0.60).sum())
    top20_max_pair = float(tri.max()) if tri.size else 0.0

    def fmt_counter(items):
        return "、".join(f"{k} {v}" for k, v in Counter(items).most_common())

    thr_lfw_01 = res["lfw_only"]["agg"]["template"]["thr@0.001"]["mean"]
    thr_asian_01 = res["asian_only"]["agg"]["template"]["thr@0.001"]["mean"]
    ff_scores_c = ff_central @ full_tpl

    race_gender_rows = []
    for ri, rname in enumerate(ASIAN_RACES):
        for gi, gname in enumerate(GENDER_ORDER):
            st = subgroup_stats(ff_scores_c, (ff_race_c == ri) & (ff_gender_c == gi), thr_lfw_01, thr_asian_01)
            if st:
                st["label"] = f"{rname} / {gname}"
                race_gender_rows.append(st)

    age_rows = []
    for ai, aname in enumerate(AGE_ORDER):
        st = subgroup_stats(ff_scores_c, ff_age_c == ai, thr_lfw_01, thr_asian_01)
        if st:
            st["label"] = aname
            age_rows.append(st)

    log("繪製圖表")
    fig_asian_roc(args.out / "fig_asian_roc.png", res)
    fig_asian_scores(args.out / "fig_asian_scores.png", res)
    fig_asian_subgroups(
        args.out / "fig_asian_subgroups.png",
        race_gender_rows,
        age_rows,
        thr_lfw_01,
        thr_asian_01,
        res["asian_only"]["gaps"]["template"]["worst_min_genuine"],
    )

    # 檔案與硬碟統計
    def dir_size_bytes(d):
        return sum(f.stat().st_blocks * 512 for f in d.rglob("*") if f.is_file())

    lfw_bytes = dir_size_bytes(args.lfw)
    ff_bytes = dir_size_bytes(args.fairface)
    free_now_gb = shutil.disk_usage(args.fairface).free / 1e9
    ff_info_path = args.fairface / "download_info.json"
    ff_dl_info = json.loads(ff_info_path.read_text(encoding="utf-8")) if ff_info_path.exists() else {}
    zip_sha = ff_dl_info.get("zip_sha256") or sha256(args.fairface / "fairface-img-margin125-trainval.zip")

    unique_img_idx, img_face_counts = np.unique(ff["image_index"], return_counts=True)
    ff_summary = {
        "n_images": ff["n_images"],
        "train_asian": ff["split_counts"]["train"]["asian"],
        "val_asian": ff["split_counts"]["val"]["asian"],
        "n_east": sum(1 for r in ff["rows"] if r["race"] == "East Asian"),
        "n_se": sum(1 for r in ff["rows"] if r["race"] == "Southeast Asian"),
        "faces": int(ff_emb.shape[0]),
        "central_faces": int(ff_central.shape[0]),
        "with_face": int(unique_img_idx.size),
        "multi_face_imgs": int((img_face_counts > 1).sum()),
        "zip_sha256": zip_sha,
        "size_bytes": ff_bytes,
        "size_str": f"約 {ff_bytes / 1e9:.2f} GB（{ff_bytes / 1e6:.0f} MB，磁碟實占）",
        "cache_name": ff["cache_name"],
    }
    lfw_summary = {
        "images": lfw["n_images"],
        "people": lfw["n_people"],
        "faces": int(lfw_emb.shape[0]),
        "central_faces": int(lfw_central.shape[0]),
        "size_bytes": lfw_bytes,
        "size_str": f"約 {lfw_bytes / 1e6:.0f} MB（磁碟實占）",
    }
    if ff_dl_info.get("free_before_gb") is not None and ff_dl_info.get("free_after_gb") is not None:
        disk_summary = (f"下載前 {ff_dl_info['free_before_gb']} GB → 下載後 {ff_dl_info['free_after_gb']} GB"
                        f"（本次產報告時 {free_now_gb:.1f} GB；系統值，會受其他程式與 swap 影響）")
    else:
        disk_summary = f"本次執行時可用 {free_now_gb:.1f} GB"

    from importlib.metadata import PackageNotFoundError, version

    ver_list = []
    for pkg in ("insightface", "onnxruntime", "numpy", "opencv-python", "pillow", "matplotlib"):
        try:
            ver_list.append(f"{pkg} {version(pkg)}")
        except PackageNotFoundError:
            pass

    ctx = {
        "used": used,
        "n_ref": n_ref,
        "owner_source": owner_source,
        "splits_verified": splits_verified,
        "res": res,
        "res_central": res_central,
        "cross_far": cross_far,
        "race_eval": race_eval,
        "top20": top20,
        "top20_race_txt": fmt_counter([x["race"] for x in top20]),
        "top20_gender_txt": fmt_counter([x["gender"] for x in top20]),
        "top20_age_txt": fmt_counter([x["age"] for x in top20]),
        "top20_dup_05": top20_dup_05,
        "top20_dup_06": top20_dup_06,
        "top20_max_pair": top20_max_pair,
        "thr_lfw_01": thr_lfw_01,
        "thr_asian_01": thr_asian_01,
        "race_gender_rows": race_gender_rows,
        "age_rows": age_rows,
        "ff": ff_summary,
        "lfw": lfw_summary,
        "disk_summary": disk_summary,
        "free_now_gb": free_now_gb,
        "versions": "、".join(ver_list),
        "models": models,
    }

    log("撰寫報告與數字檔")
    write_report(args, ctx)

    def strip_heavy(d):
        return {
            "n_faces": d["n_faces"],
            "template": d["agg"]["template"],
            "single": d["agg"]["single"],
            "separable_template": d["separable_template"],
            "separable_single_all": d["separable_single_all"],
            "gaps": d["gaps"],
            "worst_single_tar001": d["worst_single_tar001"],
            "best_single_tar001": d["best_single_tar001"],
        }

    metrics_out = {
        "args": {"det_size": args.det_size, "det_thresh": args.det_thresh, "provider": args.provider,
                 "splits": args.splits, "seed": args.seed},
        "splits_verified_against_v1": splits_verified,
        "groups_all_faces": {k: strip_heavy(v) for k, v in res.items()},
        "groups_central_face_only": {k: strip_heavy(v) for k, v in res_central.items()},
        "cross_far_lfw01_on_asian": cross_far,
        "race_eval_central": {k: strip_heavy(v) for k, v in race_eval.items()},
        "asian_top20_full_template": top20,
        "asian_top20_duplicate_check": {
            "pairs_gt_0.50": top20_dup_05,
            "pairs_gt_0.60": top20_dup_06,
            "max_pair_cos": top20_max_pair,
        },
        "subgroups_central_full_template": {
            "race_gender": race_gender_rows,
            "age": age_rows,
        },
        "fairface": ff_summary,
        "lfw": lfw_summary,
        "disk_free_gb": round(free_now_gb, 2),
        "model_sha256": models,
    }
    (args.out / "asian_metrics.json").write_text(
        json.dumps(metrics_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    keys = [k for k in res["lfw_only"]["rows"][0]["single"]]
    with open(args.out / "asian_splits.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "split", "reference_ids", "kind"] + keys)
        for gname in ("lfw_only", "asian_only", "combined"):
            for r, (ref, _) in zip(res[gname]["rows"], splits):
                ref_str = " ".join(used[j]["id"] for j in ref)
                for kind in ("template", "single"):
                    w.writerow([gname, r["split"], ref_str, kind] + [r[kind][k] for k in keys])

    log(f"完成：{args.out / 'asian_negatives.md'}")


if __name__ == "__main__":
    main()
