#!/usr/bin/env python3
"""本人照片辨識正確率基準（第一版）：1:1 驗證，本人照片對 LFW。

課堂、非商業研究用途。

隱私規則（程式強制或遵守）：
- 本人照片只讀；轉檔副本放暫存資料夾，跑完即刪。
- 合照中其他人的臉只在記憶體裡比對一次，特徵不存檔。
- 本人特徵 .npz、照片編號對照表只寫到暫存資料夾（--work-dir）。
- 報告與圖表只有分數和統計，不含影像、特徵、原檔名、人名。

用法（建議加 -I，避免從目前資料夾載入模組）：
    <venv>/bin/python -I scripts/self_eval/run_self_eval.py
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "scripts" / "face_eval"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from common import load_app  # noqa: E402  (scripts/face_eval)
from plots import AQUA, BLUE, INK, MUTED, ORANGE, plt, save, setup  # noqa: E402

FARS = (0.01, 0.001, 0.0001)
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic"}
MIN_OWNER_COS = 0.25          # 最像樣板的臉仍低於此值：視為無法確認是主人，不存特徵
FALLBACKS = ((320, 0.5), (960, 0.5), (1280, 0.5), (640, 0.3))   # 只用來診斷偵測失敗
LFW_EXPECTED = {"images": 13233, "people": 5749,
                "sha256": "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0"}
CACHE_VERSION = 1


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def parse_args():
    cfg = yaml.safe_load((ROOT / "scripts" / "face_eval" / "config.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=Path.home() / "Desktop" / "本人照片")
    ap.add_argument("--lfw", type=Path, default=Path.home() / "Datasets" / "lfw",
                    help="內含 lfw.tgz 與 extracted/lfw/")
    ap.add_argument("--model-root", type=Path, default=Path(cfg["model_root"]),
                    help="InsightFace 模型根目錄；不存在時 InsightFace 會自動下載到此")
    ap.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "self_eval_work",
                    help="暫存資料夾（特徵快取）")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "self_eval_draft")
    ap.add_argument("--provider", choices=("cpu", "coreml", "cuda"), default=cfg["provider"])
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-thresh", type=float, default=0.5)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--fresh", action="store_true", help="忽略 LFW 特徵快取")
    args = ap.parse_args()
    work = args.work_dir.resolve()
    for banned in (ROOT, args.photos.resolve()):
        if work == banned or banned in work.parents:
            ap.error("--work-dir 不可放在專案或本人照片資料夾內")
    return args


# ---------------------------------------------------------------- 偵測與特徵

def load_upright(path):
    """讀圖並依 EXIF 轉正，回傳 BGR。"""
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(rgb)[:, :, ::-1].copy()


def exif_time(path):
    with Image.open(path) as im:
        exif = im.getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    try:
        return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def faces_of(app, image, det_size, det_thresh):
    from insightface.utils import face_align

    boxes, kps = app.det_model.detect(image, input_size=(det_size, det_size), det_thresh=det_thresh)
    rec = app.models["recognition"]
    out = []
    for box, pts in zip(boxes, kps if kps is not None else []):
        crop = face_align.norm_crop(image, landmark=pts, image_size=112)
        emb = unit(rec.get_feat(crop).flatten()).astype(np.float32)
        out.append({"box": box[:4].astype(float), "score": float(box[4]), "kps": pts, "emb": emb})
    return out


def roll_deg(kps):
    """兩眼中點指向嘴角中點的方向，與正下方的夾角（0＝直立）。"""
    v = kps[3:5].mean(0) - kps[0:2].mean(0)
    return float(np.degrees(np.arctan2(v[0], v[1])))


def extract_owner(app, args):
    files = sorted(p for p in args.photos.iterdir()
                   if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXT)
    if len(files) < 6:
        raise SystemExit(f"本人照片太少（{len(files)} 張）")
    before = {p: sha256(p) for p in files}
    photos = []
    with tempfile.TemporaryDirectory(dir=args.work_dir, prefix="convert_") as tmp:
        for n, src in enumerate(files):
            path = src
            if src.suffix.lower() == ".heic":
                path = Path(tmp) / f"{n}.jpg"
                subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "100",
                                str(src), "--out", str(path)], check=True, capture_output=True)
            image = load_upright(path)
            faces = faces_of(app, image, args.det_size, args.det_thresh)
            rescue = []
            if not faces:
                rescue = [(s, t, len(faces_of(app, image, s, t))) for s, t in FALLBACKS]
            photos.append({"file": src.name, "heic": src.suffix.lower() == ".heic",
                           "time": exif_time(path), "height": image.shape[0], "width": image.shape[1],
                           "faces": faces, "rescue": rescue})
    if {p: sha256(p) for p in files} != before:
        raise SystemExit("原始照片的內容在執行期間改變了，停止")

    photos.sort(key=lambda p: (p["time"] or datetime.max, p["file"]))
    for n, p in enumerate(photos, 1):
        p["id"] = f"P{n:02d}"

    # 初始樣板：只有一張臉、且臉框佔畫面比例最大的照片
    def area_ratio(p):
        x1, y1, x2, y2 = p["faces"][0]["box"]
        return (x2 - x1) * (y2 - y1) / (p["width"] * p["height"])

    singles = [p for p in photos if len(p["faces"]) == 1]
    if not singles:
        raise SystemExit("沒有任何單人照片，無法建立初始樣板")
    seed_photo = max(singles, key=area_ratio)
    template = seed_photo["faces"][0]["emb"]
    for p in photos:
        faces = p.pop("faces")
        p["n_faces"] = len(faces)
        p["is_seed"] = p is seed_photo
        p["owner"] = None
        if not faces:
            p["status"] = "偵測失敗"
            continue
        sims = np.array([f["emb"] @ template for f in faces])
        order = np.argsort(sims)[::-1]
        best = faces[order[0]]
        p["seed_cos"] = float(sims[order[0]])
        p["second_cos"] = float(sims[order[1]]) if len(faces) > 1 else None
        if p["seed_cos"] < MIN_OWNER_COS:
            p["status"] = "無法確認是主人"
            continue
        x1, y1, x2, y2 = best["box"]
        p.update(status="納入", owner=best["emb"], det_score=best["score"],
                 box_w=float(x2 - x1), box_h=float(y2 - y1), roll=roll_deg(best["kps"]))
        # 離開這圈後，其他人的臉（faces）不再被任何變數保留
    faces = best = None

    # 場合：EXIF 拍攝日期相同＝同一組；沒有日期的各自一組
    keys = [p["time"].date() if p["time"] else p["id"] for p in photos]
    names = {k: f"G{n:02d}" for n, k in enumerate(dict.fromkeys(keys), 1)}
    for p, k in zip(photos, keys):
        p["group"], p["day"] = names[k], k if isinstance(k, date) else None

    used = [p for p in photos if p["owner"] is not None]
    npz = args.work_dir / "owner_features.npz"
    np.savez(npz, ids=np.array([p["id"] for p in used]), groups=np.array([p["group"] for p in used]),
             emb=np.stack([p["owner"] for p in used]))
    mapping = args.work_dir / "owner_photo_ids.json"
    mapping.write_text(json.dumps({p["id"]: p["file"] for p in photos}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    for path in (npz, mapping):
        path.chmod(0o600)
    return photos


def extract_lfw(app, args, model_hashes):
    base = args.lfw / "extracted" / "lfw"
    files = sorted(base.glob("*/*.jpg"))
    people = len({f.parent.name for f in files})
    if not files:
        raise SystemExit(f"找不到 LFW 影像：{base}")
    listing = hashlib.sha256("\n".join(f"{f.relative_to(base)}:{f.stat().st_size}" for f in files).encode())
    sig = hashlib.sha256(json.dumps([CACHE_VERSION, listing.hexdigest(), model_hashes, args.provider,
                                     args.det_size, args.det_thresh]).encode()).hexdigest()[:16]
    cache = args.work_dir / f"lfw_features_{sig}.npz"
    if cache.exists() and not args.fresh:
        log(f"沿用 LFW 特徵快取 {cache.name}")
        with np.load(cache, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        emb, image_index, central, scores = [], [], [], []
        t0 = time.time()
        for n, f in enumerate(files):
            image = cv2.imread(str(f))
            if image is None:
                raise SystemExit(f"LFW 影像讀取失敗（第 {n} 個）")
            faces = faces_of(app, image, args.det_size, args.det_thresh)
            if faces:
                mid = np.array([image.shape[1] / 2, image.shape[0] / 2])
                dist = [np.linalg.norm((x["box"][:2] + x["box"][2:]) / 2 - mid) for x in faces]
                for j, x in enumerate(faces):
                    emb.append(x["emb"])
                    image_index.append(n)
                    central.append(j == int(np.argmin(dist)))
                    scores.append(x["score"])
            if (n + 1) % 1000 == 0:
                log(f"LFW {n + 1}/{len(files)}（{(time.time() - t0) / (n + 1) * 1000:.0f} ms/張）")
        data = {"emb": np.array(emb, np.float32), "image_index": np.array(image_index, np.int32),
                "central": np.array(central), "score": np.array(scores, np.float32)}
        np.savez(cache, **data)
    data["n_images"], data["n_people"] = len(files), people
    return data


# ---------------------------------------------------------------- 指標

def metrics(genuine, impostor_sorted):
    """分數越高越像本人；接受條件 cos > 門檻。impostor_sorted 需已由小到大排序。"""
    g = np.sort(np.asarray(genuine, np.float64))
    i = impostor_sorted
    n = i.size
    less = np.searchsorted(i, g, "left")
    ties = np.searchsorted(i, g, "right") - less
    auc = float((less + 0.5 * ties).mean() / n)

    def far(t):
        return 1 - np.searchsorted(i, t, "right") / n

    def frr(t):
        return np.searchsorted(g, t, "right") / g.size

    separable = bool(g[0] > i[-1])
    if separable:
        eer, eer_thr = 0.0, float((g[0] + i[-1]) / 2)
    else:
        lo, hi = -1.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if far(mid) > frr(mid) else (lo, mid)
        eer, eer_thr = float((far(hi) + frr(hi)) / 2), float(hi)
    out = {"auc": auc, "eer": eer, "eer_threshold": eer_thr, "separable": separable,
           "n_genuine": int(g.size), "min_genuine": float(g[0]), "max_impostor": float(i[-1])}
    for target in FARS:
        k = int(np.floor(target * n))
        thr = float(i[n - 1 - k])
        out[f"tar@{target:g}"] = float(1 - frr(thr))
        out[f"thr@{target:g}"] = thr
    return out


def make_splits(groups, n_ref, n_splits, seed):
    """groups: {組名: [照片索引]}，各組帶年份。依年份輪流抽組，讓參考照分散在不同時期。"""
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_splits):
        by_year = {}
        for name, g in groups.items():
            by_year.setdefault(g["year"], []).append(name)
        years = [sorted(by_year)[j] for j in rng.permutation(len(by_year))]
        queues = [[by_year[y][j] for j in rng.permutation(len(by_year[y]))] for y in years]
        ref = []
        while any(queues) and len(ref) < n_ref:
            for q in queues:
                if q and len(ref) < n_ref:
                    members = groups[q.pop(0)]["members"]
                    if len(ref) + len(members) <= n_ref:
                        ref += members
        query = [j for g in groups.values() for j in g["members"] if j not in ref]
        splits.append((sorted(ref), sorted(query)))
    return splits


def evaluate(splits, emb, lfw_emb, keep_scores=False):
    rows, kept = [], {"template": [], "single": []}
    for s, (ref, query) in enumerate(splits):
        refs = np.concatenate([unit(emb[ref].mean(0, keepdims=True)), emb[ref]])
        gen = emb[query] @ refs.T          # (查詢, 樣板＋各單張)
        imp = lfw_emb @ refs.T             # (LFW, 樣板＋各單張)
        per = []
        for c in range(refs.shape[0]):
            i = np.sort(imp[:, c])
            per.append(metrics(gen[:, c], i))
            if keep_scores:
                kept["template" if c == 0 else "single"].append((gen[:, c], i))
        single = {k: float(np.mean([m[k] for m in per[1:]])) for k in per[0] if k != "separable"}
        rows.append({"split": s + 1, "n_ref": len(ref), "n_query": len(query),
                     "template": per[0], "single": single,
                     "single_all": per[1:]})
    return rows, kept


def aggregate(rows, kind, key):
    v = np.array([r[kind][key] for r in rows], float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


# ---------------------------------------------------------------- 圖表

def fig_roc(path, kept, n_impostor):
    setup()
    grid = np.logspace(np.log10(1 / n_impostor), 0, 300)
    fig, ax = plt.subplots(figsize=(8, 5))
    low = 1.0
    for kind, color, ls, label in (("template", BLUE, "-", "樣板平均（約 6 張參考）"),
                                   ("single", ORANGE, "--", "單張參考")):
        curves = []
        for gen, imp in kept[kind]:
            k = np.minimum(np.floor(grid * imp.size + 1e-9).astype(int), imp.size - 1)
            thr = imp[imp.size - 1 - k]
            curves.append((gen[None, :] > thr[:, None]).mean(1))
        c = np.array(curves)
        ax.plot(grid, c.mean(0), color=color, ls=ls, lw=2, label=label + "：平均")
        p5, p95 = np.percentile(c, [5, 95], axis=0)
        ax.fill_between(grid, p5, p95, color=color, alpha=0.12, lw=0, label=label + "：5–95 百分位")
        low = min(low, p5.min())
    for f in FARS:
        ax.axvline(f, color=MUTED, lw=0.8, ls=":")
        ax.annotate(f"FAR {f * 100:g}%", (f, 0.02), xycoords=("data", "axes fraction"), rotation=90,
                    fontsize=8, color=MUTED, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(grid[0], 1)
    ax.set_ylim(max(0, np.floor(low * 10) / 10 - 0.05), 1.005)
    ax.set_xlabel("FAR（LFW 的臉被誤認為本人的比例，對數軸）")
    ax.set_ylabel("TAR（本人照片通過比例）")
    ax.set_title("ROC：本人 vs LFW（20 次切分）")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, path)


def fig_scores(path, kept, thresholds):
    setup()
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    lo = min(min(i[0], g.min()) for k in kept.values() for g, i in k)
    edges = np.linspace(np.floor(lo * 10) / 10, 1.0, 121)
    for ax, kind, title in ((axes[0], "template", "① 樣板平均"), (axes[1], "single", "② 單張參考")):
        gen = np.concatenate([g for g, _ in kept[kind]])
        imp = sum(np.histogram(i, edges)[0] for _, i in kept[kind]).astype(float)
        for data, color, label in ((imp / imp.sum(), ORANGE, "不同人：LFW"),
                                   (np.histogram(gen, edges)[0] / gen.size, BLUE, "同人：本人查詢照")):
            ax.stairs(data, edges, color=color, lw=1.5, label=label)
            ax.stairs(data, edges, color=color, fill=True, alpha=0.15)
        for f in FARS:
            t = thresholds[kind][f"thr@{f:g}"]["mean"]
            ax.axvline(t, color=MUTED, lw=0.8, ls=":")
            ax.annotate(f"{f * 100:g}%", (t, 0.98), xycoords=("data", "axes fraction"), rotation=90,
                        fontsize=8, color=MUTED, ha="right", va="top")
        ax.set_yscale("log")
        ax.set_ylim(top=4)   # 留白給圖例
        ax.set_ylabel("各自分布內的比例（對數軸）")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=9, ncols=2)
    axes[1].set_xlabel("ArcFace cosine 相似度（虛線＝各 FAR 的平均門檻）")
    fig.tight_layout()
    save(fig, path)


def fig_self(path, same, cross, thr):
    setup()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    values = np.concatenate([same, cross])
    edges = np.arange(np.floor(min(values.min(), thr) * 20) / 20 - 0.05, 1.0001, 0.025)
    ax.hist([cross, same], bins=edges, stacked=True, color=[BLUE, AQUA], edgecolor="#ffffff", linewidth=1,
            label=[f"不同場合（{cross.size} 對）", f"同一天（{same.size} 對）"])
    ax.axvline(thr, color=INK, lw=1, ls=":")
    ax.annotate("樣板 FAR 0.1% 平均門檻", (thr, 0.97), xycoords=("data", "axes fraction"), rotation=90,
                fontsize=8, color=MUTED, ha="right", va="top")
    ax.set_xlabel("ArcFace cosine 相似度")
    ax.set_ylabel("照片對數")
    ax.set_title("本人照片兩兩相似度")
    ax.legend(loc="upper right", fontsize=9)
    save(fig, path)


# ---------------------------------------------------------------- 報告

def pc(v, d=1):
    return f"{v * 100:.{d}f}%"


def rng_txt(a, fmt):
    return f"{fmt(a['mean'])}（{fmt(a['min'])}–{fmt(a['max'])}）"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def metric_table(blocks):
    """blocks: [(欄名, {指標: {mean,min,max}})]"""
    f4 = lambda v: f"{v:.4f}"   # noqa: E731
    f3 = lambda v: f"{v:.3f}"   # noqa: E731
    spec = [("AUC", "auc", lambda v: f"{v:.5f}"), ("EER", "eer", lambda v: pc(v, 2)),
            ("EER 門檻", "eer_threshold", f3)]
    for f in FARS:
        spec.append((f"TAR@FAR={f * 100:g}%", f"tar@{f:g}", pc))
        spec.append((f"　對應 cosine 門檻", f"thr@{f:g}", f3))
    spec += [("本人最低分", "min_genuine", f4), ("LFW 最高分", "max_impostor", f4)]
    return table(["指標：平均（最小–最大）"] + [b[0] for b in blocks],
                 [[name] + [rng_txt(b[1][key], fmt) for b in blocks] for name, key, fmt in spec])


def write_report(args, ctx):
    photos, used, agg = ctx["photos"], ctx["used"], ctx["agg"]
    n_all, n_used = len(photos), len(used)
    n_groups = len({p["group"] for p in photos})
    failed = [p for p in photos if p["status"] != "納入"]
    multi = [p for p in photos if p["n_faces"] > 1]
    t = agg["template"]
    L = []
    L += ["# 本人照片辨識正確率基準（第一版，草稿）", "",
          f"產出時間：{datetime.now():%Y-%m-%d %H:%M}。課堂、非商業研究用途。本報告由 "
          "`scripts/self_eval/run_self_eval.py` 自動產生，不含任何臉部影像、特徵、原檔名或人名。", ""]

    L += ["## 重點", ""]
    L += [f"- 偵測：{n_all} 張本人照片中 {n_used} 張納入評估，{len(failed)} 張未納入。",
          f"- 樣板平均（{ctx['n_ref']} 張參考，其餘當查詢；{args.splits} 次切分）：AUC "
          f"{t['auc']['mean']:.5f}、EER {pc(t['eer']['mean'], 2)}。",
          "- " + "；".join(f"TAR@FAR={f * 100:g}% = {pc(t[f'tar@{f:g}']['mean'])}"
                           f"（門檻 {t[f'thr@{f:g}']['mean']:.3f}）" for f in FARS) + "。",
          "- 單張參考（同一批切分、逐張當參考再平均）：" +
          "；".join(f"TAR@FAR={f * 100:g}% = {pc(agg['single'][f'tar@{f:g}']['mean'])}" for f in FARS) + "。",
          "- 分數間距（20 次切分的最差情況）：" + "；".join(
              f"{name}的本人最低 {lo:.3f}、LFW 最高 {hi:.3f}" for name, lo, hi in ctx["gaps"]) +
          "。中間這段任何門檻在本批資料上都零錯誤，所以 TAR 100% 分不出各做法好壞，比較要看間距。",
          f"- 最難認的是 {ctx['hardest']['id']}（留一組分數 {ctx['hardest']['logo']:.3f}，"
          f"其餘照片中位數 {ctx['logo_median']:.3f}）。",
          f"- 樣本很小：本人只有 {n_used} 張、{n_groups} 個場合。即使一張都沒認錯，以 {n_used} 張估計，"
          f"漏認率的 95% 上限仍約 {pc(min(1, 3 / n_used), 0)}（rule of three，且照片並非完全獨立，實際更寬）。"
          "這些數字只能說「這批照片認得出來」，不能當系統正確率。", ""]

    lf = ctx["lfw"]
    L += ["## 資料", "",
          table(["項目", "值"], [
              ["本人照片", f"{n_all} 張（{sum(not p['heic'] for p in photos)} jpg、"
                          f"{sum(p['heic'] for p in photos)} HEIC）；拍攝年份 {ctx['years']}"],
              ["場合（EXIF 拍攝日期同一天＝一組）", f"{n_groups} 組；含 2 張以上的組 {ctx['multi_groups']} 個"],
              ["LFW 來源", lf["source"]],
              ["LFW 位置", "`~/Datasets/lfw/`（`lfw.tgz`＋`extracted/lfw/`）"],
              ["LFW 影像／人數", f"{lf['images']:,}／{lf['people']:,}（預期 13,233／5,749，{lf['count_ok']}）"],
              ["lfw.tgz sha256", f"`{lf['sha']}`（{lf['sha_ok']}）"],
              ["LFW 占用", lf["size"]],
              ["下載前後可用空間", lf["disk"]],
              ["LFW 偵測到的臉", f"{lf['faces']:,} 張臉，來自 {lf['with_face']:,} 張影像；"
                              f"{lf['images'] - lf['with_face']:,} 張影像偵測不到臉"],
          ]), ""]

    L += ["## 方法", "",
          f"- 模型：InsightFace buffalo_l（SCRFD `det_10g` 偵測＋ArcFace `w600k_r50` 512 維特徵），"
          f"偵測輸入 {args.det_size}、門檻 {args.det_thresh}，provider `{args.provider}`。"
          "照片先依 EXIF 轉正；HEIC 用 `sips` 轉暫存 jpg，跑完即刪。",
          f"- 挑主人的臉：先用「只有一張臉且臉框佔畫面最大」的照片（{ctx['seed_id']}）當初始樣板，"
          f"每張照片取跟它最像的臉；最高分仍低於 {MIN_OWNER_COS} 者不納入。其他臉的特徵不存檔。",
          f"- 切分：同一天的照片只會在同一邊。依年份輪流抽場合當參考，湊 {ctx['n_ref']} 張（約 1/3）；"
          f"固定種子 {args.seed}，{args.splits} 次中有 {ctx['unique_splits']} 種不同組合。",
          "- 樣板＝參考特徵（單位向量）取平均再正規化。同人分數＝樣板與其餘本人照片的 cosine；"
          "不同人分數＝樣板與 LFW **所有偵測到的臉**（含背景人臉）的 cosine。",
          "- 單張參考＝同一切分裡每張參考照各自當參考算指標，再取平均；下表的最小–最大是 20 次切分之間的範圍。",
          "- TAR@FAR：門檻取讓 LFW 超過門檻比例不高於目標值的分數；接受條件 cos > 門檻。"
          "EER 在兩分布完全分開時記 0，門檻取兩邊極值中點。", ""]

    L += ["## 1:1 驗證結果", "", metric_table([("樣板平均", agg["template"]), ("單張參考", agg["single"])]), ""]
    sep = ctx["separable"]
    L += [f"- 樣板平均在 {sep}/{args.splits} 次切分中，本人分數與 LFW 分數完全分開（沒有重疊）。",
          f"- 最差的一張單張參考（所有切分裡）：TAR@FAR=0.1% = {pc(ctx['worst_single'])}；"
          f"最好 = {pc(ctx['best_single'])}。",
          f"- FAR=0.01% 只對應約 {int(lf['faces'] * 0.0001)} 張 LFW 臉，門檻由極少數樣本決定，不穩定。", "",
          "![ROC](fig_roc.png)", "", "![分數分布](fig_scores.png)", ""]
    L += ["對照：不同人只用每張 LFW 影像最靠中央的一張臉（排除背景人臉）", "",
          metric_table([("樣板平均", ctx["agg_central"]["template"]), ("單張參考", ctx["agg_central"]["single"])]), ""]

    L += ["## 敏感度檢查", ""]
    rows = []
    for name, m, note in ctx["sensitivity"]:
        rows.append([name, note] + [f"{pc(m[f'tar@{f:g}'])}（{m[f'thr@{f:g}']:.3f}）" for f in FARS]
                    + [f"{m['min_genuine']:.3f}"])
    L += [table(["做法（樣板平均）", "參考／查詢"] + [f"TAR@{f * 100:g}%（門檻）" for f in FARS] + ["本人最低分"], rows), ""]

    L += ["## 本人照片之間的 cosine", "",
          table(["照片對", "對數", "最小", "P25", "中位數", "P75", "最大"],
                [[name, v.size] + [f"{x:.3f}" for x in np.percentile(v, [0, 25, 50, 75, 100])] if v.size
                 else [name, 0] + ["—"] * 5 for name, v in ctx["pairs"]]), "",
          "![本人照片相似度](fig_self_similarity.png)", ""]

    L += ["## LFW 最像主人的前 10 個分數", "",
          f"樣板＝全部 {n_used} 張納入照片的平均（沒有切分，僅供看誤認的尾端）。不顯示人名與影像。", "",
          table(["名次"] + [str(k) for k in range(1, 11)],
                [["cosine"] + [f"{x:.4f}" for x in ctx["top10"]]]), "",
          f"20 次切分的參考樣板中，任一 LFW 臉拿到的最高分是 {t['max_impostor']['max']:.4f}；"
          f"單張參考時各切分平均最高分 {agg['single']['max_impostor']['mean']:.4f}。", ""]

    L += ["## 逐張偵測與分數", "",
          "「留一組分數」＝以其他場合全部照片的平均樣板比對這張。「與初始樣板」中種子照片自己是 1。"
          "臉框為轉正後原圖像素。", ""]
    rows = []
    for p in photos:
        if p["status"] == "納入":
            rows.append([p["id"] + ("★" if p["is_seed"] else ""), p["group"], p["year"], p["n_faces"],
                         f"{p['det_score']:.3f}", f"{p['box_w']:.0f}×{p['box_h']:.0f}",
                         pc(p["box_h"] / p["height"]), f"{p['roll']:+.0f}°", f"{p['seed_cos']:.3f}",
                         "—" if p["second_cos"] is None else f"{p['second_cos']:.3f}",
                         f"{p['logo']:.3f}", pc(p["as_single"])])
        else:
            rows.append([p["id"], p["group"], p["year"], p["n_faces"]] + ["—"] * 8)
    L += [table(["編號", "場合", "年", "臉數", "偵測分數", "臉框", "臉高／圖高", "傾斜", "與初始樣板",
                 "次高臉", "留一組分數", "當單張參考時 TAR@0.1%*"], rows), "",
          "★ 初始樣板照片。*以這張當唯一參考、其他場合的本人照片當查詢。", ""]

    L += ["## 偵測失敗與未納入", ""]
    if not failed:
        L += [f"無：{n_all} 張都在偵測輸入 {args.det_size}、門檻 {args.det_thresh} 下找到臉，"
              f"且挑到的臉與初始樣板 cosine ≥ {MIN_OWNER_COS}。", ""]
    for p in failed:
        if p["status"] == "偵測失敗":
            ok = [f"輸入 {s}／門檻 {th} 找到 {n} 張臉" for s, th, n in p["rescue"] if n]
            why = (f"基準設定（{args.det_size}／{args.det_thresh}）偵測不到臉。"
                   + ("診斷：" + "；".join(ok) + "（未納入評估）。" if ok else "換輸入尺寸或降門檻仍偵測不到。")
                   + "確切原因（角度、遮擋、距離）需主人看原圖判斷。")
        else:
            why = (f"偵測到 {p['n_faces']} 張臉，但最像初始樣板的一張只有 {p['seed_cos']:.3f}"
                   f"（< {MIN_OWNER_COS}），無法確認是主人，未存特徵。")
        L += [f"- {p['id']}：{why}"]
    if failed:
        L += ["", "未納入的照片不在上面的 TAR 分母裡；端到端（含偵測／挑臉失敗）的通過率會是 "
              f"TAR × {n_used}/{n_all} 左右。", ""]
    if multi:
        L += ["多人照片：" + "、".join(p["id"] for p in multi) + "。挑臉用的是模型相似度本身，"
              "分差大時選錯的可能性低，但沒有人工看圖確認（照片不送到任何外部服務，包含產生本程式的 AI）。", ""]
    else:
        L += ["所有照片基準設定下最多偵測到一張臉。照片沒有經過人工或外部服務看圖確認。", ""]

    L += ["## 限制", "",
          "1. LFW 以西方名人新聞照為主，亞洲臉比例低。主人若是亞洲臉，跟同族裔、同年齡層、同性別的陌生人比，"
          "誤認率很可能被**低估**，這裡的門檻不能直接拿去上線。",
          f"2. 本人照片只有 {n_all} 張、{n_groups} 個場合；每次切分的查詢只有 {n_all - ctx['n_ref']} 張左右，"
          "TAR 的最小刻度約 9 個百分點，20 次切分彼此高度重疊，範圍不是信賴區間。",
          f"3. 場合只用日期分組；相鄰日期（例如同一趟行程）仍可能很像，敏感度表的「7 天內併組」就是在看這件事。",
          "4. 本人照片多半是自己挑過的清楚照片；沒有涵蓋低解析度、壓縮、側臉、遮擋、濾鏡、截圖等"
          "實際外流或盜用影像常見的情況。",
          "5. 挑主人臉與評分用同一個模型，若合照挑錯人或挑到偏像的臉，會有選擇偏差。",
          "6. LFW 是清楚、正面為主的 250×250 影像，跟網路上抓到的影像分布不同；LFW 內也有少量已知重複與標記錯誤。",
          "7. 這是 1:1 驗證（單一主人）。若改成在大量影像裡搜尋，比對次數愈多，累積誤認數愈高（約 FAR × 比對臉數）。", ""]

    L += ["## 建議下一步", "",
          "1. 補本人照片到 50 張以上、跨 20 個以上場合，刻意包含側臉、戴口罩／眼鏡、低光、遠距、"
          "壓縮再轉傳、影片截圖。",
          "2. 加以亞洲臉為主的不同人資料（需先確認授權與用途），或經同意的同儕照片；"
          "分族裔、性別、年齡層報 FAR。",
          "3. 加困難的不同人：長相相近的親屬（需本人同意）、換臉／生成影像。",
          "4. 做畫質退化實驗（縮小、JPEG 壓縮、模糊、裁切），看 TAR 在固定門檻下掉多少。",
          "5. 門檻要在另一批沒參與挑選的資料上驗證後才固定。", ""]

    fam = t["thr@0.001"]["mean"]
    L += ["## 待主人決定", "",
          "以下都先用括號內的預設做完，之後要改再重跑。", "",
          f"1. 操作門檻要放多嚴？（暫用 FAR=0.1%，樣板平均門檻約 {fam:.3f}，只當參考值）",
          "2. 要不要補拍或再挑照片，尤其是困難條件？（目前只用現有照片）",
          "3. 亞洲臉的不同人資料要用哪一個、授權是否合乎課堂用途？（目前只用 LFW）",
          f"4. 暫存資料夾裡的本人特徵與編號對照表要保留多久？（目前保留在 `{args.work_dir}`，"
          "重開機或系統清理可能刪掉；要刪直接刪整個資料夾）",
          "5. `~/Datasets/lfw/lfw.tgz` 是否刪掉省空間？（目前保留，供 sha256 核對）"]
    if failed:
        L += [f"6. 請主人確認未納入的照片（{'、'.join(p['id'] for p in failed)}；原檔名對照見暫存資料夾的 "
              "`owner_photo_ids.json`）是否本人、要不要換照片。"]
    L += ["", "## 重跑方式", "",
          "```bash", "cd <專案根目錄>",
          f'"{sys.prefix}/bin/python" -I scripts/self_eval/run_self_eval.py \\',
          f'  --model-root "{args.model_root}" \\', f'  --work-dir "{args.work_dir}"', "```", "",
          "venv 在暫存區，被清掉的話：用 Python 3.11 建新 venv，"
          "`pip install -r scripts/face_eval/requirements.txt pillow`；"
          "不給 `--model-root` 指向的資料夾時，InsightFace 會自動下載 buffalo_l。",
          "LFW 重抓：官方 `http://vis-www.cs.umass.edu/lfw/lfw.tgz`，或 "
          "`https://ndownloader.figshare.com/files/5976018`，解壓到 `~/Datasets/lfw/extracted/`。", "",
          "## 環境", "",
          table(["項目", "值"], [["套件", ctx["versions"]]] +
                [[f"模型 `{k}` sha256", f"`{v}`"] for k, v in ctx["models"].items()]), "",
          "完整數字：`metrics.json`、`splits.csv`。", ""]
    (args.out / "README.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- 主流程

def main():
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.chmod(0o700)
    args.out.mkdir(parents=True, exist_ok=True)

    log("載入模型")
    app = load_app(args.model_root, args.provider, args.det_thresh, [args.det_size])
    models = {n: sha256(args.model_root / "models" / "buffalo_l" / n) for n in ("det_10g.onnx", "w600k_r50.onnx")}

    log("處理本人照片")
    photos = extract_owner(app, args)
    used = [p for p in photos if p["owner"] is not None]
    log(f"本人照片 {len(photos)} 張，納入 {len(used)} 張")
    log("處理 LFW")
    lfw = extract_lfw(app, args, models)

    emb = np.stack([p["owner"] for p in used]).astype(np.float64)
    lfw_emb = lfw["emb"].astype(np.float64)
    central_emb = lfw_emb[lfw["central"]]

    for p in photos:
        p["year"] = p["time"].year if p["time"] else "不明"
    groups = {}
    for j, p in enumerate(used):
        groups.setdefault(p["group"], {"year": str(p["year"]), "members": [], "day": p["day"]})["members"].append(j)
    n_ref = round(len(used) / 3)
    splits = make_splits(groups, n_ref, args.splits, args.seed)
    for ref, query in splits:
        assert not {used[j]["group"] for j in ref} & {used[j]["group"] for j in query}

    log("計算指標")
    rows, kept = evaluate(splits, emb, lfw_emb, keep_scores=True)
    rows_c, _ = evaluate(splits, emb, central_emb)
    keys = [k for k in rows[0]["single"]]
    agg = {kind: {k: aggregate(rows, kind, k) for k in keys} for kind in ("template", "single")}
    agg_c = {kind: {k: aggregate(rows_c, kind, k) for k in keys} for kind in ("template", "single")}

    # 敏感度：併組、跨時期
    def mean_over(sp):
        r, _ = evaluate(sp, emb, lfw_emb)
        return {k: float(np.mean([x["template"][k] for x in r])) for k in keys}, r

    sens = [("同一天一組（主結果）", {k: agg["template"][k]["mean"] for k in keys},
             f"{n_ref}／{len(used) - n_ref}，{args.splits} 次平均")]
    merged, last = {}, None
    for name, g in sorted(groups.items(), key=lambda kv: (kv[1]["day"] or date.max)):
        if last and g["day"] and merged[last]["end"] and (g["day"] - merged[last]["end"]).days <= 7:
            merged[last]["members"] += g["members"]
            merged[last]["end"] = g["day"]
        else:
            merged[name] = {"year": g["year"], "members": list(g["members"]), "end": g["day"]}
            last = name
    if len(merged) < len(groups):
        sp = make_splits(merged, n_ref, args.splits, args.seed)
        m, r = mean_over(sp)
        sizes = sorted({x["n_ref"] for x in r})
        sens.append((f"7 天內併組（{len(groups)}→{len(merged)} 組）", m,
                     f"{'/'.join(map(str, sizes))}／其餘，{args.splits} 次平均"))
    early = [j for j, p in enumerate(used) if isinstance(p["year"], int) and p["year"] <= 2023]
    late = [j for j, p in enumerate(used) if isinstance(p["year"], int) and p["year"] >= 2025]
    if early and late:
        for name, ref, q in (("跨時期：2023 以前當參考", early, late), ("跨時期：2025 以後當參考", late, early)):
            sens.append((name, mean_over([(ref, q)])[0], f"{len(ref)}／{len(q)}，單次"))

    # 本人照片之間
    pairs = list(combinations(range(len(used)), 2))
    sims = np.array([emb[a] @ emb[b] for a, b in pairs])
    same = np.array([used[a]["group"] == used[b]["group"] for a, b in pairs])
    gap = np.array([abs(used[a]["day"].year - used[b]["day"].year)
                    if used[a]["day"] and used[b]["day"] else -1 for a, b in pairs])
    pair_sets = [("全部", sims), ("同一天", sims[same]), ("不同場合", sims[~same]),
                 ("不同場合，同一年", sims[~same & (gap == 0)]),
                 ("相隔 1–2 年（依年份差）", sims[(gap >= 1) & (gap <= 2)]),
                 ("相隔 3 年以上", sims[gap >= 3])]

    imp_all = np.sort(lfw_emb @ unit(emb.mean(0)))
    top10 = [float(x) for x in imp_all[::-1][:10]]

    for p in used:
        p["logo"] = p["as_single"] = None
    for j, p in enumerate(used):
        others = [k for k, q in enumerate(used) if q["group"] != p["group"]]
        p["logo"] = float(emb[j] @ unit(emb[others].mean(0)))
        i = np.sort(lfw_emb @ emb[j])
        p["as_single"] = metrics(emb[others] @ emb[j], i)["tar@0.001"]

    log("畫圖與寫報告")
    fig_roc(args.out / "fig_roc.png", kept, lfw_emb.shape[0])
    fig_scores(args.out / "fig_scores.png", kept, agg)
    fig_self(args.out / "fig_self_similarity.png", sims[same], sims[~same], agg["template"]["thr@0.001"]["mean"])

    archive = args.lfw / "lfw.tgz"
    sha = sha256(archive) if archive.exists() else None
    info_path = args.lfw / "download_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    total = sum(f.stat().st_blocks * 512 for f in args.lfw.rglob("*") if f.is_file())
    free = shutil.disk_usage(args.lfw).free
    lfw_info = {
        "images": lfw["n_images"], "people": lfw["n_people"],
        "faces": int(lfw["emb"].shape[0]), "with_face": int(np.unique(lfw["image_index"]).size),
        "count_ok": "相符" if (lfw["n_images"], lfw["n_people"]) ==
        (LFW_EXPECTED["images"], LFW_EXPECTED["people"]) else "**不相符**",
        "sha": sha or "壓縮檔不存在",
        "sha_ok": "與 scikit-learn `_lfw.py` 記載值相符" if sha == LFW_EXPECTED["sha256"] else "**未核對成功**",
        "source": info.get("source", "未記錄"),
        "size": f"約 {total / 1e6:.0f} MB（磁碟實占）",
        "disk": (f"下載前 {info['free_before_gb']} GB → 解壓後 {info['free_after_gb']} GB"
                 f"（本次產報告時 {free / 1e9:.1f} GB；系統值，會受其他程式與 swap 影響）") if info else f"本次執行時可用 {free / 1e9:.1f} GB",
    }
    from importlib.metadata import version
    versions = "、".join(f"{n} {version(n)}" for n in ("insightface", "onnxruntime", "numpy",
                                                        "opencv-python", "pillow", "matplotlib")
                        if _has(n))

    ctx = {
        "photos": photos, "used": used, "agg": agg, "agg_central": agg_c, "lfw": lfw_info,
        "n_ref": n_ref, "seed_id": next(p["id"] for p in photos if p["is_seed"]),
        "unique_splits": len({tuple(r) for r, _ in splits}),
        "years": "、".join(str(y) for y in sorted({p["year"] for p in photos if isinstance(p["year"], int)})),
        "multi_groups": sum(sum(q["group"] == g for q in photos) > 1 for g in {p["group"] for p in photos}),
        "separable": sum(r["template"]["separable"] for r in rows),
        "worst_single": min(m["tar@0.001"] for r in rows for m in r["single_all"]),
        "best_single": max(m["tar@0.001"] for r in rows for m in r["single_all"]),
        "gaps": [(name, min(m["min_genuine"] for m in ms), max(m["max_impostor"] for m in ms))
                 for name, ms in (("樣板平均", [r["template"] for r in rows]),
                                  ("單張參考", [m for r in rows for m in r["single_all"]]))],
        "hardest": min(used, key=lambda p: p["logo"]),
        "logo_median": float(np.median([p["logo"] for p in used])),
        "sensitivity": sens, "pairs": pair_sets, "top10": top10, "versions": versions, "models": models,
    }
    write_report(args, ctx)

    public = ("id", "group", "year", "status", "n_faces", "is_seed", "det_score", "box_w", "box_h",
              "width", "height", "roll", "seed_cos", "second_cos", "logo", "as_single")
    (args.out / "metrics.json").write_text(json.dumps({
        "args": {"det_size": args.det_size, "det_thresh": args.det_thresh, "provider": args.provider,
                 "splits": args.splits, "seed": args.seed},
        "template": agg["template"], "single": agg["single"], "central_face_only": agg_c,
        "sensitivity": [{"name": n, "metrics": m, "split": s} for n, m, s in sens],
        "owner_pairwise": {n: ([float(x) for x in np.percentile(v, [0, 25, 50, 75, 100])] if v.size else None)
                           for n, v in pair_sets},
        "lfw_top10_full_template": top10, "lfw": lfw_info, "model_sha256": models,
        "photos": [{k: p.get(k) for k in public} for p in photos],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(args.out / "splits.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "reference_ids", "kind"] + keys)
        for r, (ref, _) in zip(rows, splits):
            for kind in ("template", "single"):
                w.writerow([r["split"], " ".join(used[j]["id"] for j in ref), kind] + [r[kind][k] for k in keys])
    log(f"完成：{args.out / 'README.md'}")


def _has(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        version(name)
        return True
    except PackageNotFoundError:
        return False


if __name__ == "__main__":
    main()
