"""err_eval 指標計算：讀特徵快取（公開資料集）與專案既有評估產物，輸出 metrics.json 與 README.md。

不讀本人照片、不開啟任何影像。本人相關的數字（本人樣板對 LFW／FairFace 的分數、36 支換臉片認出率）
只從 results/self_eval_draft/ 的既有產物讀取。
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

import extract as ex

THR = 0.26          # 產品現行單幀門檻
VOTE = 0.10         # 產品現行投票比例
MIN_TRACK = 3
THR_SWEEP = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.311, 0.34, 0.38]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    lo, hi = wilson(int(k), int(n))
    return dict(k=int(k), n=int(n), rate=(k / n if n else None), ci95=[lo, hi],
                rule_of_three_upper=(3 / n if (n and k == 0) else None))


# ---------------------------------------------------------------- 載入
def load_img_set(name):
    with np.load(ex.CACHE / f"{name}.npz") as z:
        d = {k: z[k] for k in z.files}
    d["emb"] = d["emb"].astype(np.float32)
    return d


def central_embs(d):
    """每張影像「中央那張臉」的特徵；回傳 (影像序號陣列, 特徵)。"""
    g = d["central_global"]
    ok = np.where(g >= 0)[0]
    return ok, d["emb"][g[ok]]


# ---------------------------------------------------------------- 階段 1：偵測
def stage1(lfw, ff, coco, dfdc_summary):
    out = {}
    for tag, d in (("LFW", lfw), ("FairFace亞洲臉", ff)):
        n = len(d["n_faces"])
        miss = int(np.sum(d["central"] < 0))
        nofa = int(np.sum(d["n_faces"] == 0))
        out[tag] = dict(
            影像數=n,
            中央臉漏檢=rate(miss, n),
            完全偵測不到臉=rate(nofa, n),
            說明="資料集每張影像的標註臉都在正中央；偵測框沒包含影像中心點，算漏檢。",
        )
    # 掃偵測分數門檻（產品 0.5）：漏檢與誤檢的取捨
    sweep = []
    nco = len(coco["n_faces"])
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        row = {"det_thresh": t}
        for tag, d in (("LFW", lfw), ("FairFace亞洲臉", ff)):
            g = d["central_global"]
            has = g >= 0
            sc = np.where(has, d["score"][np.clip(g, 0, None)], 0)
            row[f"{tag}_漏檢率"] = float(np.mean(~(has & (sc >= t))))
        sc = coco["score"]
        imgs = np.unique(coco["img_of"][sc >= t])
        row["COCO無人像圖_有誤檢的圖數"] = int(len(imgs))
        row["COCO無人像圖_誤檢總數"] = int(np.sum(sc >= t))
        sweep.append(row)
    out["偵測分數門檻掃描"] = sweep
    imgs = np.unique(coco["img_of"])
    out["COCO無人像圖"] = dict(
        影像數=nco,
        有誤檢的影像=rate(len(imgs), nco),
        誤檢總數=int(len(coco["score"])),
        每千張誤檢數=1000 * len(coco["score"]) / nco,
        說明="COCO val2017 中沒有任何 person 標註的影像（抽樣 2000 張）；偵測到的臉視為誤檢。"
             "可能含玩偶、雕像、海報上的臉，所以是「上限」。",
    )
    out["DFDC影片"] = dfdc_summary
    return out


# ---------------------------------------------------------------- 階段 2：單張比對
def build_templates(lfw, lists):
    keys = lists["lfw_keys"]
    idx_of = {k: i for i, k in enumerate(keys)}
    person = np.array([k.split("/")[0] for k in keys])
    ok_img, cemb = central_embs(lfw)
    cpos = {int(i): j for j, i in enumerate(ok_img)}
    templates, meta = [], []
    for n in lists["standins"]:
        picks = [f"{n}/{f}" for f in lists["standin_templates"][n]]
        use = [p for p in picks if idx_of[p] in cpos][:mf_TEMPLATE_PHOTOS]
        if len(use) < mf_TEMPLATE_PHOTOS:
            continue
        v = np.mean([cemb[cpos[idx_of[p]]] for p in use], axis=0)
        templates.append(v / np.linalg.norm(v))
        meta.append((n, set(idx_of[p] for p in use)))
    return np.array(templates, np.float32), meta, person, ok_img, cemb


mf_TEMPLATE_PHOTOS = 6


def stage2(lfw, ff, lists, standin):
    T, meta, person, ok_img, cemb = standin
    res = {}
    # 同人：每個替身身分，其餘有中央臉的照片
    gen = []
    for ti, (n, used) in enumerate(meta):
        sel = [j for j, i in enumerate(ok_img) if person[i] == n and int(i) not in used]
        gen.append(cemb[sel] @ T[ti])
    gen = np.concatenate(gen)
    # 不同人（LFW）：其他身分的所有臉
    img_person = person[lfw["img_of"]]
    imp_lfw = []
    for ti, (n, used) in enumerate(meta):
        m = img_person != n
        imp_lfw.append(lfw["emb"][m] @ T[ti])
    imp_lfw = np.concatenate(imp_lfw)
    c_mask = np.zeros(len(lfw["emb"]), bool)
    c_mask[lfw["central_global"][lfw["central_global"] >= 0]] = True
    imp_lfw_c = []
    for ti, (n, used) in enumerate(meta):
        m = (img_person != n) & c_mask
        imp_lfw_c.append(lfw["emb"][m] @ T[ti])
    imp_lfw_c = np.concatenate(imp_lfw_c)
    # 不同人（FairFace 亞洲臉，跨族裔：樣板是西方名人）
    imp_ff = (ff["emb"] @ T.T).ravel()
    # 亞洲臉對亞洲臉，單張對單張（同族裔最嚴格的情況）；排除同一張影像
    idx = np.array(lists["fairface_anchor_idx"])
    ok_ff, cemb_ff = central_embs(ff)
    anchors = cemb_ff[np.isin(ok_ff, idx)]
    anchor_imgs = ok_ff[np.isin(ok_ff, idx)]
    S = anchors @ ff["emb"].T
    same = anchor_imgs[:, None] == ff["img_of"][None, :]
    S = S[~same]
    # 近乎重複影像（FairFace 有同一人多張或重複圖）：cos>0.9 視為同一人，另列排除後數字
    dup = int(np.sum(S > 0.9))
    S_nodup = S[S <= 0.9]

    def at(arr, t=THR):
        return rate(int(np.sum(arr >= t)), len(arr))

    res["本脚本重測"] = {
        "替身樣板數": int(len(T)),
        "說明": "替身「本人」＝LFW 內 100 位各有 10 張以上照片者，各用 6 張平均成樣板（與既有評估相同做法），"
                "因為本脚本不讀本人照片。判定與產品相同：cosine ≥ 0.26。",
        "同人漏報_LFW替身": dict(**{"漏報": rate(int(np.sum(gen < THR)), len(gen))},
                           分數百分位={f"P{q}": float(np.percentile(gen, q)) for q in (1, 5, 25, 50)}),
        "不同人誤報_LFW所有臉": at(imp_lfw),
        "不同人誤報_LFW中央臉": at(imp_lfw_c),
        "不同人誤報_FairFace亞洲臉_對西方替身樣板": at(imp_ff),
        "不同人誤報_FairFace亞洲臉_單張對單張_同族裔": at(S),
        "不同人誤報_FairFace亞洲臉_單張對單張_排除近重複": at(S_nodup),
        "FairFace單張對單張_分數>0.9的近重複對數": dup,
        "最高分": dict(LFW=float(imp_lfw.max()), FairFace跨族裔=float(imp_ff.max()), FairFace單對單=float(S.max())),
    }
    sweep = []
    for t in THR_SWEEP:
        sweep.append(dict(thr=t, 同人漏報_LFW替身=float(np.mean(gen < t)),
                          LFW誤報=float(np.mean(imp_lfw >= t)),
                          FairFace跨族裔誤報=float(np.mean(imp_ff >= t)),
                          FairFace單對單誤報=float(np.mean(S >= t))))
    res["門檻掃描"] = sweep
    res["_arrays"] = dict(gen=gen, S=S, imp_lfw=imp_lfw)
    return res


# ---------------------------------------------------------------- 階段 3：DFDC 軌跡
def load_dfdc(lists, tag):
    """回傳軌跡清單：每條含 video、emb(L,512)、pos、box 寬、det 分數。"""
    tracks, vids, noface, nframes = [], [], 0, 0
    per_video = {}
    for n in lists["dfdc_videos"]:
        stem = Path(n).stem
        f = ex.CACHE / "dfdc" / f"{stem}_{tag}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        nf, nn = int(d["n_frames"]), int(d["n_noface_frames"])
        noface += nn
        nframes += nf
        kept = 0
        for ti in np.unique(d["tid"]):
            m = d["tid"] == ti
            if m.sum() < MIN_TRACK:
                continue
            o = np.argsort(d["pos"][m])
            tracks.append(dict(video=stem, emb=d["emb"][m][o].astype(np.float32), pos=d["pos"][m][o],
                               t=d["t"][m][o], w=(d["box"][m][o][:, 2] - d["box"][m][o][:, 0]),
                               det=d["score"][m][o]))
            kept += 1
        per_video[stem] = kept
        vids.append(stem)
    return tracks, vids, per_video, noface, nframes


def rule_hits(sims, pos, thr, rule):
    """sims: (L,K) 每條軌跡對 K 個樣板的逐幀 cosine；回傳 (K,) 布林。"""
    L = sims.shape[0]
    ok = sims >= thr
    if rule == "frame_median":
        return np.median(sims, axis=0) >= thr
    if rule.startswith("frac_k"):
        k = int(rule[-2:]) / 10.0
        need = max(1, int(math.ceil(k * L - 1e-12)))
        return ok.sum(0) >= need
    if rule == "consec5":
        hit = np.zeros(sims.shape[1], bool)
        for j in range(sims.shape[1]):
            run, best, last = 0, 0, None
            for i in range(L):
                if ok[i, j] and (last is not None and pos[i] == last + 1 and run > 0):
                    run += 1
                elif ok[i, j]:
                    run = 1
                else:
                    run = 0
                last = pos[i] if ok[i, j] else None
                best = max(best, run)
            hit[j] = best >= 5
        return hit
    raise ValueError(rule)


RULES = ["frame_median", "consec5", "track_mean", "frac_k01", "frac_k02", "frac_k03"]


def track_far(tracks, T, thr, rule, video_level=True):
    nT = len(T)
    hits = np.zeros((len(tracks), nT), bool)
    for i, tr in enumerate(tracks):
        if rule == "track_mean":
            m = tr["emb"].mean(0)
            m = m / (np.linalg.norm(m) + 1e-9)
            hits[i] = (T @ m) >= thr
        else:
            hits[i] = rule_hits(tr["emb"] @ T.T, tr["pos"], thr, rule)
    return hits


def stage3(tracks, vids, T, lists):
    out = {}
    if not tracks:
        return out
    hits = track_far(tracks, T, THR, "frac_k01")
    vid_idx = {v: i for i, v in enumerate(vids)}
    vh = np.zeros((len(vids), len(T)), bool)
    for i, tr in enumerate(tracks):
        vh[vid_idx[tr["video"]]] |= hits[i]
    n_pairs_tr = hits.size
    out["產品規則_frac_k01_thr0.26"] = dict(
        軌跡數=len(tracks), 影片數=len(vids), 替身樣板數=len(T),
        軌跡誤報=rate(int(hits.sum()), n_pairs_tr),
        影片誤報=rate(int(vh.sum()), vh.size),
        每百支無關影片誤報支數=100 * float(vh.mean()),
        被誤報的軌跡數_至少一個樣板=int(hits.any(1).sum()),
        被誤報的影片數_至少一個樣板=int(vh.any(1).sum()),
    )
    allsims = np.concatenate([(t["emb"] @ T.T).ravel() for t in tracks])
    fr = float(np.mean(allsims >= THR))
    out["幀層級誤報率_替身樣板"] = fr
    out["軌跡相對幀的放大倍數"] = (float(hits.mean()) / fr) if fr > 0 else None
    # 軌跡層級不同規則 × 門檻
    tab = []
    for rule in RULES:
        for thr in (0.26, 0.30, 0.311, 0.34):
            h = track_far(tracks, T, thr, rule)
            tab.append(dict(rule=rule, thr=thr, 軌跡誤報率=float(h.mean()), 誤報對數=int(h.sum()),
                            對數=int(h.size)))
    out["規則x門檻_軌跡誤報"] = tab
    # DFDC 有多少獨立身分（粗估）：用軌跡平均特徵做貪婪分群
    means = np.array([t["emb"].mean(0) / (np.linalg.norm(t["emb"].mean(0)) + 1e-9) for t in tracks])
    cent = []
    for m in means:
        if cent and np.max(np.array(cent) @ m) >= 0.5:
            continue
        cent.append(m)
    out["獨立身分粗估"] = dict(說明="軌跡平均特徵貪婪分群，cosine≥0.5 視為同一人（粗估）", 群數=len(cent))
    # 臉寬／偵測分數分層
    w = np.array([np.median(t["w"]) for t in tracks])
    det = np.array([np.median(t["det"]) for t in tracks])
    layers = []
    for lo in (0, 60, 100, 150, 200):
        m = w >= lo
        layers.append(dict(最小臉寬px_720p=lo, 保留軌跡比例=float(m.mean()),
                           軌跡誤報率=float(hits[m].mean()) if m.any() else None, 保留軌跡數=int(m.sum())))
    out["臉寬分層"] = layers
    out["軌跡長度"] = dict(中位數=float(np.median([len(t["emb"]) for t in tracks])),
                        平均=float(np.mean([len(t["emb"]) for t in tracks])))
    out["每支影片平均軌跡數"] = float(len(tracks) / max(1, len(vids)))
    out["_lens"] = [len(t["emb"]) for t in tracks]
    out["_hits_by_track_any"] = None
    return out


def equivalence_check(tracks, T, n=300):
    """用產品的 compute_segments_from_tracks 核對本脚本的「軌跡命中」判定，含刻意壓低門檻產生的陽性。"""
    from face_check_app.engine import compute_segments_from_tracks

    rng = np.random.default_rng(20261210)
    bad = tested = pos = 0
    for _ in range(n):
        i = int(rng.integers(len(tracks)))
        j = int(rng.integers(len(T)))
        thr = THR if rng.random() < 0.5 else float(rng.choice([0.0, 0.05, 0.10]))
        tr = tracks[i]
        sims = tr["emb"] @ T[j]
        obs = [dict(pos=int(p), t=float(t), frame_idx=int(p), box=np.array([0, 0, 1, 1], np.float32), sim=float(s))
               for p, t, s in zip(tr["pos"], tr["t"], sims)]
        segs, _ = compute_segments_from_tracks([obs], duration_s=float(tr["t"].max()) + 1, fps=5.0, suspect_thr=thr,
                                               high_thr=max(thr, 0.31), vote_ratio=VOTE, min_track_len=MIN_TRACK)
        mine = bool(rule_hits(tr["emb"] @ T[j:j + 1].T, tr["pos"], thr, "frac_k01")[0])
        tested += 1
        pos += int(mine)
        bad += int(mine != (len(segs) > 0))
    return dict(核對次數=tested, 其中命中=pos, 不一致=bad)


# ---------------------------------------------------------------- 既有產物（本人相關數字）
def read_existing(root: Path):
    d = root / "results" / "self_eval_draft"
    rows = list(csv.DictReader(open(d / "swap_v5_rules.csv", newline="")))
    pv = list(csv.DictReader(open(d / "swap_v5_per_video.csv", newline="")))
    m1 = json.loads((d / "metrics.json").read_text())
    ma = json.loads((d / "asian_metrics.json").read_text())

    def pick(model, rule, op):
        for r in rows:
            if r["model"] == model and r["rule"] == rule and r["op"] == op:
                return r
        raise KeyError((model, rule, op))

    ex_ = {}
    for rule in ("frame_median", "consec5", "track_mean_emb", "frac_k01", "frac_k02", "frac_k03"):
        r = pick("X", rule, "asian_01")
        ex_[rule] = dict(
            門檻=float(r["threshold"]),
            DFDC軌跡誤報_720=(int(r["dfdc_track_fp_cnt"]), float(r["dfdc_track_fpr"])),
            DFDC軌跡誤報率_480=float(r["dfdc_480_track_fpr"]), DFDC軌跡誤報率_360=float(r["dfdc_360_track_fpr"]),
            亞洲臉單臉誤報=float(r["asian_single_face_far"]),
            B認出=[(int(r["B_clean_720_vid_hits"]), int(r["B_clean_720_n"])),
                  (int(r["B_crf28_480_vid_hits"]), int(r["B_crf28_480_n"])),
                  (int(r["B_crf35_360_vid_hits"]), int(r["B_crf35_360_n"]))],
            A認出=[(int(r["A_clean_720_vid_hits"]), int(r["A_clean_720_n"])),
                  (int(r["A_crf28_480_vid_hits"]), int(r["A_crf28_480_n"])),
                  (int(r["A_crf35_360_vid_hits"]), int(r["A_crf35_360_n"]))],
        )
    # 其他模型／門檻列（供方案估計）
    others = []
    for r in rows:
        if r["op"] in ("asian_01", "asian_1", "dfdc_fpr1") and r["rule"] in ("frac_k01",):
            others.append(dict(model=r["model"], op=r["op"], 門檻=float(r["threshold"]),
                               亞洲臉單臉誤報=float(r["asian_single_face_far"]),
                               DFDC軌跡誤報=float(r["dfdc_track_fpr"]),
                               B認出率=[int(r["B_clean_720_vid_hits"]) / int(r["B_clean_720_n"]),
                                    int(r["B_crf28_480_vid_hits"]) / int(r["B_crf28_480_n"]),
                                    int(r["B_crf35_360_vid_hits"]) / int(r["B_crf35_360_n"])]))
    # 本人樣板：由 v1 metrics.json 讀「本人最低分」與 LFW 最高分（20 次切分）
    tpl = m1["template"]
    own = dict(本人最低分_各切分最小=tpl["min_genuine"]["min"], 本人最低分_平均=tpl["min_genuine"]["mean"],
               LFW最高分_各切分最大=tpl["max_impostor"]["max"], 每切分查詢數=tpl["n_genuine"]["mean"],
               亞洲臉非本人最高分_各切分最大=ma["groups_all_faces"]["asian_only"].get("max_impostor", {}).get("max") if isinstance(ma["groups_all_faces"]["asian_only"].get("max_impostor"), dict) else None)
    per_target = [dict(影片=p["video"], 群=p["group"], 方向=p["orientation"], 臉寬_720p=float(p["face_w_720_med"]),
                       B_720=float(p["B_720_best_asian01"]), B_480=float(p["B_480_best_asian01"]),
                       B_360=float(p["B_360_best_asian01"])) for p in pv]
    return dict(規則表=ex_, 其他模型與門檻=others, 本人樣板=own, 逐目標影片=per_target)


def _find(obj, key):
    """在巢狀 dict 找 key 的 min／max 之類欄位；找不到回傳 None。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                return v
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


def compute_and_write(man, out_dir: Path, root: Path):
    from report import write_all

    write_all(man, out_dir, root, globals())
