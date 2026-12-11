"""把 metrics.py 的各階段結果組成 metrics.json，並依結果寫 README.md。"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

import extract as ex
import metrics as M


def binom_tail(L, p, need):
    """P(X >= need)，X~Binom(L,p)。"""
    s = 0.0
    for k in range(need, L + 1):
        s += math.comb(L, k) * p ** k * (1 - p) ** (L - k)
    return s


def collect(man, root: Path):
    lists = man["lists"]
    lfw = M.load_img_set("lfw")
    ff = M.load_img_set("fairface_asian")
    coco = M.load_img_set("coco_nonperson")
    standin = M.build_templates(lfw, lists)
    T = standin[0]

    tr720, v720, pv720, nof720, nfr720 = M.load_dfdc(lists, "720")
    tr360, v360, pv360, nof360, nfr360 = M.load_dfdc(lists, "360")
    dfdc_summary = {
        "720p": dict(影片數=len(v720), 取樣幀數=nfr720,
                     無臉幀比例=rate_(nof720, nfr720),
                     沒有長度3以上軌跡的影片=int(sum(1 for v in v720 if pv720[v] == 0)),
                     說明="DFDC 影片幾乎每一幀都有臉，所以『無臉幀比例』是漏檢的上限（含真的沒臉、側臉、遮擋）。"),
        "360p副本": dict(影片數=len(v360), 取樣幀數=nfr360, 無臉幀比例=rate_(nof360, nfr360)),
    }
    s1 = M.stage1(lfw, ff, coco, dfdc_summary)
    s2 = M.stage2(lfw, ff, lists, standin)
    s3_720 = M.stage3(tr720, v720, T, lists)
    s3_360 = M.stage3(tr360, v360, T, lists)
    eq = M.equivalence_check(tr720, T)
    existing = M.read_existing(root)
    return dict(s1=s1, s2=s2, s3_720=s3_720, s3_360=s3_360, eq=eq, existing=existing,
                n_standin=len(T), tr720=tr720, tr360=tr360)


def rate_(k, n):
    return M.rate(k, n)


def strip_private(o):
    if isinstance(o, dict):
        return {k: strip_private(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [strip_private(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def write_all(man, out_dir: Path, root: Path, _unused=None):
    C = collect(man, root)
    s1, s2, s3, s3b, ex_ = C["s1"], C["s2"], C["s3_720"], C["s3_360"], C["existing"]
    arr = s2["_arrays"]
    S, gen = arr["S"], arr["gen"]
    lens = s3.get("_lens", [])

    # ---- 階段 4 與「亞洲臉同族裔」推算
    sw = s2["門檻掃描"]
    p_f = {r["thr"]: r["FairFace單對單誤報"] for r in sw}
    tracks_per_video = s3.get("每支影片平均軌跡數", 1.0)

    def asian_track_bracket(p):
        q_iid = float(np.mean([binom_tail(L, p, max(1, math.ceil(VOTE_ * L - 1e-12))) for L in lens])) if lens else None
        amp = s3.get("軌跡相對幀的放大倍數")
        return dict(幀獨立假設_下限=q_iid, 整段完全相關_p=p,
                    用DFDC放大倍數推算=(p * amp if amp else None), DFDC放大倍數=amp)

    VOTE_ = M.VOTE
    s4 = {}
    ref = s3["產品規則_frac_k01_thr0.26"]
    s4["DFDC實測_替身樣板"] = dict(每百支無關影片誤報支數=ref["每百支無關影片誤報支數"],
                             影片誤報=ref["影片誤報"])
    br = asian_track_bracket(p_f[0.26])
    q_main = br["用DFDC放大倍數推算"] if br["用DFDC放大倍數推算"] is not None else br["整段完全相關_p"]
    s4["亞洲臉同族裔推算"] = dict(
        單張對單張幀誤報=p_f[0.26], 軌跡誤報推算=br, 每支影片平均軌跡數=tracks_per_video,
        每百支無關影片誤報支數_推算=100 * (1 - (1 - q_main) ** tracks_per_video),
        說明="沒有實測：FairFace 沒有身分標籤。做法＝單張對單張幀誤報 × DFDC 上『軌跡命中率÷幀命中率』的放大倍數。")
    s4["既有報告亞洲臉軌跡誤報粗估"] = 0.007

    # ---- 方向評估（各方向對「誤報」與「漏報」的相對變化）
    base_fa = p_f[0.26]
    base_miss_owner = 1 - ex_["規則表"]["frac_k01"]["B認出"][2][0] / ex_["規則表"]["frac_k01"]["B認出"][2][1]
    directions = []
    # 方向 1：投票規則
    for rule in ("frame_median", "consec5", "track_mean_emb", "frac_k01", "frac_k02", "frac_k03"):
        r = ex_["規則表"][rule]
        directions.append(dict(方向="1 投票規則", 做法=rule, 亞洲臉單臉誤報=r["亞洲臉單臉誤報"],
                               DFDC軌跡誤報=r["DFDC軌跡誤報_720"][1],
                               B漏報_720_480_360=[1 - a / b for a, b in r["B認出"]]))
    # 方向 2：提高單幀門檻（只能估誤報；漏報要用本人樣板重跑，本輪不能讀本人照片）
    thr_rows = []
    for r in sw:
        thr_rows.append(dict(thr=r["thr"], FairFace單對單誤報=r["FairFace單對單誤報"], LFW替身漏報=r["同人漏報_LFW替身"]))
    # 方向 3：拒答區間
    bands = []
    for lo, hi in ((0.20, 0.32), (0.22, 0.30), (0.24, 0.28)):
        bands.append(dict(區間=[lo, hi],
                          不同人落在區間比例_FairFace單對單=float(np.mean((S >= lo) & (S < hi))),
                          不同人在門檻以上且落在區間內_占全部誤報比例=float(np.sum((S >= 0.26) & (S < hi)) / max(1, np.sum(S >= 0.26))),
                          同人落在區間比例_LFW替身=float(np.mean((gen >= lo) & (gen < hi))),
                          同人漏報中落在區間內_占全部漏報比例=float(np.sum((gen >= lo) & (gen < 0.26)) / max(1, np.sum(gen < 0.26)))))
    # 方向 4：限制適用情境（臉寬）— 用 9 支目標影片的臉寬與認出率
    tg = ex_["逐目標影片"]
    dom = []
    for wmin in (0, 90, 100, 140):
        for dbl in (False, True):
            sel = [t for t in tg if t["臉寬_720p"] >= wmin and (not dbl or "雙人" not in t["方向"])]
            if sel:
                dom.append(dict(最小臉寬=wmin, 排除雙人=dbl, 目標影片數=len(sel),
                                B認出率_720_480_360=[float(np.mean([t[k] for t in sel])) for k in ("B_720", "B_480", "B_360")]))
    # 方向 5：多模型（既有報告）
    multi = [o for o in ex_["其他模型與門檻"]]

    metrics = dict(
        產生時間=time.strftime("%Y-%m-%d %H:%M:%S"),
        manifest=dict(seed=man["manifest"]["seed"], counts=man["manifest"]["counts"], sha256=man["manifest"]["list_sha256"]),
        階段1_偵測=s1, 階段2_單張比對=s2, 階段3_DFDC軌跡_720p=s3, 階段3_DFDC軌跡_360p副本=s3b,
        軌跡判定與產品函式核對=C["eq"], 既有產物讀數=ex_,
        階段4_整體=s4,
        方案試算=dict(投票規則=directions, 門檻掃描=thr_rows, 拒答區間=bands, 限制情境=dom, 多模型與其他操作點=multi),
    )
    metrics = strip_private(metrics)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    from readme import write_readme

    write_readme(metrics, out_dir)
    ex.log("寫出", out_dir / "metrics.json")
