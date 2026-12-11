"""漏檢代理指標、主角臉追蹤、身分比對 ROC、FAKE 對原片比較、參數掃描彙整。

只讀暫存的 .npz；輸出只有數字（不含影格、臉部裁切、特徵向量）。
"""

from collections import Counter
from itertools import product

import numpy as np

from common import config_key

FARS = (0.01, 0.001)


# ---------------------------------------------------------------- 基本工具

def unit(v):
    return v / np.linalg.norm(v)


def dist_stats(values):
    a = np.asarray(values, np.float64)
    if a.size == 0:
        return None
    q = np.percentile(a, [1, 5, 25, 50, 75, 95, 99])
    return {"n": int(a.size), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
            **{f"p{p}": float(v) for p, v in zip((1, 5, 25, 50, 75, 95, 99), q)}}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- 視圖與追蹤

class View:
    """一支影片在某組設定（短邊、det_size、門檻、抽幀率）下的偵測結果。"""

    def __init__(self, rec, short, det, thresh, fps):
        key = config_key(short, det)
        self.rec, self.key = rec, key
        self.positions = np.flatnonzero(rec[f"in_fps{fps:g}"])
        wanted = np.zeros(len(rec["frame_index"]), bool)
        wanted[self.positions] = True
        pos = rec[f"{key}_pos"]
        keep = (rec[f"{key}_score"] >= thresh) & wanted[pos]
        self.face_ids = np.flatnonzero(keep)
        self.pos = pos[self.face_ids]
        self.bbox = rec[f"{key}_bbox"][self.face_ids]
        self.score = rec[f"{key}_score"][self.face_ids]
        self.emb = rec[f"{key}_emb"][self.face_ids]
        self.time = rec["frame_index"] / rec["info"]["source_fps"]
        self.n_frames = len(self.positions)
        self.counts = np.array([(self.pos == p).sum() for p in self.positions])
        self._tracks = None

    @property
    def noface_ratio(self):
        return float((self.counts == 0).mean())

    @property
    def multi_ratio(self):
        return float((self.counts >= 2).mean())

    def tracks(self, max_gap_s=1.5):
        """只用框的空間位置串接（不用辨識特徵，避免用被評估的模型挑資料）。

        回傳 list[list[face index]]，第 0 條是主角臉（框面積總和最大，含合併回來的斷軌）。
        """
        if self._tracks is not None:
            return self._tracks
        tracks = []
        for p in self.positions:
            t = self.time[p]
            here = np.flatnonzero(self.pos == p)
            cand = []
            for ti, tr in enumerate(tracks):
                last = tr[-1]
                if t - self.time[self.pos[last]] > max_gap_s:
                    continue
                a = self.bbox[last]
                for f in here:
                    b = self.bbox[f]
                    overlap = iou(a, b)
                    size = max(a[2] - a[0], a[3] - a[1])
                    dist = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
                    ratio = (b[2] - b[0]) / max(a[2] - a[0], 1e-6)
                    if overlap >= 0.2:
                        cand.append((1 + overlap, ti, int(f)))
                    elif dist < 0.6 * size and 0.5 < ratio < 2:
                        cand.append((1 - dist / size, ti, int(f)))
            used_t, used_f = set(), set()
            for _, ti, f in sorted(cand, reverse=True):
                if ti not in used_t and f not in used_f:
                    tracks[ti].append(f)
                    used_t.add(ti)
                    used_f.add(f)
            # 低抽幀率時一步可能移動超過一個臉寬：畫面只有一張臉、也只有一條活著的軌跡就直接接上
            alive = [ti for ti, tr in enumerate(tracks) if t - self.time[self.pos[tr[-1]]] <= max_gap_s]
            if len(here) == 1 and len(alive) == 1 and not used_f:
                tracks[alive[0]].append(int(here[0]))
                used_f.add(int(here[0]))
            tracks.extend([int(f)] for f in here if int(f) not in used_f)

        def area(ids):
            b = self.bbox[ids]
            return float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).sum())

        tracks.sort(key=area, reverse=True)
        if tracks:
            main, rest = list(tracks[0]), []
            for tr in tracks[1:]:
                mb, ob = self.bbox[main], self.bbox[tr]
                mc = np.median((mb[:, :2] + mb[:, 2:]) / 2, axis=0)
                oc = np.median((ob[:, :2] + ob[:, 2:]) / 2, axis=0)
                mw = np.median(mb[:, 2] - mb[:, 0])
                ow = np.median(ob[:, 2] - ob[:, 0])
                disjoint = not set(self.pos[main]) & set(self.pos[tr])
                if disjoint and np.linalg.norm(mc - oc) < mw and 0.67 < ow / mw < 1.5:
                    main.extend(tr)
                else:
                    rest.append(tr)
            main.sort(key=lambda f: self.pos[f])
            tracks = [main] + rest
        self._tracks = tracks
        return tracks

    def primary(self):
        tr = self.tracks()
        return np.array(tr[0] if tr else [], np.int64)

    def largest(self):
        """對照組：每幀直接取面積最大的臉。"""
        picked = []
        for p in self.positions:
            ids = np.flatnonzero(self.pos == p)
            if ids.size:
                b = self.bbox[ids]
                picked.append(ids[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))])
        return np.array(picked, np.int64)

    def cross_frame_cos(self, ids):
        if len(ids) < 2:
            return np.empty(0, np.float32)
        sim = self.emb[ids] @ self.emb[ids].T
        return sim[np.triu_indices(len(ids), 1)]

    def frame_ms(self, short):
        """每幀耗時＝縮放＋偵測＋該門檻以上各臉的對齊與特徵。"""
        r = self.rec
        total = r[f"resize_ms_s{short}"][self.positions].sum() + r[f"{self.key}_det_ms"][self.positions].sum()
        total += r[f"{self.key}_emb_ms"][self.face_ids].sum()
        return float(total / self.n_frames)


# ---------------------------------------------------------------- 偵測漏檢（代理指標）

def detection_analysis(records, labels, groups_of, base, thresholds):
    rows, views = [], {}
    for name, rec in records.items():
        v = View(rec, base["short"], base["det"], base["thresh"], base["fps"])
        views[name] = v
        primary = v.primary()
        rows.append({
            "video": name, "label": labels[name], "original": groups_of[name],
            "frames": v.n_frames, "noface_frames": int((v.counts == 0).sum()),
            "noface_ratio": v.noface_ratio, "multi_face_frames": int((v.counts >= 2).sum()),
            "multi_face_ratio": v.multi_ratio, "max_faces": int(v.counts.max()),
            "primary_frames": len(primary), "primary_miss_ratio": 1 - len(primary) / v.n_frames,
            "tracks": len(v.tracks()),
            "det_score_median": float(np.median(v.score)) if v.score.size else None,
            "face_width_px_median": float(np.median(v.bbox[:, 2] - v.bbox[:, 0])) if v.score.size else None,
            "luma_mean": float(rec["luma"][v.positions].mean()),
            "sharpness_median": float(np.median(rec["sharpness"][v.positions])),
            "expected_face": bool(v.noface_ratio < 0.5),
        })

    def summarize(sel, thresh):
        vs = [View(records[r["video"]], base["short"], base["det"], thresh, base["fps"]) for r in sel]
        expected = [v for v in vs if v.noface_ratio < 0.5]
        frames = sum(v.n_frames for v in expected)
        miss = sum(int((v.counts == 0).sum()) for v in expected)
        pmiss = sum(v.n_frames - len(v.primary()) for v in expected)
        all_frames = sum(v.n_frames for v in vs)
        ratios = np.array([v.noface_ratio for v in vs])
        score = np.concatenate([v.score for v in vs]) if vs else np.empty(0)
        return {
            "videos": len(vs), "expected_face_videos": len(expected),
            "excluded_videos": len(vs) - len(expected), "expected_frames": frames,
            "miss_frames": miss, "miss_ratio": miss / frames if frames else None,
            "primary_miss_frames": pmiss, "primary_miss_ratio": pmiss / frames if frames else None,
            "noface_ratio_all_frames": sum(int((v.counts == 0).sum()) for v in vs) / all_frames,
            "multi_face_frame_ratio": sum(int((v.counts >= 2).sum()) for v in vs) / all_frames,
            "videos_with_any_multi_face": int(sum((v.counts >= 2).any() for v in vs)),
            "per_video_noface_bins": {
                "0%": int((ratios == 0).sum()),
                "(0,5%]": int(((ratios > 0) & (ratios <= .05)).sum()),
                "(5%,20%]": int(((ratios > .05) & (ratios <= .2)).sum()),
                "(20%,50%)": int(((ratios > .2) & (ratios < .5)).sum()),
                "[50%,100%]": int((ratios >= .5).sum()),
            },
            "det_score": dist_stats(score),
        }

    summary = {}
    for thresh in thresholds:
        summary[f"{thresh:g}"] = {
            "ALL": summarize(rows, thresh),
            "REAL": summarize([r for r in rows if r["label"] == "REAL"], thresh),
            "FAKE": summarize([r for r in rows if r["label"] == "FAKE"], thresh),
        }
    return rows, summary, views


# ---------------------------------------------------------------- ROC

def roc_metrics(genuine, impostor):
    """分數越高越像同一人；判定規則為 cos > 門檻。AUC 與 TAR 皆用全部分數精確計算。

    不同人配對少於 1/FAR 的 10 倍時，該 FAR 點估不準，回傳 None。
    """
    g = np.sort(np.asarray(genuine, np.float32))
    i = np.sort(np.asarray(impostor, np.float32))
    less = np.searchsorted(i, g, "left")
    ties = np.searchsorted(i, g, "right") - less
    auc = float((less + 0.5 * ties).mean() / i.size)

    def far(t):
        return 1 - np.searchsorted(i, t, "right") / i.size

    def frr(t):
        return np.searchsorted(g, t, "right") / g.size

    lo, hi = -1.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if far(mid) > frr(mid):
            lo = mid
        else:
            hi = mid
    t_eer = hi
    out = {"genuine_pairs": int(g.size), "impostor_pairs": int(i.size), "auc": auc,
           "eer": float((far(t_eer) + frr(t_eer)) / 2), "eer_threshold": float(t_eer),
           "genuine": dist_stats(g), "impostor": dist_stats(i)}
    for target in FARS:
        if i.size * target < 10:
            out[f"far_{target:g}"] = None
            continue
        k = int(np.floor(target * i.size))
        thr = float(i[i.size - 1 - k])
        out[f"far_{target:g}"] = {"threshold": thr, "actual_far": float(far(thr)),
                                  "tar": float(1 - frr(thr))}
    return out


def roc_curve(genuine, impostor):
    g = np.sort(genuine)
    i = np.sort(impostor)
    thr = np.linspace(-0.3, 1.0, 1301)
    far = 1 - np.searchsorted(i, thr, "right") / i.size
    tar = 1 - np.searchsorted(g, thr, "right") / g.size
    return thr, far, tar


def cat(arrays):
    arrays = list(arrays)
    return np.concatenate(arrays) if arrays else np.empty(0, np.float32)


def pair_scores(embs, times=None, min_gap_s=0.0):
    """回傳（每支片的同片跨幀分數, {(a, b): 跨片逐幀分數}）。"""
    genuine, cross = [], {}
    for a, e in enumerate(embs):
        if len(e) >= 2:
            iu = np.triu_indices(len(e), 1)
            s = (e @ e.T)[iu]
            if min_gap_s and times is not None:
                s = s[np.abs(times[a][iu[0]] - times[a][iu[1]]) >= min_gap_s]
        else:
            s = np.empty(0, np.float32)
        genuine.append(s)
    for a in range(len(embs)):
        for b in range(a + 1, len(embs)):
            if len(embs[a]) and len(embs[b]):
                cross[(a, b)] = (embs[a] @ embs[b].T).ravel()
    return genuine, cross


def clusters(templates, tau):
    """樣板 cosine > tau 就連邊，取連通分量；依大小編號（0 最大）。"""
    sim = templates @ templates.T
    parent = list(range(len(templates)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(*np.nonzero(np.triu(sim > tau, 1))):
        parent[find(int(a))] = find(int(b))
    roots = [find(x) for x in range(len(templates))]
    order = [r for r, _ in Counter(roots).most_common()]
    return np.array([order.index(r) for r in roots])


# ---------------------------------------------------------------- 身分比對

def identity_analysis(views, reals, cfg):
    names, embs, times, large = [], [], [], []
    for name in reals:
        v = views[name]
        p = v.primary()
        if len(p) < 2:
            continue
        names.append(name)
        embs.append(v.emb[p])
        times.append(v.time[v.pos[p]])
        large.append(v.emb[v.largest()])
    n = len(names)

    # ---- 身分標籤檢查：不同 REAL 片真的是不同人嗎？----
    tmpl = np.stack([unit(e.mean(axis=0)) for e in embs])
    tsim = tmpl @ tmpl.T
    iu = np.triu_indices(n, 1)
    tau = cfg["cluster_tau"]
    label = clusters(tmpl, tau)
    same = label[iu[0]] == label[iu[1]]
    all_tracks, track_is_primary = [], []
    for name in reals:
        v = views[name]
        for k, tr in enumerate(v.tracks()):
            if len(tr) >= 10:  # 至少持續 2 秒的臉才算
                all_tracks.append(unit(v.emb[tr].mean(axis=0)))
                track_is_primary.append(k == 0)
    all_tracks = np.stack(all_tracks)

    def sizes(lab):
        return [c for _, c in sorted(Counter(lab.tolist()).items())]

    identity = {
        "tau": tau, "video_pairs": int(len(iu[0])),
        "clusters_by_tau": {f"{t:g}": sizes(clusters(tmpl, t)) for t in cfg["cluster_tau_check"]},
        "all_tracks": int(len(all_tracks)),
        "all_tracks_secondary": int(len(all_tracks) - sum(track_is_primary)),
        "all_tracks_clusters_by_tau": {f"{t:g}": sizes(clusters(all_tracks, t)) for t in cfg["cluster_tau_check"]},
        "cluster_sizes": sizes(label),
        "template_cos_same_cluster": dist_stats(tsim[iu][same]),
        "template_cos_cross_cluster": dist_stats(tsim[iu][~same]),
        "template_cos_all_pairs": dist_stats(tsim[iu]),
        "template_cos_values": tsim[iu],
    }
    labels_rows = [{"video": names[k], "pseudo_identity": chr(ord("A") + int(label[k]))} for k in range(n)]

    gen, cross = pair_scores(embs)
    imp_all = cat(cross[k] for k in sorted(cross))
    cross_same = {k: v for k, v in cross.items() if label[k[0]] == label[k[1]]}
    cross_diff = {k: v for k, v in cross.items() if label[k[0]] != label[k[1]]}
    if not cross_diff:
        raise SystemExit("分群後沒有任何不同人配對（樣本太少，或 cluster_tau 太低）")

    # 模型無關的負樣本：同一幀裡的兩張臉必定是不同位置的兩個人（只用 REAL 片）
    same_frame_neg, neg_videos = [], []
    for name in reals:
        v = views[name]
        before = len(same_frame_neg)
        for p in v.positions:
            ids = np.flatnonzero(v.pos == p)
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    same_frame_neg.append(float(v.emb[ids[x]] @ v.emb[ids[y]]))
        if len(same_frame_neg) > before:
            neg_videos.append(name)

    gen_gap, _ = pair_scores(embs, times, min_gap_s=5.0)
    gen_l, cross_l = pair_scores(large)
    variants = {
        "spec_each_video_is_identity": (cat(gen), imp_all),
        "same_video_vs_cross_cluster": (cat(gen), cat(cross_diff.values())),
        "cross_video_vs_cross_cluster": (cat(cross_same.values()), cat(cross_diff.values())),
        "same_video_vs_same_frame_faces": (cat(gen), np.array(same_frame_neg, np.float32)),
        "gap5s_vs_cross_cluster": (cat(gen_gap), cat(cross_diff.values())),
        "largest_face_vs_cross_cluster": (cat(gen_l), cat(v for k, v in cross_l.items() if k in cross_diff)),
    }
    # 把樣板 cosine > t 的影片合併成同一身分：同人＝同身分的所有配對，不同人＝跨身分
    merged = []
    for t in cfg["merge_taus"]:
        lab = clusters(tmpl, t)
        within = [v for (a, b), v in cross.items() if lab[a] == lab[b]]
        between = [v for (a, b), v in cross.items() if lab[a] != lab[b]]
        key = f"merged_gt_{t:g}"
        variants[key] = (cat(gen + within), cat(between))
        merged.append({"variant": key, "tau": t, "identities": int(lab.max()) + 1,
                       "cluster_sizes": sizes(lab), "within_video_pairs": len(within),
                       "between_video_pairs": len(between)})

    results, curves, scores = {}, {}, {}
    for key, (g, i) in variants.items():
        if g.size == 0 or i.size == 0:
            continue
        results[key] = roc_metrics(g, i)
        curves[key] = roc_curve(g, i)
        scores[key] = (g, i)

    # 每支片／每組片對的中位數（和「每支 FAKE 一個值」同粒度）
    medians = {
        "same_video": [float(np.median(s)) for s in gen if s.size],
        "cross_video": [float(np.median(v)) for v in cross_same.values()],
        "cross_cluster": [float(np.median(v)) for v in cross_diff.values()],
    }

    # ---- 參考照片預演 ----
    def pick_refs(ids, k):
        kk = len(ids) if k == 0 else k
        if len(ids) < max(kk, 1):
            return None
        if kk == 1:
            return ids[[len(ids) // 2]]
        return ids[np.linspace(0, len(ids) - 1, kk).round().astype(int)]

    reference = []
    for protocol in ("same_video", "cross_video"):
        for k in cfg["reference_ks"]:
            g, i, used = [], [], 0
            for a in range(n):
                first = np.flatnonzero(times[a] < cfg["split_s"])
                second = np.flatnonzero(times[a] >= cfg["split_s"])
                pool = first if protocol == "same_video" else np.arange(len(embs[a]))
                pick = pick_refs(pool, k)
                if pick is None or (protocol == "same_video" and second.size == 0):
                    continue
                used += 1
                ref = unit(embs[a][pick].mean(axis=0))
                if protocol == "same_video":
                    g.append(embs[a][second] @ ref)
                    i += [embs[b] @ ref for b in range(n) if label[b] != label[a]]
                else:
                    g += [embs[b] @ ref for b in range(n) if b != a and label[b] == label[a]]
                    i += [embs[b] @ ref for b in range(n) if label[b] != label[a]]
            g, i = cat(g), cat(i)
            reference.append({
                "protocol": protocol, "k": "全部" if k == 0 else k, "reference_videos": used,
                "genuine": dist_stats(g), "impostor": dist_stats(i),
                "genuine_frac_above": {f"{t:g}": float((g > t).mean()) for t in cfg["fixed_thresholds"]},
                "impostor_frac_above": {f"{t:g}": float((i > t).mean()) for t in cfg["fixed_thresholds"]},
            })

    return {"identities_assumed_by_spec": n, "skipped_reals": sorted(set(reals) - set(names)),
            "identity_check": identity, "merged_identities": merged, "same_frame_negative_videos": neg_videos,
            "results": results, "reference_preview": reference,
            "per_video_medians": {k: dist_stats(v) for k, v in medians.items()}}, {
        "curves": curves, "scores": scores, "medians": medians, "labels": dict(zip(names, label.tolist())),
        "labels_rows": labels_rows}


# ---------------------------------------------------------------- FAKE 對原片

def fake_analysis(views, groups, thresholds, identity_of):
    """identity_of：REAL 片 → 虛擬身分。用來看假臉有沒有變得像「另一群」的人。"""
    templates = {n: unit(views[n].emb[views[n].primary()].mean(axis=0)) for n in identity_of}
    rows = []
    pooled = {"primary": [], "changed": []}
    for real, fakes in groups.items():
        if real not in views:
            continue
        o = views[real]
        tracks = o.tracks()
        if not tracks:
            continue
        ow, oh = o.rec["info"]["width"], o.rec["info"]["height"]
        for fake in fakes:
            if fake not in views:
                continue
            f = views[fake]
            fw, fh = f.rec["info"]["width"], f.rec["info"]["height"]
            scale = np.array([ow / fw, oh / fh] * 2, np.float32)
            fidx = f.rec["frame_index"][f.pos]
            matched = []
            for ti, tr in enumerate(tracks):
                oi, fi = [], []
                for a in tr:
                    same = np.flatnonzero(fidx == o.rec["frame_index"][o.pos[a]])
                    if same.size:
                        ov = [iou(o.bbox[a], f.bbox[b] * scale) for b in same]
                        best = int(np.argmax(ov))
                        if ov[best] >= 0.3:
                            oi.append(a)
                            fi.append(same[best])
                if len(fi) >= (1 if ti == 0 else 10):
                    same_cos = np.sum(o.emb[oi] * f.emb[fi], axis=1)
                    cross = f.emb[fi] @ o.emb[tr].T
                    o_frames = o.rec["frame_index"][o.pos[tr]]
                    mask = fidx[fi][:, None] != o_frames[None, :]
                    matched.append({"track": ti, "n": len(fi), "track_len": len(tr),
                                    "same": same_cos, "cross": cross[mask]})
            row = {"video": fake, "original": real, "original_tracks_compared": len(matched)}
            primary = next((m for m in matched if m["track"] == 0), None)
            # 「疑似被換的臉」：同幀 cosine 中位數最低的那條軌跡
            changed = min(matched, key=lambda m: float(np.median(m["same"]))) if matched else None
            for label, m in (("primary", primary), ("changed", changed)):
                if m is None or m["cross"].size == 0:
                    row.update({f"{label}_matched_frames": 0, f"{label}_cross_median": None,
                                f"{label}_same_median": None})
                    continue
                row.update({f"{label}_matched_frames": m["n"],
                            f"{label}_cross_median": float(np.median(m["cross"])),
                            f"{label}_same_median": float(np.median(m["same"]))})
                for name, t in thresholds.items():
                    row[f"{label}_frac_frames_above_{name}"] = float((m["cross"] > t).mean())
                pooled[label].append(m["cross"])
            row["changed_is_primary"] = None if changed is None else changed["track"] == 0
            ids = f.primary()
            for column, want_same in (("own_cluster_other_videos", True), ("other_cluster", False)):
                ref = [t for n, t in templates.items()
                       if real in identity_of and n != real and (identity_of[n] == identity_of[real]) == want_same]
                row[f"primary_{column}_median"] = (float(np.median(f.emb[ids] @ np.stack(ref).T))
                                                   if ref and ids.size else None)
            rows.append(row)

    summary = {"fakes": len(rows), "thresholds": thresholds}
    for label in ("primary", "changed"):
        med = np.array([r[f"{label}_cross_median"] for r in rows if r[f"{label}_cross_median"] is not None])
        same = np.array([r[f"{label}_same_median"] for r in rows if r[f"{label}_same_median"] is not None])
        pool = np.concatenate(pooled[label]) if pooled[label] else np.empty(0)
        summary[label] = {
            "videos": int(med.size), "video_cross_median": dist_stats(med),
            "video_same_frame_median": dist_stats(same), "frame_pairs": dist_stats(pool),
            "videos_median_above": {k: float((med > t).mean()) for k, t in thresholds.items()},
            "pairs_above": {k: float((pool > t).mean()) for k, t in thresholds.items()},
        }
        summary[label]["_pool"] = pool
        summary[label]["_medians"] = med
    both = [r for r in rows if r["primary_other_cluster_median"] is not None
            and r["primary_own_cluster_other_videos_median"] is not None]
    for column in ("own_cluster_other_videos", "other_cluster"):
        summary[f"vs_{column}"] = dist_stats([r[f"primary_{column}_median"] for r in both])
    summary["fakes_closer_to_other_cluster"] = int(sum(
        r["primary_other_cluster_median"] > r["primary_own_cluster_other_videos_median"] for r in both))
    summary["same_frame_median_above"] = {
        f"{t:g}": int(sum((r["primary_same_median"] or 0) > t for r in rows)) for t in (0.9, 0.95)}
    summary["changed_is_primary_videos"] = int(sum(bool(r["changed_is_primary"]) for r in rows))
    summary["multi_track_videos"] = int(sum(r["original_tracks_compared"] > 1 for r in rows))
    return rows, summary


# ---------------------------------------------------------------- 參數掃描

def sweep_analysis(records, labels, grid, base, identity_of):
    """identity_of：影片 → 主流程分群得到的虛擬身分（跨片同人指標用）。"""
    names = sorted(records)
    base_views = {n: View(records[n], base["short"], base["det"], base["thresh"], base["fps"]) for n in names}
    expected = [n for n in names if base_views[n].noface_ratio < 0.5]
    reals = [n for n in names if labels[n] == "REAL"]
    rows = []
    for fps, short, det, thresh in product(grid["fps"], grid["short"], grid["det"], grid["thresh"]):
        vs = {n: View(records[n], short, det, thresh, fps) for n in names}
        frames = sum(vs[n].n_frames for n in expected)
        stab = []
        for n in expected:
            s = vs[n].cross_frame_cos(vs[n].primary())
            if s.size:
                stab.append(float(np.median(s)))
        used = [n for n in reals if n in identity_of and len(vs[n].primary()) >= 2]
        _, cross = pair_scores([vs[n].emb[vs[n].primary()] for n in used])
        same_id = cat(v for (a, b), v in cross.items() if identity_of[used[a]] == identity_of[used[b]])
        diff_id = cat(v for (a, b), v in cross.items() if identity_of[used[a]] != identity_of[used[b]])
        ms = [vs[n].frame_ms(short) for n in names]
        per_video = [records[n]["info"]["decode_s"] + vs[n].frame_ms(short) * vs[n].n_frames / 1000 for n in names]
        key = f"s{short}_d{det}"
        rows.append({
            "fps": fps, "short_side": short, "det_size": det, "det_thresh": thresh,
            "videos": len(names), "expected_videos": len(expected), "frames": frames,
            "miss_ratio": sum(int((vs[n].counts == 0).sum()) for n in expected) / frames,
            "primary_miss_ratio": sum(vs[n].n_frames - len(vs[n].primary()) for n in expected) / frames,
            "multi_face_ratio": sum(int((vs[n].counts >= 2).sum()) for n in expected) / frames,
            "faces_per_frame": sum(int(vs[n].counts.sum()) for n in expected) / frames,
            "det_ms_median": float(np.median(np.concatenate(
                [records[n][f"{key}_det_ms"][vs[n].positions] for n in names]))),
            "ms_per_frame_mean": float(np.average(ms, weights=[vs[n].n_frames for n in names])),
            "est_s_per_video_median": float(np.median(per_video)),
            "stability_cos_median": float(np.median(stab)),
            "stability_cos_p10": float(np.percentile(stab, 10)),
            "cross_video_cos_median": float(np.median(same_id)) if same_id.size else None,
            "cross_video_cos_p5": float(np.percentile(same_id, 5)) if same_id.size else None,
            "cross_cluster_cos_p99": float(np.percentile(diff_id, 99)) if diff_id.size else None,
        })
    meta = {"videos": len(names), "reals": len(reals), "expected_videos": len(expected),
            "reals_per_pseudo_identity": dict(sorted(Counter(
                chr(ord("A") + identity_of[n]) for n in reals if n in identity_of).items())),
            "decode_s_median": float(np.median([records[n]["info"]["decode_s"] for n in names]))}
    return rows, meta
