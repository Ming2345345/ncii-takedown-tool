"""驗收組統計（產品 venv）：輸出 acceptance_summary.json / *.csv。只讀 raw 分數。"""
import csv, json, sys
import numpy as np
import exp

OUT = exp.OUT
m = exp.manifest(); gal = m["V_gal"]; neg = {x["id"]: x for x in m["V_neg"]}
sel = json.loads((OUT / "selected.json").read_text()); cfgs = [tuple(x["cfg"]) for x in sel]
THR = [18, 20, 22, 24, 26, 28, 30, 35]
parts = []
for name, cols in (("acc_neg_ABC", list(range(len(cfgs)))), ("acc_neg_Aonly", [0])):
    if (OUT / "raw" / name).exists() and list((OUT / "raw" / name).glob("*.npz")):
        ids, s = exp.load_raw(name); parts.append((ids, s, cols))
pid, ps = exp.load_raw("acc_pos"); ps = ps[:, 0, :]
if (OUT / "selected_D.json").exists():
    sel.append(json.loads((OUT / "selected_D.json").read_text())); cfgs.append(tuple(sel[-1]["cfg"]))
    did, ds = exp.load_raw("accD_pos"); dmap = dict(zip(did, ds[:, 0, 0]))
    ps = np.column_stack([ps, [dmap[p] for p in pid]])
    ids_, s_ = exp.load_raw("accD_neg"); parts.append((ids_, s_, [len(sel) - 1]))
gbyid = {g["id"]: (j, g) for j, g in enumerate(gal)}
same = np.array([[exp.same_scene(neg_i, g) for g in gal] for neg_i in m["V_neg"]])
sidx = {x["id"]: i for i, x in enumerate(m["V_neg"])}

res = {"selected": sel, "configs": []}; hits_rows = []
for c, x in enumerate(sel):
    cfg = cfgs[c]
    ids, mats = [], []
    for pids, s, cols in parts:
        if c in cols: ids += pids; mats.append(s[:, :, cols.index(c)])
    S = np.concatenate(mats); rowsame = same[[sidx[i] for i in ids]]
    src = np.array([neg[i]["src"] for i in ids])
    floor = min(18, x["T"])
    flag = np.zeros(S.shape, bool)
    for i, j in zip(*np.nonzero((S >= floor) & ~rowsame)):
        v = exp.ncc_overlap(neg[ids[i]], gal[j], cfg); flag[i, j] = v >= 0.8
        hits_rows.append([x["tag"], ids[i], neg[ids[i]]["src"], neg[ids[i]]["ref"], gal[j]["id"], gal[j]["ref"], int(S[i, j]), round(v, 3), "疑似同源" if flag[i, j] else "未知(請自己看)"])
    un = ~rowsame
    def block(mask_rows):
        u = un & mask_rows[:, None]
        d = dict(images=int(mask_rows.sum()), pairs=int(u.sum()))
        d["max_all"] = int(S[u].max()) if u.any() else 0
        d["max_unflagged"] = int(S[u & ~flag].max()) if (u & ~flag).any() else 0
        d["by_thr"] = {str(t): dict(pairs_all=int(((S >= t) & u).sum()), pairs_unflagged=int(((S >= t) & u & ~flag).sum()),
                                   images_unflagged=int(((S >= t) & u & ~flag).any(1).sum())) for t in sorted(set(THR + [x["T"]]))}
        return d
    e = dict(tag=x["tag"], cfg=x["cfg"], T=x["T"], unrelated=block(np.ones(len(ids), bool)),
             by_source={s: block(src == s) for s in sorted(set(src))})
    ss = S[rowsame]
    e["same_scene_dfdc"] = dict(pairs=int(rowsame.sum()), ge_T=int((ss >= x["T"]).sum()), ge_24=int((ss >= 24).sum()))
    # 全部組合共同看過的那批圖（公平比較用）
    common = set(parts[0][0]) if parts and len(parts[0][2]) == 3 else set()
    e["unrelated_common"] = block(np.array([i in common for i in ids]))
    tp = ps[:, c]
    base_src = np.array([gbyid[p.split("|")[0]][1]["src"] for p in pid]); tfs = np.array([p.split("|")[1] for p in pid])
    e["positives"] = int(len(tp))
    e["recall"] = {str(t): float((tp >= t).mean()) for t in sorted(set(THR + [x["T"]]))}
    e["recall_by_source_T"] = {s: [int((tp[base_src == s] >= x["T"]).sum()), int((base_src == s).sum())] for s in sorted(set(base_src))}
    e["recall_by_transform_T"] = {t: [int((tp[tfs == t] >= x["T"]).sum()), int((tfs == t).sum())] for t in exp.TF}
    res["configs"].append(e)
    if c == 0:
        res["A_recall_by_transform_24"] = e["recall_by_transform_T"] if x["T"] == 24 else {t: [int((tp[tfs == t] >= 24).sum()), int((tfs == t).sum())] for t in exp.TF}
(OUT / "acceptance_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
with (OUT / "acceptance_hits.csv").open("w") as f:
    w = csv.writer(f); w.writerow("config query_id query_src query_ref gallery_id gallery_ref score ncc_overlap note".split()); w.writerows(hits_rows)
with (OUT / "acceptance_positive_scores.csv").open("w") as f:
    w = csv.writer(f); w.writerow(["base_id", "transform", "base_src"] + [s["tag"] for s in sel])
    for i, p in enumerate(pid):
        b, t = p.split("|"); w.writerow([b, t, gbyid[b][1]["src"], *ps[i]])
for e in res["configs"]:
    u = e["unrelated"]
    print(e["tag"], e["cfg"], "T", e["T"], "imgs", u["images"], "pairs", u["pairs"], "max", u["max_all"], u["max_unflagged"],
          "fp@T", u["by_thr"][str(e["T"])], "fp@24", u["by_thr"]["24"], "recall@T", round(e["recall"][str(e["T"])], 4), "@24", round(e["recall"]["24"], 4))
