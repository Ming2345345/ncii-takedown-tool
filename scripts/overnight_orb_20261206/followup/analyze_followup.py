"""補驗統計：A、B 在全部驗收負樣本的誤認（扣同源／原始），與第一關＋第二關合併認出率。只讀分數。輸出 followup/followup_summary.json、followup_hits.csv"""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, exp
OUT = exp.OUT; FU = OUT / "followup"
m = exp.manifest(); gal = m["V_gal"]; neg = {x["id"]: x for x in m["V_neg"]}
sel = json.loads((OUT / "selected.json").read_text()); cfgs = {"A": tuple(sel[0]["cfg"]), "B": tuple(sel[1]["cfg"])}
T = 24
# 負樣本分數
def lraw(path):
    ids, s = [], []
    for f in sorted(path.glob("*.npz")):
        z = np.load(f); ids += [str(i) for i in z["ids"]]; s.append(z["s"])
    return ids, np.concatenate(s)
abc_ids, abc = exp.load_raw("acc_neg_ABC"); ao_ids, ao = exp.load_raw("acc_neg_Aonly"); fb_ids, fb = lraw(FU / "raw/fu_neg_B")
S = {"A": (abc_ids + ao_ids, np.concatenate([abc[:, :, 0], ao[:, :, 0]])), "B": (abc_ids + fb_ids, np.concatenate([abc[:, :, 1], fb[:, :, 0]]))}
res = dict(neg_images={k: len(v[0]) for k, v in S.items()}); hits = []
# 同一批圖（A、B 都有）
common = set(S["A"][0]) & set(S["B"][0])
for k in ("A", "B"):
    ids, s = S[k]; cfg = cfgs[k]
    same = np.array([[exp.same_scene(neg[i], g) for g in gal] for i in ids])
    src = np.array([neg[i]["src"] for i in ids]); flag = np.zeros(s.shape, bool)
    for i, j in zip(*np.nonzero((s >= 18) & ~same)):
        v = exp.ncc_overlap(neg[ids[i]], gal[j], cfg); flag[i, j] = v >= 0.8
        hits.append([k, ids[i], neg[ids[i]]["src"], neg[ids[i]]["ref"], gal[j]["id"], gal[j]["ref"], int(s[i, j]), round(v, 3), "疑似同源" if flag[i, j] else "未知(請自己看)"])
    inc = np.array([i in common for i in ids])
    def blk(rows):
        u = ~same & rows[:, None]; d = dict(images=int(rows.sum()), pairs=int(u.sum()))
        for t in (18, 20, 22, 24, 30):
            d[f"ge{t}_raw"] = int(((s >= t) & u).sum()); d[f"ge{t}_unflagged"] = int(((s >= t) & u & ~flag).sum())
        d["max_unflagged"] = int(s[u & ~flag].max()) if (u & ~flag).any() else 0
        return d
    res[k] = dict(all=blk(np.ones(len(ids), bool)), non_dfdc=blk(src != "dfdc"), dfdc=blk(src == "dfdc"),
                  common_all=blk(inc), common_dfdc=blk(inc & (src == "dfdc")), common_non_dfdc=blk(inc & (src != "dfdc")),
                  same_scene_dfdc=dict(pairs=int(same.sum()), ge24=int((s[same] >= 24).sum())))
# 認出率
pid, ps = exp.load_raw("acc_pos"); ps = ps[:, 0, :]
s1 = {}
for p in (OUT / "stage1only_positive.csv", FU / "stage1_rest.csv"):
    if p.exists():
        for r in csv.DictReader(open(p)): s1[r["query"]] = (r["stage1_hit"] == "True", int(r["stage1_wrong"]))
n1 = [i for i, p in enumerate(pid) if p in s1]
res["recall"] = dict(queries=len(pid), stage1_done=len(n1))
for c, k in enumerate(("A", "B")):
    st2 = ps[:, c] >= T; h1 = np.array([s1[pid[i]][0] for i in n1]); h2 = st2[n1]
    res["recall"][k] = dict(stage2_all=float(st2.mean()), stage2_on_stage1_done=float(h2.mean()), stage1_only=float(h1.mean()), combined=float((h1 | h2).mean()),
                           wrong_stage1=int(sum(s1[pid[i]][1] for i in n1)))
    tf = np.array([p.split("|")[1] for p in pid]); res["recall"][k]["by_tf_combined"] = {t: float(np.mean([(s1[pid[i]][0] or st2[i]) for i in n1 if tf[i] == t])) for t in exp.TF}
(FU / "followup_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
with (FU / "followup_hits.csv").open("w") as f:
    w = csv.writer(f); w.writerow("config query_id query_src query_ref gallery_id gallery_ref score ncc_overlap note".split()); w.writerows(hits)
print(json.dumps({k: res[k] for k in ("neg_images", "recall")}, ensure_ascii=False)); 
for k in ("A", "B"):
    for part in ("non_dfdc", "dfdc", "common_dfdc"): print(k, part, {a: b for a, b in res[k][part].items() if a in ("images", "pairs", "ge24_raw", "ge24_unflagged", "max_unflagged")})
