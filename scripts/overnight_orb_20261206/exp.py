"""通宵實驗：強化版 ORB 第二關門檻複驗與參數掃描。只用公開資料與程式合成圖，不改產品。
子指令：manifest / verify / tune / select / accept / stage1
"""
import argparse, csv, hashlib, io, json, math, os, random, sys, tempfile, time, zipfile
import concurrent.futures as cf
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/overnight_orb_20261206"
for p in ("scripts/overnight_orb_20261206", "scripts/orb2_validation", "scripts/sscd_eval", "face_check_app"):
    sys.path.insert(0, str(ROOT / p))
import run_phase1_validation as p1
import build_dataset as bd
import photo_orb_features as prod

COCO = Path.home() / "Datasets/coco_val2017_overnight_20261206/val2017.zip"
SEED = 20261206
NF = [500, 1000, 2000]; SIDE = [400, 480, 640]; RATIO = [0.70, 0.75, 0.80]; REPROJ = [3.0, 5.0, 8.0]
GRID = [(n, s, r, e) for n in NF for s in SIDE for r in RATIO for e in REPROJ]
BASE = (1000, 640, 0.75, 5.0)
SKIP = 14
TF = [t[0] for t in bd.TRANSFORM_SPECS]

# ---------- 清單 ----------
def build_manifest():
    import used_fairface as uf
    rng = random.Random(SEED)
    used = uf.used_set()
    with zipfile.ZipFile(p1.FAIRFACE_ZIP) as z:
        info = {i.filename: i for i in z.infolist() if i.filename.endswith(".jpg")}
    crcs = {(info[f].CRC, info[f].file_size) for f in used if f in info}
    ff = []
    for fn in sorted(info):
        s = (info[fn].CRC, info[fn].file_size)
        if fn not in used and s not in crcs:
            crcs.add(s); ff.append(fn)
    rng.shuffle(ff)
    with zipfile.ZipFile(COCO) as z:
        coco = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    rng.shuffle(coco)
    # LFW：舊的 15 位已知人排除；四個角色的人完全不重疊
    rep = json.loads((ROOT / "results/orb2_validation/phase1_results.json").read_text())
    old = {k["ref"].split(":", 1)[1].split("/")[0] for k in rep["known_list"] if k["ref"].startswith("lfw:")}
    people = sorted(d.name for d in p1.LFW_DIR.iterdir() if d.is_dir() and d.name not in old)
    rng.shuffle(people)
    def lfw_one(p): return f"{p}/{sorted(x.name for x in (p1.LFW_DIR/p).glob('*.jpg'))[0]}"
    def lfw_pool(ps, n):
        imgs = [f"{p}/{x.name}" for p in ps for x in sorted((p1.LFW_DIR/p).glob('*.jpg'))]
        rng.shuffle(imgs); return imgs[:n]
    lg_t, lg_v = people[:30], people[30:130]
    rest = people[130:]
    ln_t, ln_v = lfw_pool(rest[:len(rest)//3], 400), lfw_pool(rest[len(rest)//3:], 2500)
    # DFDC：86 支 REAL 以前都碰過，這次只能換時間點
    frames = {}
    with zipfile.ZipFile(p1.DFDC_ZIP) as z, tempfile.TemporaryDirectory() as td:
        meta = json.loads(z.read("dfdc_train_part_0/metadata.json"))
        reals = sorted(k for k, v in meta.items() if v["label"] == "REAL")
        tmp = Path(td) / "c.mp4"
        fdir = OUT / "dfdc_frames"; fdir.mkdir(parents=True, exist_ok=True)
        for c in reals:
            tmp.write_bytes(z.read(f"dfdc_train_part_0/{c}"))
            cap = cv2.VideoCapture(str(tmp)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for fr in (0.45, 0.60, 0.92):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * fr)); ok, b = cap.read()
                if not ok: continue
                h, w = b.shape[:2]; sc = 720 / max(h, w)
                if sc < 1: b = cv2.resize(b, (round(w*sc), round(h*sc)), interpolation=cv2.INTER_AREA)
                name = f"{c[:-4]}_{int(fr*100)}.png"; cv2.imwrite(str(fdir / name), b)
                frames[name] = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32) / 255
            cap.release(); tmp.unlink()
    reps, cl = [], {}
    for name in sorted(frames):
        if not name.endswith("_45.png"): continue
        for i, r in enumerate(reps):
            if np.abs(frames[name] - r).mean() < 0.1: cl[name[:-7]] = i; break
        else:
            cl[name[:-7]] = len(reps); reps.append(frames[name])
    def it(i, src, ref, **kw): return dict(id=i, src=src, ref=ref, **kw)
    def ffi(k, i, fn): return it(f"{k}{i:05d}", "fairface", fn, crop34=(i % 4 == 1))
    def coi(k, i, fn): return it(f"{k}{i:05d}", "coco", fn)
    def syn(k, i, seed): return it(f"{k}{i:05d}", "synthetic", str(seed), tpl=i % 7)
    def lfi(k, i, r): return it(f"{k}{i:05d}", "lfw", r)
    def dfi(k, i, name): return it(f"{k}{i:05d}", "dfdc", name, cluster=cl[name.rsplit('_', 1)[0]])
    m = {}
    m["T_gal"] = ([ffi("TgF", i, f) for i, f in enumerate(ff[:50])] + [coi("TgC", i, f) for i, f in enumerate(coco[:40])]
                  + [syn("TgS", i, 7000000+i) for i in range(10)] + [lfi("TgL", i, lfw_one(p)) for i, p in enumerate(lg_t)])
    m["T_neg"] = ([ffi("TnF", i, f) for i, f in enumerate(ff[50:750])] + [coi("TnC", i, f) for i, f in enumerate(coco[40:740])]
                  + [syn("TnS", i, 7100000+i) for i in range(200)] + [lfi("TnL", i, r) for i, r in enumerate(ln_t)])
    byc = {}
    for name in sorted(frames):
        if name.endswith("_45.png"): byc.setdefault(cl[name[:-7]], name)
    dg = [byc[c] for c in sorted(byc)][:20]
    m["V_gal"] = ([ffi("VgF", i, f) for i, f in enumerate(ff[1000:1070])] + [coi("VgC", i, f) for i, f in enumerate(coco[740:800])]
                  + [syn("VgS", i, 7200000+i) for i in range(20)] + [dfi("VgD", i, n) for i, n in enumerate(dg)]
                  + [lfi("VgL", i, lfw_one(p)) for i, p in enumerate(lg_v)])
    vn = ([ffi("VnF", i, f) for i, f in enumerate(ff[2000:14000])] + [coi("VnC", i, f) for i, f in enumerate(coco[800:])]
          + [syn("VnS", i, 7300000+i) for i in range(1000)] + [lfi("VnL", i, r) for i, r in enumerate(ln_v)]
          + [dfi("VnD", i, n) for i, n in enumerate(sorted(x for x in frames if not x.endswith("_45.png")))])
    rng.shuffle(vn); m["V_neg"] = vn
    m["notes"] = dict(fairface_used_before=len(used), fairface_unused=len(ff), dfdc_clusters=len(reps), coco=len(coco))
    (OUT / "manifest.json").write_text(json.dumps(m, ensure_ascii=False))
    print({k: len(v) for k, v in m.items() if k != "notes"}, m["notes"])

def manifest(): return json.loads((OUT / "manifest.json").read_text())

# ---------- 讀圖 ----------
_Z = {}
def zread(p, n):
    k = (os.getpid(), str(p))
    if k not in _Z: _Z[k] = zipfile.ZipFile(p)
    return _Z[k].read(n)

def load_rgb(item, base=False, tf=None):
    """base=True：正樣本原圖（長邊縮到 720）；tf：套用變形。"""
    s = item["src"]
    if s in ("fairface", "coco"):
        raw = zread(p1.FAIRFACE_ZIP if s == "fairface" else COCO, item["ref"])
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if item.get("crop34"):
            w, h = im.size; cw = round(h * 3 / 4); x = max(0, (w - cw) // 2); im = im.crop((x, 0, min(w, x + cw), h))
    elif s == "synthetic":
        im = Image.fromarray(cv2.cvtColor(p1.make_synthetic_bgr(item["tpl"], int(item["ref"])), cv2.COLOR_BGR2RGB))
    elif s == "lfw":
        im = Image.open(p1.LFW_DIR / item["ref"]).convert("RGB")
    else:
        im = Image.open(OUT / "dfdc_frames" / item["ref"]).convert("RGB")
    if base or tf: im = bd._resize_max_side(im, 720)
    if tf:
        seed = int(hashlib.md5(f"{item['id']}:{tf}".encode()).hexdigest()[:7], 16)
        im = bd.apply_transform(im, tf, seed).convert("RGB")
    return im

# ---------- 可調參數版 ORB（邏輯同產品） ----------
def extract(gray, nf, side):
    h, w = gray.shape
    if max(h, w) > side:
        sc = side / max(h, w)
        gray = cv2.resize(gray, (max(32, round(w*sc)), max(32, round(h*sc))), interpolation=cv2.INTER_AREA)
        h, w = gray.shape
    if min(h, w) < 32: return None
    det = cv2.ORB_create(nfeatures=nf, scaleFactor=1.2, nlevels=8, edgeThreshold=15, patchSize=31, fastThreshold=10)
    kps, des = det.detectAndCompute(gray, None)
    if des is None or len(kps) < 8: return None
    pts = np.asarray([k.pt for k in kps], np.float32)
    _, u = np.unique(np.rint(pts / 2).astype(np.int32), axis=0, return_index=True)
    u = np.sort(u)[:nf]
    if len(u) < 8: return None
    return np.ascontiguousarray(pts[u]), np.ascontiguousarray(des[u]), (w, h)

def feats(item, keys, **kw):
    g = cv2.cvtColor(np.asarray(load_rgb(item, **kw)), cv2.COLOR_RGB2GRAY)
    return {k: extract(g, *k) for k in keys}

def knn(a, b, bf):
    if a is None or b is None: return None
    out = []
    for pr in bf.knnMatch(a[1], b[1], k=2):
        if len(pr) == 2 and pr[0].distance <= 64 and pr[0].distance < 0.80 * pr[1].distance:
            out.append((pr[0].queryIdx, pr[0].trainIdx, pr[0].distance, pr[1].distance))
    return out

def geom(a, b, m, ratio, reproj, want_h=False, minlen=0):
    best = {}
    for q, t, d, d2 in m:
        if d >= ratio * d2: continue
        if t not in best or d < best[t][1]: best[t] = (q, d)
    if len(best) < max(SKIP, minlen): return 0   # 對齊點數不可能超過配對數；低於 SKIP 一律記 0
    ia = [v[0] for v in best.values()]; ib = list(best)
    H, mk = cv2.findHomography(a[0][ia].reshape(-1, 1, 2), b[0][ib].reshape(-1, 1, 2), cv2.RANSAC, reproj, maxIters=1000, confidence=0.995)
    if H is None: return 0
    mk = mk.ravel().astype(bool); n = int(mk.sum())
    if n < 8 or abs(float(np.linalg.det(H[:2, :2]))) < 1e-4: return 0
    A = a[0][ia][mk]; B = b[0][ib][mk]
    if cv2.contourArea(cv2.convexHull(A)) / (a[2][0]*a[2][1]) < 0.015: return 0
    if cv2.contourArea(cv2.convexHull(B)) / (b[2][0]*b[2][1]) < 0.015: return 0
    return (n, H, B) if want_h else n

def score_pair(fa, fb, cfgs, bf, top=None):
    out = np.zeros(len(cfgs), np.int16); cache = {}
    for i, (n, s, r, e) in enumerate(cfgs):
        k = (n, s)
        if k not in cache: cache[k] = knn(fa[k], fb[k], bf)
        if cache[k] is not None and len(cache[k]) >= 8:
            out[i] = geom(fa[k], fb[k], cache[k], r, e, minlen=0 if top is None else top[i][0])
            if top is not None and out[i] > top[i][0]: top[i] = sorted(top[i][1:] + [int(out[i])])
    return out

# ---------- 平行比對 ----------
_G = {}
def init(gal_items, cfgs, base):
    cv2.setNumThreads(1)
    keys = sorted({(c[0], c[1]) for c in cfgs})
    _G.update(cfgs=cfgs, keys=keys, bf=cv2.BFMatcher(cv2.NORM_HAMMING),
              gal=[feats(g, keys, base=base) for g in gal_items], items=gal_items)

def work_neg(items):
    res = np.zeros((len(items), len(_G["gal"]), len(_G["cfgs"])), np.int16)
    for i, it in enumerate(items):
        f = feats(it, _G["keys"])
        for j, g in enumerate(_G["gal"]):
            res[i, j] = score_pair(f, g, _G["cfgs"], _G["bf"])
    return [x["id"] for x in items], res

def work_neg_max(items):
    """只求各組合的最高分：配對數低於目前第 3 高分者不做幾何驗證（前 3 名保持精確）。"""
    res = np.zeros((len(items), len(_G["gal"]), len(_G["cfgs"])), np.int16)
    top = _G.setdefault("top", [[0, 0, 0] for _ in _G["cfgs"]])
    for i, it in enumerate(items):
        f = feats(it, _G["keys"])
        for j, g in enumerate(_G["gal"]):
            res[i, j] = score_pair(f, g, _G["cfgs"], _G["bf"], top)
    return [x["id"] for x in items], res

def work_pos(jobs):
    """jobs: (gallery_index, transform, all_gallery?)"""
    ids, rows = [], []
    for gi, tf, full in jobs:
        it = _G["items"][gi]
        f = feats(it, _G["keys"], tf=tf)
        idx = range(len(_G["gal"])) if full else [gi]
        rows.append(np.stack([score_pair(f, _G["gal"][j], _G["cfgs"], _G["bf"]) for j in idx]))
        ids.append(f"{it['id']}|{tf}")
    return ids, np.stack(rows)

def run(name, gal, jobs, fn, cfgs, workers, chunk, deadline=None):
    d = OUT / "raw" / name; d.mkdir(parents=True, exist_ok=True)
    chunks = [jobs[i:i+chunk] for i in range(0, len(jobs), chunk)]
    todo = [i for i in range(len(chunks)) if not (d / f"{i:04d}.npz").exists()]
    t0 = time.time(); n = 0
    ex = cf.ProcessPoolExecutor(workers, initializer=init, initargs=(gal, cfgs, True))
    pend = {}
    while todo or pend:
        while todo and len(pend) < workers * 2 and not (deadline and time.time() > deadline):
            i = todo.pop(0); pend[ex.submit(fn, chunks[i])] = i
        if not pend: break
        done, _ = cf.wait(pend, return_when=cf.FIRST_COMPLETED)
        for fu in done:
            i = pend.pop(fu); ids, res = fu.result()
            np.savez_compressed(d / f"{i:04d}.npz", ids=np.array(ids), s=res); n += 1
            if n % 5 == 0 or not (todo or pend):
                print(f"{name} {n} chunks, {len(todo)} left, {time.time()-t0:.0f}s, load {os.getloadavg()[0]:.1f}", flush=True)
    ex.shutdown()
    print(f"{name} done; unfinished chunks={len(todo)}; {time.time()-t0:.0f}s", flush=True)

def load_raw(name):
    ids, s = [], []
    for f in sorted((OUT / "raw" / name).glob("*.npz")):
        z = np.load(f); ids += list(z["ids"]); s.append(z["s"])
    return [str(i) for i in ids], np.concatenate(s)

# ---------- 分組與同源檢查 ----------
def same_scene(a, b):
    return a["src"] == "dfdc" and b["src"] == "dfdc" and a["cluster"] == b["cluster"]

def ncc_overlap(ia, ib, cfg, tf=None):
    """把 A 依對齊矩陣貼到 B，量對齊區域的像素相關係數；>=0.8 視為疑似同源畫面（只看數字）。"""
    k = (cfg[0], cfg[1]); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    def prep(it, **kw):
        g = cv2.cvtColor(np.asarray(load_rgb(it, **kw)), cv2.COLOR_RGB2GRAY)
        f = extract(g, *k)
        if f is not None: g = cv2.resize(g, f[2], interpolation=cv2.INTER_AREA)
        return g, f
    ga, fa = prep(ia, **({"tf": tf} if tf else {})); gb, fb = prep(ib, base=True)
    m = knn(fa, fb, bf)
    if not m: return 0.0
    r = geom(fa, fb, m, cfg[2], cfg[3], want_h=True)
    if r == 0: return 0.0
    _, H, B = r
    w = cv2.warpPerspective(ga, H, fb[2])
    mask = np.zeros(gb.shape, np.uint8); cv2.fillConvexPoly(mask, cv2.convexHull(B).astype(np.int32), 1)
    x = cv2.GaussianBlur(w, (5, 5), 0)[mask > 0].astype(float); y = cv2.GaussianBlur(gb, (5, 5), 0)[mask > 0].astype(float)
    if len(x) < 50 or x.std() < 1 or y.std() < 1: return 0.0
    return float(np.corrcoef(x, y)[0, 1])

# ---------- 驗證可調版與產品一致 ----------
def verify():
    m = manifest(); bf = cv2.BFMatcher(cv2.NORM_HAMMING); n = bad = nz = 0
    for gi in range(0, 130, 5):
        it = m["T_gal"][gi]; gb = np.asarray(load_rgb(it, base=True)); fb = prod.extract_features(gb)
        for tf in TF[::3]:
            qa = np.asarray(load_rgb(it, tf=tf)); a = prod.match_pair(prod.extract_features(qa), fb)["inliers"]
            s = score_pair(feats(it, [(1000, 640)], tf=tf), feats(it, [(1000, 640)], base=True), [BASE], bf)[0]
            n += 1; bad += int(a != s); nz += a > 0
    print(f"verify: pairs={n} nonzero={nz} mismatch={bad}")

# ---------- 調參 ----------
def tune(workers):
    m = manifest(); gal = m["T_gal"]
    pos = [(i, tf, False) for i in range(100) for tf in TF]   # 前 100 張（非 LFW）做正樣本
    run("tune_pos", gal, pos, work_pos, GRID, workers, 20)
    neg = list(m["T_neg"]); random.Random(2).shuffle(neg)
    run("tune_neg", gal, neg, work_neg_max, GRID, workers, 10)

def select(stage=2):
    m = manifest(); gal = m["T_gal"]; neg = {x["id"]: x for x in m["T_neg"]}
    nid, ns = load_raw("tune_neg"); pid, ps = load_raw("tune_pos"); ps = ps[:, 0, :]
    rows = []; flagged_log = []
    extra = None
    if stage == 2:
        short = [GRID.index(tuple(c)) for c in json.loads((OUT / "shortlist.json").read_text())]
        eid, es = load_raw("tune_neg2"); extra = (eid, es, short)
    def maxun(ids, s, col, cfg):
        flat = s[:, :, col].ravel(); order = np.argsort(flat, kind="stable")[::-1]; nf = 0
        for o in order:
            sc = int(flat[o])
            if sc < SKIP: break
            i, j = divmod(int(o), s.shape[1])
            v = ncc_overlap(neg[ids[i]], gal[j], cfg)
            if v >= 0.8:
                nf += 1; flagged_log.append([*cfg, ids[i], neg[ids[i]]["ref"], gal[j]["id"], gal[j]["ref"], sc, round(v, 3)]); continue
            return sc, nf
        return SKIP, nf
    for c, cfg in enumerate(GRID):
        M, nflag = maxun(nid, ns, c, cfg); pairs = ns.shape[0] * ns.shape[1]
        if extra and c in extra[2]:
            M2, f2 = maxun(extra[0], extra[1], extra[2].index(c), cfg); M = max(M, M2); nflag += f2; pairs += extra[1].shape[0] * extra[1].shape[1]
        rows.append(dict(c=c, cfg=cfg, M=M, flagged=nflag, pairs=pairs))
    Mb = rows[GRID.index(BASE)]["M"]
    for r in rows:
        c = r["c"]
        r["T"] = max(24, r["M"] + 3) if r["cfg"] == BASE else max(18, r["M"] + 3, 24 + r["M"] - Mb)
        r["recall_T"] = float((ps[:, c] >= r["T"]).mean())
        r["recall_24"] = float((ps[:, c] >= 24).mean())
        r["neg_ge_T"] = ""
    with (OUT / f"tuning_grid_stage{stage}.csv").open("w") as f:
        w = csv.writer(f); w.writerow("nfeatures max_side ratio reproj neg_max_unflagged(下限14) flagged_same_source T_rule recall_at_T recall_at_24 neg_pairs neg_ge_T(含同源) pos_queries".split())
        for r in rows:
            w.writerow([*r["cfg"], r["M"], r["flagged"], r["T"], round(r["recall_T"], 4), round(r["recall_24"], 4), r["pairs"], r["neg_ge_T"], len(pid)])
    with (OUT / f"tuning_flagged_same_source_stage{stage}.csv").open("w") as f:
        w = csv.writer(f); w.writerow("nfeatures max_side ratio reproj query_id query_ref gallery_id gallery_ref score ncc".split()); w.writerows(flagged_log)
    base = rows[GRID.index(BASE)]
    key = lambda r: (r["recall_T"], -r["cfg"][0], -r["cfg"][1], -r["M"])
    if stage == 1:
        top = sorted(rows, key=key, reverse=True)[:6]
        top += sorted((r for r in rows if r["cfg"][0] <= 1000 and r not in top), key=key, reverse=True)[:3]
        if base not in top: top.append(base)
        (OUT / "shortlist.json").write_text(json.dumps([list(r["cfg"]) for r in top]))
        print("shortlist", [(r["cfg"], r["M"], r["T"], round(r["recall_T"], 3)) for r in top]); return
    rows = [r for r in rows if r["c"] in extra[2]]
    best = max(rows, key=key)
    cheap = max((r for r in rows if r["cfg"][0] <= 1000), key=key)
    chosen = []
    for tag, r in (("A_現行", base), ("B_調參最佳", best), ("C_不加點數最佳", cheap)):
        if any(x["cfg"] == list(r["cfg"]) for x in chosen): continue
        chosen.append(dict(tag=tag, cfg=list(r["cfg"]), T=r["T"], tune_M=r["M"], tune_recall=r["recall_T"]))
    (OUT / "selected.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1))
    print(json.dumps(chosen, ensure_ascii=False)); print("n_neg_pairs", max(r["pairs"] for r in rows), "n_pos", len(pid))

# ---------- 驗收 ----------
def tune2(workers):
    m = manifest(); done = set(load_raw("tune_neg")[0])
    rest = [x for x in m["T_neg"] if x["id"] not in done]; random.Random(3).shuffle(rest)
    cfgs = [tuple(c) for c in json.loads((OUT / "shortlist.json").read_text())]
    run("tune_neg2", m["T_gal"], rest, work_neg_max, cfgs, workers, 10, time.time() + 720)

def chosen_cfgs(): return [tuple(x["cfg"]) for x in json.loads((OUT / "selected.json").read_text())]

def clock(h): return time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + h, "%Y-%m-%d %H:%M"))

def accept(workers, deadline_hhmm):
    global SKIP
    m = manifest(); gal = m["V_gal"]; cfgs = chosen_cfgs()
    n_pos_base = sum(g["src"] != "lfw" for g in gal)
    pos = [(i, tf, False) for i in range(n_pos_base) for tf in TF]
    run("acc_pos", gal, pos, work_pos, cfgs, workers, 20)
    run("acc_neg_ABC", gal, m["V_neg"], work_neg, cfgs, workers, 12, clock("05:55"))
    done = set(load_raw("acc_neg_ABC")[0]) if (OUT / "raw/acc_neg_ABC").exists() else set()
    rest = [x for x in m["V_neg"] if x["id"] not in done]
    run("acc_neg_Aonly", gal, rest, work_neg, cfgs[:1], workers, 20, clock(deadline_hhmm))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--deadline", default="06:50")
    a = ap.parse_args()
    {"manifest": build_manifest, "verify": verify, "tune": lambda: tune(a.workers), "select": select, "select1": lambda: select(1), "tune2": lambda: tune2(a.workers),
     "accept": lambda: accept(a.workers, a.deadline)}[a.cmd]()
