"""stage1：驗收組正樣本跑現行第一關；timing：Mac 單執行緒每張耗時。（產品 venv）"""
import concurrent.futures as cf, csv, io, json, os, platform, subprocess, sys, tempfile, time, random
from pathlib import Path
import cv2, numpy as np
import exp
import fingerprint as fp

OUT = exp.OUT
_B = {}
def init(bank, idmap):
    cv2.setNumThreads(1); _B.update(bank=bank, idmap=idmap)

def one(job):
    gi, tf = job; it = _gal()[gi]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "q.jpg"; exp.load_rgb(it, tf=tf).save(p, quality=95)
        r = fp.match_suspicious_file(p, "q.jpg", _B["bank"], allow_small_rotation=True, max_rotation_angle=12, enable_stage2_orb=False)
    hit = [_B["idmap"][c["entry_id"]] for c in r["comparisons"] if c["matched"]]
    return f"{it['id']}|{tf}", it["id"] in hit, sum(h != it["id"] for h in hit)

_G = []
def _gal():
    if not _G: _G.extend(exp.manifest()["V_gal"])
    return _G

def stage1(limit_s):
    gal = _gal(); n = sum(g["src"] != "lfw" for g in gal)
    bank, idmap = [], {}
    with tempfile.TemporaryDirectory() as td:
        for g in gal[:n]:
            p = Path(td) / f"{g['id']}.png"; exp.load_rgb(g, base=True).save(p)
            e = fp.build_fingerprint_entry(p, g["id"]); bank.append(e); idmap[e["id"]] = g["id"]
    jobs = [(i, t) for i in range(n) for t in exp.TF]; random.Random(5).shuffle(jobs)
    out = []; t0 = time.time()
    with cf.ProcessPoolExecutor(6, initializer=init, initargs=(bank, idmap)) as ex:
        for k in range(0, len(jobs), 120):
            out += list(ex.map(one, jobs[k:k+120], chunksize=4))
            with (OUT / "stage1only_positive.csv").open("w") as f:
                w = csv.writer(f); w.writerow(["query", "stage1_hit", "stage1_wrong"]); w.writerows(out)
            print(len(out), "/", len(jobs), round(time.time() - t0), flush=True)
            if time.time() - t0 > limit_s: break

def timing():
    cv2.setNumThreads(1)
    m = exp.manifest(); sel = json.loads((OUT / "selected.json").read_text()); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    rng = random.Random(9)
    sel.append(json.loads((OUT / "selected_D.json").read_text()))
    qs = rng.sample([x for x in m["V_neg"] if x["src"] in ("fairface", "coco")], 30)
    gs = [g for g in m["V_gal"]][:]; rng.shuffle(gs); gs = gs[:50]
    rows = []
    for x in sel:
        cfg = tuple(x["cfg"]); k = (cfg[0], cfg[1])
        gf = [exp.feats(g, [k], base=True)[k] for g in gs]
        load0 = os.getloadavg()[0]; ext, mat = [], []
        for q in qs:
            gray = cv2.cvtColor(np.asarray(exp.load_rgb(q)), cv2.COLOR_RGB2GRAY)
            t = time.perf_counter(); f = exp.extract(gray, *k); ext.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            for g in gf:
                mm = exp.knn(f, g, bf)
                if mm is not None: _full(f, g, mm, cfg)
            mat.append((time.perf_counter() - t) * 1000)
        rows.append(dict(tag=x["tag"], cfg=x["cfg"], extract_ms=float(np.median(ext)), match50_ms=float(np.median(mat)),
                         total50_ms=float(np.median(np.add(ext, mat))), feature_bytes_per_photo=10 + 40 * cfg[0], load_before=load0, load_after=os.getloadavg()[0]))
        print(rows[-1], flush=True)
    top = subprocess.run("ps -Ao %cpu,comm -r | head -6", shell=True, capture_output=True, text=True).stdout
    (OUT / "mac_timing.json").write_text(json.dumps(dict(machine=platform.machine(), host="Mac (Apple M3, 8 核)", threads=1, gallery=50, queries=len(qs), top_processes=top, rows=rows), ensure_ascii=False, indent=1))

def _full(f, g, mm, cfg):
    old = exp.SKIP; exp.SKIP = 8  # 產品行為：>=8 就做幾何驗證
    try: return exp.geom(f, g, mm, cfg[2], cfg[3])
    finally: exp.SKIP = old

if __name__ == "__main__":
    if sys.argv[1] == "stage1": stage1(float(sys.argv[2]))
    else: timing()
