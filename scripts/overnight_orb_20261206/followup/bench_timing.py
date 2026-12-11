"""耗時量測（單執行緒）：A、B 各量 抽特徵 與 比對 50／500 筆清單，每張查詢的中位數。用法：bench_timing.py <pack資料夾> <輸出json> [查詢數]"""
import sys, json, time, os, platform, subprocess
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import orb_core as oc
cv2.setNumThreads(1)
P = Path(sys.argv[1]); outp = sys.argv[2]; nq = int(sys.argv[3]) if len(sys.argv) > 3 else 30
L = json.loads((P/"lists.json").read_text()); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
CF = {"A_現行": (1000, 640, 0.75, 5.0), "B": (2000, 480, 0.75, 8.0)}
rd = lambda d, i: cv2.imread(str(P/d/f"{i}.png"), cv2.IMREAD_GRAYSCALE)
def load(): return open("/proc/loadavg").read().split()[0] if os.path.exists("/proc/loadavg") else str(os.getloadavg()[0])
res = dict(host=platform.node(), machine=platform.machine(), cv2=cv2.__version__, threads=1, queries=nq, rows=[])
res["top_before"] = subprocess.run("ps -Ao pcpu,comm | sort -rn | head -5", shell=True, capture_output=True, text=True).stdout
for tag, cfg in CF.items():
    g500 = [rd("g", i) for i in L["g500"]]; q = [rd("q", i) for i in L["q"][:nq]]
    l0 = load(); ge = []; gf = []
    for g in g500:
        t = time.perf_counter(); f = oc.extract(g, cfg[0], cfg[1]); ge.append((time.perf_counter()-t)*1000); gf.append(f)
    qe, m50, m500, sc = [], [], [], []
    for im in q:
        t = time.perf_counter(); f = oc.extract(im, cfg[0], cfg[1]); qe.append((time.perf_counter()-t)*1000)
        s = []; t = time.perf_counter()
        for g in gf[:50]: s.append(oc.score(f, g, cfg, bf, skip=8))
        m50.append((time.perf_counter()-t)*1000)
        t = time.perf_counter()
        for g in gf[50:]: oc.score(f, g, cfg, bf, skip=8)
        m500.append((time.perf_counter()-t)*1000 + m50[-1]); sc.append(int(sum(s)))
    med = lambda x: float(np.median(x))
    res["rows"].append(dict(tag=tag, cfg=cfg, load_before=l0, load_after=load(), extract_ms_per_photo=med(ge), query_extract_ms=med(qe),
        match50_ms=med(m50), total50_ms=med(np.add(qe, m50)), match500_ms=med(m500), total500_ms=med(np.add(qe, m500)),
        score_checksum_50=sc[:5]))
    print(res["rows"][-1], flush=True)
res["top_after"] = subprocess.run("ps -Ao pcpu,comm | sort -rn | head -5", shell=True, capture_output=True, text=True).stdout
Path(outp).write_text(json.dumps(res, ensure_ascii=False, indent=1))
