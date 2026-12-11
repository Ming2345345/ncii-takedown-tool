"""把 Jetson 計時需要的最少資料轉成灰階 PNG：30 張查詢、50 筆與 500 筆清單。全是公開資料（FairFace、COCO）與合成圖。"""
import sys, random, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exp, cv2, numpy as np
P = Path(sys.argv[1]); (P/"q").mkdir(parents=True, exist_ok=True); (P/"g").mkdir(exist_ok=True)
m = exp.manifest(); rng = random.Random(9)
qs = rng.sample([x for x in m["V_neg"] if x["src"] in ("fairface", "coco")], 30)
gs = list(m["V_gal"]); rng.shuffle(gs); g50 = gs[:50]
used = {x["id"] for x in qs}
pool = [x for x in m["V_neg"] if x["src"] in ("fairface", "coco", "synthetic") and x["id"] not in used]
g500 = g50[:0] + random.Random(11).sample(pool, 450) + g50   # 450 + 50 = 500，前 50 筆同上
def save(it, d, base):
    g = cv2.cvtColor(np.asarray(exp.load_rgb(it, base=base)), cv2.COLOR_RGB2GRAY)
    s = 720 / max(g.shape)
    if s < 1: g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(P/d/f"{it['id']}.png"), g)
for x in qs: save(x, "q", False)
for x in g500: save(x, "g", True)
(P/"lists.json").write_text(json.dumps(dict(q=[x["id"] for x in qs], g50=[x["id"] for x in g50], g500=[x["id"] for x in g500])))
print(len(qs), len(g500))
