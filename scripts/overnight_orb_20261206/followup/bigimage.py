"""手機大圖補驗：把公開資料圖（COCO 放大）與合成場景（加多尺度細節）做成長邊 3000–4000 的大圖，
再套驗收用的 18 種變形，比較 A（1000/640/0.75/5）與 B（2000/480/0.75/8），門檻都用 24。全是公開資料與合成圖，不存大圖。
用法：bigimage.py <每類底圖數> <輸出json>"""
import sys, json, time, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hashlib, cv2, numpy as np
from PIL import Image
import exp, orb_core as oc
bd, p1 = exp.bd, exp.p1
CFG = {"A": (1000, 640, 0.75, 5.0), "B": (2000, 480, 0.75, 8.0)}
def detail(arr, rng):
    h, w = arr.shape[:2]; out = arr.astype(np.float32)
    for cell, amp in ((4, 10), (12, 14), (40, 20)):
        n = rng.normal(0, amp, (max(4, h // cell), max(4, w // cell), 3)).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(out, 0, 255).astype(np.uint8)
def big_images(k):
    m = exp.manifest(); out = []
    coco = [g for g in m["V_gal"] if g["src"] == "coco"][:k]
    for i, g in enumerate(coco):
        im = exp.load_rgb(g, base=True); L = 3000 + 1000 * ((i * 7) % 5) / 4
        out.append((f"coco_up_{i}", "COCO放大", im.resize((round(im.width * L / max(im.size)), round(im.height * L / max(im.size))), Image.Resampling.LANCZOS)))
    for i in range(k):
        bgr = p1.make_synthetic_bgr(i % 7, 8100000 + i); L = 3000 + 1000 * ((i * 3) % 5) / 4
        h, w = bgr.shape[:2]; bgr = cv2.resize(bgr, (round(w * L / max(h, w)), round(h * L / max(h, w))), interpolation=cv2.INTER_CUBIC)
        out.append((f"synth_big_{i}", "合成大圖", Image.fromarray(cv2.cvtColor(detail(bgr, np.random.default_rng(i)), cv2.COLOR_BGR2RGB))))
    return out
def tfeat(im, side_cfgs):
    g = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2GRAY); r = {}
    for tag, cfg in side_cfgs.items():
        t = time.perf_counter(); r[tag] = oc.extract(g, cfg[0], cfg[1]); r[tag + "_ms"] = (time.perf_counter() - t) * 1000
    return r
if __name__ == "__main__":
    k = int(sys.argv[1]); cv2.setNumThreads(1); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    bases = big_images(k); gal = {}; q = []
    t0 = time.time()
    for name, cat, im in bases:
        gal[name] = tfeat(im, CFG)
        for tf in exp.TF:
            seed = int(hashlib.md5(f"{name}:{tf}".encode()).hexdigest()[:7], 16)
            qi = bd.apply_transform(im, tf, seed).convert("RGB")
            q.append(dict(base=name, cat=cat, tf=tf, size=max(qi.size), f=tfeat(qi, CFG)))
        print(name, im.size, round(time.time() - t0), flush=True)
    rows = []
    for x in q:
        r = dict(base=x["base"], cat=x["cat"], tf=x["tf"], size=x["size"])
        for tag, cfg in CFG.items():
            t = time.perf_counter(); own = oc.score(x["f"][tag], gal[x["base"]][tag], cfg, bf); r[f"{tag}_own"] = own
            r[f"{tag}_other_max"] = max([oc.score(x["f"][tag], gal[b][tag], cfg, bf) for b in gal if b != x["base"]] or [0])
            r[f"{tag}_ext_ms"] = x["f"][tag + "_ms"]
        rows.append(r)
    json.dump(dict(bases=[(n, c, im.size) for n, c, im in bases], rows=rows), open(sys.argv[2], "w"), ensure_ascii=False)
    for tag in CFG:
        for cat in ("COCO放大", "合成大圖"):
            rr = [r for r in rows if r["cat"] == cat]
            print(tag, cat, len(rr), "recall@24", round(np.mean([r[f"{tag}_own"] >= 24 for r in rr]), 3), "cross>=24", sum(r[f"{tag}_other_max"] >= 24 for r in rr),
                  "max_other", max(r[f"{tag}_other_max"] for r in rr), "ext_ms_med", round(float(np.median([r[f"{tag}_ext_ms"] for r in rr])), 1))
