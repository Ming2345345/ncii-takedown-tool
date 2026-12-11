"""補完第一關：把原本沒跑到的 1,104 張難圖跑現行第一關（同 extra.stage1 的做法），結果寫 followup/stage1_rest.csv，不動原檔。"""
import sys, csv, random, time, tempfile, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extra, exp
import fingerprint as fp
OUT = exp.OUT
if __name__ == "__main__":
    gal = extra._gal(); n = sum(g["src"] != "lfw" for g in gal)
    done = {r["query"] for r in csv.DictReader(open(OUT / "stage1only_positive.csv"))}
    jobs = [(i, t) for i in range(n) for t in exp.TF]; random.Random(5).shuffle(jobs)
    jobs = [j for j in jobs if f"{gal[j[0]]['id']}|{j[1]}" not in done]; print("remaining", len(jobs), flush=True)
    bank, idmap = [], {}
    with tempfile.TemporaryDirectory() as td:
        for g in gal[:n]:
            p = Path(td) / f"{g['id']}.png"; exp.load_rgb(g, base=True).save(p)
            e = fp.build_fingerprint_entry(p, g["id"]); bank.append(e); idmap[e["id"]] = g["id"]
    out = []; t0 = time.time()
    with cf.ProcessPoolExecutor(int(sys.argv[1]), initializer=extra.init, initargs=(bank, idmap)) as ex:
        for k in range(0, len(jobs), 120):
            out += list(ex.map(extra.one, jobs[k:k+120], chunksize=4))
            with (OUT / "followup/stage1_rest.csv").open("w") as f:
                w = csv.writer(f); w.writerow(["query", "stage1_hit", "stage1_wrong"]); w.writerows(out)
            print(len(out), "/", len(jobs), round(time.time() - t0), flush=True)
