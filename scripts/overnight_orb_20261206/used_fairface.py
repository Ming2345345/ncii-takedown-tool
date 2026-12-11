"""重建以前各輪用過的 FairFace 清單：重放階段一抽樣邏輯（在開始比對前中斷），不寫任何舊檔。"""
import concurrent.futures, csv, json, random, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "orb2_validation"))
import run_phase1_validation as p1


class Stop(Exception):
    pass


class Boom:
    def __init__(self, *a, **k):
        raise Stop()


def replay_phase1():
    p1.concurrent.futures.ProcessPoolExecutor = Boom
    sys.argv = ["x"]
    try:
        p1.main()
    except Stop as e:
        tb = e.__traceback__
        while tb:
            if tb.tb_frame.f_code.co_name == "main":
                loc = tb.tb_frame.f_locals
                return {i["zip_member"] for i in loc["ff_neg_items"]} | set(loc["known_ff_names"])
            tb = tb.tb_next
    raise RuntimeError("replay failed")


def used_set():
    prior, _ = p1.load_prior_exclusions()
    used = set(prior) | replay_phase1()
    # 階段二整合負樣本：同樣的抽樣順序重放
    rep = json.loads((ROOT / "results/orb2_validation/phase1_results.json").read_text())
    p2_used = set(prior) | {k["ref"].split(":", 1)[1] for k in rep["known_list"] if k["ref"].startswith("fairface:")}
    src = (ROOT / "scripts/orb2_validation/run_phase2_integrated_eval.py").read_text()
    seed = int(__import__("re").search(r"^SEED\s*=\s*(\d+)", src, __import__("re").M).group(1))
    rng = random.Random(seed)
    with zipfile.ZipFile(p1.FAIRFACE_ZIP) as zf:
        info = {i.filename: i for i in zf.infolist() if i.filename.lower().endswith(".jpg")}
    rows = []
    for c in (p1.FAIRFACE_VAL_CSV, p1.FAIRFACE_TRAIN_CSV):
        with c.open() as f:
            rows += [r["file"] for r in csv.DictReader(f)]
    rng.shuffle(rows)
    crcs = {(info[f].CRC, info[f].file_size) for f in p2_used if f in info}
    n = 0
    for fn in rows:
        if fn in p2_used or fn not in info:
            continue
        s = (info[fn].CRC, info[fn].file_size)
        if s in crcs:
            continue
        crcs.add(s); used.add(fn); n += 1
        if n >= 325:
            break
    return used | p2_used
