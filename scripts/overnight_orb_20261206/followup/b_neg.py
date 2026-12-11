"""補驗：B 在原先沒跑到的驗收負樣本全部跑完（同一套設定、同一個門檻，不調參）。結果寫在 followup/raw/fu_neg_B。"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exp
if __name__ == "__main__":
    m = exp.manifest(); gal = m["V_gal"]
    done = set(exp.load_raw("acc_neg_ABC")[0])
    rest = [x for x in m["V_neg"] if x["id"] not in done]
    rest.sort(key=lambda x: x["src"] != "dfdc")   # DFDC 先跑
    print("remaining", len(rest), flush=True)
    B = tuple(__import__("json").loads((exp.OUT / "selected.json").read_text())[1]["cfg"]); print("B", B)
    (exp.OUT / "followup/raw").mkdir(exist_ok=True)
    exp.OUT = exp.OUT / "followup"
    exp.run("fu_neg_B", gal, rest, exp.work_neg, [B], int(sys.argv[1]), 20, time.time() + float(sys.argv[2]) * 3600)
