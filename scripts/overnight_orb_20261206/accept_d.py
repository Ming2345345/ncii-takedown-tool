"""補充候選 D：不加點數、門檻維持 24 的調參組最佳（看過 A/B/C 驗收結果後才加跑；參數仍只依調參組表格挑）。"""
import json, random
import exp
D = (1000, 400, 0.75, 8.0)
if __name__ == "__main__":
    m = exp.manifest(); gal = m["V_gal"]; n = sum(g["src"] != "lfw" for g in gal)
    (exp.OUT / "selected_D.json").write_text(json.dumps(dict(tag="D_補充_不加點數門檻24", cfg=list(D), T=24, tune_M=14, tune_recall=0.8028), ensure_ascii=False))
    exp.run("accD_pos", gal, [(i, t, False) for i in range(n) for t in exp.TF], exp.work_pos, [D], 6, 20)
    exp.run("accD_neg", gal, m["V_neg"], exp.work_neg, [D], 6, 20, exp.clock("06:52"))
