"""畫圖（專案根目錄 .venv，需要 matplotlib）。"""
import csv, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parents[2] / "results/overnight_orb_20261206"
plt.rcParams.update({"font.sans-serif": ["PingFang TC", "Heiti TC", "Arial Unicode MS"], "axes.unicode_minus": False, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
R = json.loads((OUT / "acceptance_summary.json").read_text())
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]; MK = ["o", "s", "^", "D"]
name = lambda e: f"{e['tag'].split('_',1)[0]}：{e['cfg'][0]} 點／長邊 {e['cfg'][1]}／比值 {e['cfg'][2]}／誤差 {e['cfg'][3]:g}"
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for i, e in enumerate(R["configs"]):
    t = sorted(int(k) for k in e["recall"])
    ax[0].plot(t, [100*e["recall"][str(k)] for k in t], marker=MK[i], color=COL[i], lw=2, label=name(e))
    nd = [v for n_, v in e["by_source"].items() if n_ != "dfdc"]; k = [x for x in t if str(x) in nd[0]["by_thr"]]; tot = sum(v["pairs"] for v in nd)
    ax[1].plot(k, [sum(v["by_thr"][str(x)]["pairs_unflagged"] for v in nd) + (i-1.5)*0.06 for x in k], marker=MK[i], color=COL[i], lw=2, label=f"{e['tag'].split('_')[0]}（{tot/1e4:,.0f} 萬組）")
    ax[0].plot(e["T"], 100*e["recall"][str(e["T"])], marker=MK[i], ms=14, mfc="none", color=COL[i])
ax[0].set(title="驗收組：難圖認出率（空心大記號＝各自建議門檻）", xlabel="門檻（對齊點數）", ylabel="認出率 %")
ax[1].set(title="驗收組：無關配對達門檻筆數\n（不含 DFDC 查詢；已排除疑似同源）", xlabel="門檻", ylabel="筆數（線略錯開以免重疊）")
ax[0].legend(fontsize=8.5); ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig1_threshold.png", dpi=150); plt.close(fig)

import sys; sys.path.insert(0, str(Path(__file__).parent))
tfn = list(R["configs"][0]["recall_by_transform_T"])
zh = {"crop_center_50":"中心裁剩50%","crop_center_35":"中心裁剩35%","crop_asym_55_tl":"左上裁55%","crop_asym_45_br":"右下裁45%","occlude_sticker_30":"貼圖遮30%","occlude_mosaic_35":"馬賽克35%","occlude_watermark_30":"浮水印30%","filter_extreme_overexpose":"強過曝","filter_solarize_art":"反色","filter_color_tone":"色調偏移","filter_grayscale":"灰階","filter_blur_heavy":"重模糊","recapture_perspective":"翻拍透視","rotate_18deg":"旋轉18°","rotate_30deg":"旋轉30°","combo_crop60_wm_color":"裁切＋浮水印＋色調","combo_crop55_rot18_blur":"裁切＋旋轉＋模糊","combo_occlude25_persp":"遮擋＋翻拍"}
fig, ax = plt.subplots(figsize=(10, 7)); n = len(R["configs"]); h = 0.8/n
for i, e in enumerate(R["configs"]):
    v = [100*a/b for a, b in (e["recall_by_transform_T"][t] for t in tfn)]
    ax.barh([j + (i-(n-1)/2)*h for j in range(len(tfn))], v, h*0.9, color=COL[i], label=f"{e['tag'].split('_')[0]}（門檻 {e['T']}）")
ax.set_yticks(range(len(tfn)), [zh[t] for t in tfn]); ax.invert_yaxis(); ax.set(xlabel="第二關單獨認出率 %", title="驗收組：各種變形的認出率", xlim=(0, 100))
ax.legend(loc="lower left"); fig.tight_layout(); fig.savefig(OUT / "fig2_transforms.png", dpi=150); plt.close(fig)

rows = list(csv.reader((OUT / "tuning_grid_stage1.csv").open()))[1:]
fig, ax = plt.subplots(figsize=(9, 4.6))
x = 0; ticks = []; lab = []
for nf in ("500", "1000", "2000"):
    for i, s in enumerate(("400", "480", "640")):
        v = [100*float(r[7]) for r in rows if r[0] == nf and r[1] == s]
        ax.scatter([x]*len(v), v, color=COL[i], marker=MK[i], s=28, alpha=0.75, label=f"長邊 {s}" if nf == "500" else None); ticks.append(x); lab.append(f"{nf}點\n{s}"); x += 1
    x += 0.8
ax.set_xticks(ticks, lab, fontsize=8); ax.set(title="調參組：81 組合的認出率（各用自己的規則門檻；每格 9 個比值×誤差組合）", ylabel="認出率 %"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "fig3_tuning.png", dpi=150)
