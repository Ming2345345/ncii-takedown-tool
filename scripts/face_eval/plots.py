"""報告用圖表（只畫統計數字，不含任何影像內容）。配色為固定順序的色盲友善色盤。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BLUE, ORANGE, AQUA, PLUM = "#257de0", "#f47230", "#00b894", "#a0237c"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def setup():
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("PingFang TC", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK TC") if f in have]
    plt.rcParams.update({
        "font.family": fonts + ["DejaVu Sans"], "axes.unicode_minus": False,
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    })


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def density(ax, data, edges, color, label, ls="-"):
    h = np.histogram(data, edges, density=True)[0]
    ax.stairs(h, edges, color=color, linewidth=2, label=label, linestyle=ls)
    ax.stairs(h, edges, color=color, fill=True, alpha=0.10)


def cosine_distributions(path, id_data, fake_summary):
    setup()
    scores, med = id_data["scores"], id_data["medians"]
    spec_g, spec_i = scores["spec_each_video_is_identity"]
    same_g, diff_i = scores["same_video_vs_cross_cluster"]
    cross_g, _ = scores["cross_video_vs_cross_cluster"]
    fake = fake_summary["primary"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    fine, coarse = np.linspace(-0.3, 1.0, 131), np.linspace(-0.3, 1.0, 66)
    for data, color, label in ((spec_g, BLUE, "同人：同一 REAL 片不同幀"),
                               (spec_i, ORANGE, "「不同人」：不同 REAL 片（含同一演員）"),
                               (fake["_pool"], PLUM, "FAKE 對原片（主角臉）")):
        density(axes[0], data, fine, color, label)
    axes[0].set_title("① 規格定義（每支 REAL＝一個身分）：「不同人」分成兩座峰，模型認為右峰是同一人")
    for data, color, label in ((same_g, BLUE, "同人：同片不同幀"), (cross_g, AQUA, "同人：跨片、同一群"),
                               (diff_i, ORANGE, "不同人：跨群"), (fake["_pool"], PLUM, "FAKE 對原片（主角臉）")):
        density(axes[1], data, fine, color, label)
    axes[1].set_title("② 依模型分群修正身分後（逐幀配對）")
    for data, color, label in ((med["same_video"], BLUE, "同人：同片（每片一值）"),
                               (med["cross_video"], AQUA, "同人：跨片同群（每片對一值）"),
                               (med["cross_cluster"], ORANGE, "不同人：跨群（每片對一值）"),
                               (fake["_medians"], PLUM, "FAKE 對原片（每支一值）")):
        density(axes[2], data, coarse, color, label)
    axes[2].set_title("③ 同上，每支影片（或影片對）取中位數")
    axes[2].set_xlabel("ArcFace cosine 相似度")
    for ax in axes:
        ax.set_ylabel("機率密度")
        ax.margins(y=0.08)
        ax.legend(loc="upper center", bbox_to_anchor=(0.43, 1.0), fontsize=9)
    fig.tight_layout()
    save(fig, path)


def roc(path, id_data, results):
    setup()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    series = [("spec_each_video_is_identity", ORANGE, "-", "V0 合併前：每支 REAL＝一個身分"),
              ("merged_gt_0.9", PLUM, (0, (5, 2)), "M0.9 合併 cos>0.9 後"),
              ("merged_gt_0.4", BLUE, "-", "M0.4 合併 cos>0.4 後"),
              ("same_video_vs_same_frame_faces", AQUA, (0, (1, 1.5)), "V3 同片同人 vs 同幀另一張臉")]
    for key, color, ls, label in series:
        if key not in id_data["curves"]:
            continue
        _, far, tar = id_data["curves"][key]
        keep = far > 0
        floor = 1 / results[key]["impostor_pairs"]
        keep &= far >= floor
        ax.plot(far[keep], tar[keep], color=color, linewidth=2, linestyle=ls,
                label=f"{label}（AUC {results[key]['auc']:.4f}）")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(0, 1.04)
    for f in (0.001, 0.01):
        ax.axvline(f, color=MUTED, linewidth=1, linestyle=":")
        ax.text(f * 1.08, 0.40, f"FAR={f:.1%}", color=MUTED, fontsize=8.5)
    ax.set_xlabel("FAR（不同人被判為同人的比例，對數刻度）")
    ax.set_ylabel("TAR（同人被認出的比例）")
    ax.set_title("身分比對 ROC（頂端兩條重疊，只代表模型分出的兩群分得開）")
    ax.legend(loc="lower right")
    save(fig, path)


def identity_clusters(path, template_values, tau):
    setup()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    edges = np.linspace(-0.3, 1.0, 66)
    h = np.histogram(template_values, edges)[0]
    ax.bar(edges[:-1], h, width=np.diff(edges) * 0.85, align="edge", color=BLUE)
    ax.axvline(tau, color=MUTED, linewidth=1, linestyle=":")
    ax.text(tau - 0.01, h.max() * 0.92, f"分群門檻 {tau:g}", color=MUTED, fontsize=9, ha="right")
    ax.set_xlim(-0.1, 1.02)
    ax.set_xlabel("兩支 REAL 片的主角臉樣板 cosine")
    ax.set_ylabel("影片對數")
    ax.set_title(f"{len(template_values):,} 組 REAL 影片對的相似度分成兩群")
    ax.grid(axis="x", visible=False)
    save(fig, path)


def detection(path, rows, views):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = ["0%", "(0,5%]", "(5,20%]", "(20,50%)", "≥50%"]
    tests = [lambda r: r == 0, lambda r: 0 < r <= .05, lambda r: .05 < r <= .2,
             lambda r: .2 < r < .5, lambda r: r >= .5]
    x = np.arange(len(bins))
    for off, label, color in ((-0.2, "REAL", BLUE), (0.2, "FAKE", ORANGE)):
        sel = [r["noface_ratio"] for r in rows if r["label"] == label]
        vals = [100 * sum(t(v) for v in sel) / len(sel) for t in tests]
        counts = [sum(t(v) for v in sel) for t in tests]
        bars = axes[0].bar(x + off, vals, 0.36, color=color, label=label)
        axes[0].bar_label(bars, labels=[str(c) for c in counts], fontsize=8, color=MUTED, padding=2)
    axes[0].set_xticks(x, bins)
    axes[0].set_xlabel("該片無臉幀比例")
    axes[0].set_ylabel("影片占比（%；柱上數字＝支數）")
    axes[0].set_title("每支影片的無臉幀分布")
    axes[0].grid(axis="x", visible=False)
    axes[0].legend()
    edges = np.linspace(0.5, 0.95, 46)
    for label, color in (("REAL", BLUE), ("FAKE", ORANGE)):
        s = np.concatenate([views[r["video"]].score for r in rows if r["label"] == label])
        density(axes[1], s, edges, color, label)
    axes[1].set_xlabel("偵測分數（門檻 0.5 以上的框）")
    axes[1].set_ylabel("機率密度")
    axes[1].set_title("偵測分數分布")
    axes[1].legend()
    save(fig, path)


def sweep(path, rows, base):
    """一次只動一個參數（其他固定在基準值）。"""
    setup()
    factors = [("fps", "抽幀率 fps"), ("short_side", "短邊 px"), ("det_size", "det_size"),
               ("det_thresh", "det_thresh")]
    keys = {"fps": "fps", "short_side": "short", "det_size": "det", "det_thresh": "thresh"}
    metrics = [("miss_ratio", "無臉幀比例（%）", 100), ("est_s_per_video_median", "每支片估計秒數", 1),
               ("stability_cos_median", "同片跨幀 cosine 中位數", 1)]
    fig, axes = plt.subplots(len(metrics), len(factors), figsize=(12, 8.2), sharey="row")
    for c, (factor, title) in enumerate(factors):
        sel = [r for r in rows if all(r[f] == base[keys[f]] for f, _ in factors if f != factor)]
        sel.sort(key=lambda r: r[factor])
        x = np.arange(len(sel))
        for m, (metric, label, mul) in enumerate(metrics):
            ax = axes[m][c]
            vals = [r[metric] * mul for r in sel]
            if metric == "stability_cos_median":
                ax.plot(x, vals, color=BLUE, linewidth=2, marker="o", markersize=8)
                ax.set_ylim(0.5, 1.0)
            else:
                ax.bar(x, vals, 0.45, color=BLUE)
            for xi, v in zip(x, vals):
                ax.annotate(f"{v:.2f}" if metric != "stability_cos_median" else f"{v:.3f}", (xi, v),
                            xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5, color=MUTED)
            ax.set_xticks(x, [f"{r[factor]:g}" for r in sel])
            ax.set_xlim(-0.6, len(sel) - 0.4)
            ax.grid(axis="x", visible=False)
            if metric != "stability_cos_median":
                ax.margins(y=0.18)
            if m == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(label)
    fig.suptitle(f"參數影響（基準：{base['fps']:g} fps、短邊 {base['short']}、det_size {base['det']}、"
                 f"det_thresh {base['thresh']:g}；每欄只改一項）", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, path)
