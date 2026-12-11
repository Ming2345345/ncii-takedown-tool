#!/usr/bin/env python3
"""DFDC 人臉評估流程：一個指令重跑全部（抽樣 → 抽特徵 → 掃參數 → 分析 → 圖表）。

課堂、非商業研究用途。執行（-I 讓直譯器不從目前資料夾載入模組）：

  <venv>/bin/python -I scripts/face_eval/run_eval.py --out results/face_eval_rerun --work-dir <暫存資料夾>

--out 只會寫入 JSON / CSV / Markdown / PNG 圖表；影格、特徵只在 --work-dir（必須在專案外）。
中斷後用同一個 --work-dir 再跑，會沿用已抽好的特徵快取（--fresh 可強制重抽）。
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I 模式不會自動加入腳本資料夾
sys.dont_write_bytecode = True  # 不在專案內留下 __pycache__

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import analysis  # noqa: E402
import common  # noqa: E402

sys.path.insert(0, str(HERE.parent))
import local_config  # noqa: E402

PROJECT_ROOT = HERE.parent.parent
PACKAGES = ("insightface", "onnxruntime", "onnx", "opencv-python", "opencv-python-headless", "numpy",
            "scipy", "scikit-image", "matplotlib", "pyyaml")


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=HERE / "config.yaml")
    p.add_argument("--out", type=Path, required=True, help="報告輸出資料夾")
    p.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "dfdc_face_eval",
                   help="暫存資料夾（解出的影片、特徵快取），必須在專案外")
    p.add_argument("--zip", type=Path)
    p.add_argument("--model-root", type=Path)
    p.add_argument("--provider", choices=list(common.PROVIDERS))
    p.add_argument("--seed", type=int)
    p.add_argument("--fakes-per-original", type=int)
    p.add_argument("--max-reals", type=int)
    p.add_argument("--sweep-reals", type=int)
    p.add_argument("--stages", default="main,sweep,analyze,diag",
                   help="要跑的階段，逗號分隔（analyze/diag 需要先有快取）")
    p.add_argument("--fresh", action="store_true", help="忽略特徵快取，全部重抽")
    p.add_argument("--overwrite", action="store_true", help="允許覆寫 --out 內本腳本產生的檔案")
    return p.parse_args()


def write_json(path, obj):
    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=default) + "\n", encoding="utf-8")


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def pct(v, d=2):
    return "—" if v is None else f"{100 * v:.{d}f}%"


def num(v, d=4):
    return "—" if v is None else f"{v:.{d}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def extract_stage(cfg, name_list, stage, spec, args, app_holder):
    cache = args.work_dir / "cache" / f"{stage}_{common.cache_signature(spec)}"
    cache.mkdir(parents=True, exist_ok=True)
    records, errors, reused = {}, {}, 0
    t0 = time.perf_counter()
    for k, name in enumerate(name_list, 1):
        target = cache / f"{name[:-4]}.npz"
        if target.exists() and not args.fresh:
            reused += 1
        else:
            try:
                app = app_holder()
                with common.ZipVideo(cfg["zip"], cfg["zip_prefix"], name, args.work_dir / "video_tmp") as path:
                    data = common.extract_video(app, path, spec["fps"], spec["short"], spec["det"], spec["thresh"])
                tmp = target.with_suffix(".tmp.npz")
                np.savez(tmp, **data)
                os.replace(tmp, target)
            except Exception as e:  # 單支失敗不中斷整晚的工作，結尾列出
                errors[name] = f"{type(e).__name__}: {e}"
                log(f"{stage} {name} 失敗：{errors[name]}")
                continue
        records[name] = common.load_record(target)
        if k % 20 == 0 or k == len(name_list):
            log(f"{stage} {k}/{len(name_list)}（快取沿用 {reused}），已 {time.perf_counter() - t0:.0f} s")
    return records, errors, {"seconds": time.perf_counter() - t0, "videos": len(records), "cache_reused": reused}


def main():
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["model_root"] = local_config.get("FACE_EVAL_MODEL_ROOT", cfg["model_root"])
    for key in ("zip", "model_root", "provider", "seed", "fakes_per_original", "max_reals", "sweep_reals"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = str(value) if isinstance(value, Path) else value
    for key in ("zip", "model_root"):
        cfg[key] = os.path.expanduser(os.path.expandvars(str(cfg[key])))
    args.out = args.out.resolve()
    args.work_dir = args.work_dir.resolve()
    if args.work_dir == PROJECT_ROOT or PROJECT_ROOT in args.work_dir.parents:
        sys.exit("--work-dir 不可放在專案資料夾內")
    args.out.mkdir(parents=True, exist_ok=True)
    stages = set(args.stages.split(","))
    if (args.out / "run_info.json").exists() and not args.overwrite:
        sys.exit(f"{args.out} 已有上次結果；換一個 --out，或明確加 --overwrite")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":  # 夜間執行時避免機器睡眠；本行程結束就自動解除
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])

    started = datetime.now().astimezone()
    t_start = time.perf_counter()
    meta = common.read_metadata(cfg["zip"], cfg["zip_prefix"])
    groups, sweep_reals = common.choose_samples(meta, cfg["seed"], cfg["fakes_per_original"],
                                                cfg["sweep_reals"], cfg.get("max_reals"))
    reals = sorted(groups)
    labels = {n: meta[n]["label"] for n in meta}
    groups_of = {n: meta[n].get("original", n) for n in meta}
    main_list = [v for r in reals for v in [r, *groups[r]]]
    sweep_list = [v for r in sweep_reals for v in [r, *groups[r]]]
    log(f"樣本：REAL {len(reals)}、FAKE {len(main_list) - len(reals)}；掃描子集 {len(sweep_list)} 支")
    write_csv(args.out / "samples.csv", [
        {"video": v, "label": labels[v], "original_group": groups_of[v], "in_sweep": v in set(sweep_list)}
        for v in main_list])

    base, grid = cfg["base"], cfg["sweep"]
    thresholds_report = sorted(set(grid["thresh"]) | {base["thresh"]})
    min_thresh = float(min(thresholds_report))
    common_spec = {"thresh": min_thresh, "provider": cfg["provider"], "zip": Path(cfg["zip"]).name}
    main_spec = {"fps": [base["fps"]], "short": [base["short"]], "det": [base["det"]], **common_spec}
    sweep_spec = {"fps": grid["fps"], "short": grid["short"], "det": grid["det"], **common_spec}

    timing, load_info = {}, {}
    holder = {}

    def app_holder():
        if "app" not in holder:
            t = time.perf_counter()
            holder["app"] = common.load_app(cfg["model_root"], cfg["provider"], min_thresh,
                                            sorted(set(grid["det"]) | {base["det"]}))
            load_info["model_load_and_warmup_s"] = time.perf_counter() - t
            log(f"模型載入＋暖機 {load_info['model_load_and_warmup_s']:.1f} s")
        return holder["app"]

    errors = {}
    main_records, errors["main"], timing["extract_main"] = extract_stage(cfg, main_list, "main", main_spec,
                                                                         args, app_holder)
    sweep_records = {}
    if "sweep" in stages:
        sweep_records, errors["sweep"], timing["extract_sweep"] = extract_stage(cfg, sweep_list, "sweep",
                                                                                sweep_spec, args, app_holder)

    md = ["# 自動產生的表格", "",
          "由 `scripts/face_eval/run_eval.py` 產生；解讀見 README.md。", ""]
    headline = {}
    if "analyze" in stages:
        import plots

        t = time.perf_counter()
        # ---- 偵測漏檢 ----
        det_rows, det_summary, views = analysis.detection_analysis(main_records, labels, groups_of, base,
                                                                   thresholds_report)
        write_csv(args.out / "per_video_detection.csv", det_rows)
        write_json(args.out / "detection_summary.json", det_summary)
        plots.detection(args.out / "fig_detection.png", det_rows, views)
        md += ["## 偵測漏檢（代理指標）", ""]
        md.append(table(
            ["det_thresh", "子集", "影片", "預期有臉影片", "漏檢率代理", "主角臉缺漏率", "多臉幀比例",
             "偵測分數 p5 / 中位數 / p95"],
            [[th, grp, s["videos"], s["expected_face_videos"],
              f"{pct(s['miss_ratio'], 3)}（{s['miss_frames']}/{s['expected_frames']}）",
              pct(s["primary_miss_ratio"], 3), pct(s["multi_face_frame_ratio"]),
              " / ".join(f"{s['det_score'][k]:.3f}" for k in ("p5", "p50", "p95"))]
             for th, by in det_summary.items() for grp, s in by.items()]))
        bins = list(det_summary[f"{base['thresh']:g}"]["ALL"]["per_video_noface_bins"])
        md.append(table(["子集（det_thresh " + f"{base['thresh']:g}）"] + bins,
                        [[g, *s["per_video_noface_bins"].values()]
                         for g, s in det_summary[f"{base['thresh']:g}"].items()]))
        worst = sorted(det_rows, key=lambda r: (-r["noface_frames"], r["video"]))[:10]
        md.append(table(["影片", "標籤", "原片", "無臉幀", "多臉幀", "臉寬中位 px", "整幀亮度"],
                        [[r["video"], r["label"], r["original"], f"{r['noface_frames']}/{r['frames']}",
                          r["multi_face_frames"],
                          "—" if r["face_width_px_median"] is None else f"{r['face_width_px_median']:.0f}",
                          f"{r['luma_mean']:.0f}"] for r in worst]))

        # ---- 身分比對 ----
        log("身分比對 ROC")
        ident, id_data = analysis.identity_analysis(views, reals, cfg)
        check = ident["identity_check"]
        template_values = check.pop("template_cos_values")
        write_json(args.out / "roc_summary.json", ident)
        write_csv(args.out / "pseudo_identity.csv", id_data["labels_rows"])
        curve_rows = []
        for key, (thr, far, tar) in id_data["curves"].items():
            curve_rows += [{"variant": key, "threshold": round(float(a), 4), "far": float(b), "tar": float(c)}
                           for a, b, c in zip(thr, far, tar)]
        write_csv(args.out / "roc_points.csv", curve_rows)
        names = {
            "spec_each_video_is_identity": "V0 規格定義：每支 REAL＝一個身分（標籤污染）",
            "same_video_vs_cross_cluster": "V1 同片同人 vs 跨群",
            "cross_video_vs_cross_cluster": "V2 跨片同群 vs 跨群（循環論證）",
            "same_video_vs_same_frame_faces": "V3 同片同人 vs 同幀另一張臉（標籤不靠模型）",
            "gap5s_vs_cross_cluster": "V4 同片相隔≥5s vs 跨群",
            "largest_face_vs_cross_cluster": "V5 改用每幀最大臉 vs 跨群"}
        for m in ident["merged_identities"]:
            names[m["variant"]] = f"M{m['tau']:g} 合併樣板 cos>{m['tau']:g} 的影片後（{m['identities']} 個身分）"

        def far_cell(m):
            return "樣本不足" if m is None else f"{pct(m['tar'], 3)}（{m['threshold']:.3f}）"

        md += ["## 身分標籤檢查（依模型分群）", ""]
        md.append(table(["分群門檻"] + ["主角臉：各群影片數", "全部持續臉軌：各群數"],
                        [[t, check["clusters_by_tau"][t], check["all_tracks_clusters_by_tau"][t]]
                         for t in check["clusters_by_tau"]]))
        md.append(table(["影片樣板 cosine", "對數", "最小", "p5", "中位數", "p95", "最大"],
                        [[n, f"{d['n']:,}", *(f"{d[k]:.3f}" for k in ("min", "p5", "p50", "p95", "max"))]
                         for n, d in (("全部影片對", check["template_cos_all_pairs"]),
                                      ("同群", check["template_cos_same_cluster"]),
                                      ("跨群", check["template_cos_cross_cluster"])) if d]))
        md += ["## 合併身分（連通分量）", ""]
        md.append(table(["合併門檻", "身分數", "各身分影片數（前 12 大）", "同身分影片對", "跨身分影片對"],
                        [["不合併（規格）", ident["identities_assumed_by_spec"], "每支 1", 0, check["video_pairs"]]]
                        + [[f"cos > {m['tau']:g}", m["identities"],
                            sorted(m["cluster_sizes"], reverse=True)[:12], m["within_video_pairs"],
                            m["between_video_pairs"]] for m in ident["merged_identities"]]))
        md += ["## 身分比對 ROC（逐幀配對）", ""]
        md.append(table(
            ["版本", "同人配對", "不同人配對", "AUC", "EER（門檻）", "TAR@FAR=1%（門檻）", "TAR@FAR=0.1%（門檻）"],
            [[names[k], f"{m['genuine_pairs']:,}", f"{m['impostor_pairs']:,}", f"{m['auc']:.6f}",
              f"{pct(m['eer'], 3)}（{m['eer_threshold']:.3f}）", far_cell(m["far_0.01"]), far_cell(m["far_0.001"])]
             for k, m in ident["results"].items()]))
        md.append(table(["版本", "同人 p1", "同人 p5", "同人中位", "不同人中位", "不同人 p99", "不同人最大"],
                        [[names[k], *(f"{m['genuine'][q]:.3f}" for q in ("p1", "p5", "p50")),
                          *(f"{m['impostor'][q]:.3f}" for q in ("p50", "p99", "max"))]
                         for k, m in ident["results"].items()]))
        md += ["### 參考照片預演（K 張平均成樣板，單張查詢）", ""]
        fixed = [f"{t:g}" for t in cfg["fixed_thresholds"]]
        md.append(table(
            ["查詢來源", "K", "參考片數", "同人 p1", "同人 p5", "同人中位"] + [f"同人 >{t}" for t in fixed]
            + ["跨群最大"] + [f"跨群 >{t}" for t in fixed],
            [["同片後半段" if r["protocol"] == "same_video" else "其他影片（跨片）", r["k"], r["reference_videos"],
              *(f"{r['genuine'][q]:.3f}" for q in ("p1", "p5", "p50")),
              *(pct(r["genuine_frac_above"][t], 2) for t in fixed), f"{r['impostor']['max']:.3f}",
              *(pct(r["impostor_frac_above"][t], 3) for t in fixed)]
             for r in ident["reference_preview"]]))

        # ---- FAKE 對原片 ----
        main_res = ident["results"]
        thr = {"同片同人 p1": main_res["same_video_vs_cross_cluster"]["genuine"]["p1"],
               "同片同人 p5": main_res["same_video_vs_cross_cluster"]["genuine"]["p5"],
               "跨片同群 p5": main_res["cross_video_vs_cross_cluster"]["genuine"]["p5"]}
        thr.update({f"固定 {t:g}": t for t in cfg["fixed_thresholds"]})
        fake_rows, fake_sum = analysis.fake_analysis(views, groups, thr, id_data["labels"])
        write_csv(args.out / "fake_vs_original.csv", fake_rows)
        plots.cosine_distributions(args.out / "fig_cosine_distributions.png", id_data, fake_sum)
        plots.roc(args.out / "fig_roc.png", id_data, main_res)
        plots.identity_clusters(args.out / "fig_identity_check.png", template_values, cfg["cluster_tau"])
        public = {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v)
                  for k, v in fake_sum.items()}
        write_json(args.out / "fake_summary.json", public)
        md += ["## FAKE 對原片", ""]
        pm = ident["per_video_medians"]
        dist_rows = [
            ["同片同人（逐幀）", main_res["same_video_vs_cross_cluster"]["genuine"]],
            ["跨片同群（逐幀）", main_res["cross_video_vs_cross_cluster"]["genuine"]],
            ["跨群＝不同人（逐幀）", main_res["same_video_vs_cross_cluster"]["impostor"]],
            ["不同 REAL 片＝規格定義的不同人（逐幀）", main_res["spec_each_video_is_identity"]["impostor"]],
            ["FAKE 主角臉對原片（逐幀）", public["primary"]["frame_pairs"]],
            ["FAKE 變化最大的臉對原片（逐幀）", public["changed"]["frame_pairs"]],
            ["同片同人（每片中位數）", pm["same_video"]], ["跨片同群（每片對中位數）", pm["cross_video"]],
            ["跨群（每片對中位數）", pm["cross_cluster"]],
            ["FAKE 主角臉（每片中位數）", public["primary"]["video_cross_median"]],
            ["FAKE 變化最大的臉（每片中位數）", public["changed"]["video_cross_median"]],
            ["FAKE 主角臉同一幀對照（每片中位數）", public["primary"]["video_same_frame_median"]]]
        md.append(table(["分布", "n", "p5", "p25", "中位數", "p75", "p95"],
                        [[n, f"{d['n']:,}", *(f"{d[k]:.3f}" for k in ("p5", "p25", "p50", "p75", "p95"))]
                         for n, d in dist_rows]))
        md.append(table(["門檻", "cos 值", "FAKE 主角臉：每片中位數超過門檻", "FAKE 變化最大的臉：同左",
                         "主角臉逐幀超過比例", "變化最大臉逐幀超過比例"],
                        [[k, f"{t:.3f}", pct(public["primary"]["videos_median_above"][k], 1),
                          pct(public["changed"]["videos_median_above"][k], 1),
                          pct(public["primary"]["pairs_above"][k], 1), pct(public["changed"]["pairs_above"][k], 1)]
                         for k, t in thr.items()]))
        md.append(table(["FAKE 主角臉比對對象（每支中位數）", "n", "p5", "中位數", "p95", "最大"],
                        [[n, d_["n"], *(f"{d_[k]:.3f}" for k in ("p5", "p50", "p95", "max"))]
                         for n, d_ in (("原片同群的其他 REAL 片", public["vs_own_cluster_other_videos"]),
                                       ("另一群的 REAL 片", public["vs_other_cluster"]))]))
        md.append(f"比自己那群更像另一群的 FAKE：{public['fakes_closer_to_other_cluster']} 支；"
                  f"與原片同幀 cosine 中位數 > 0.9 的 FAKE：{public['same_frame_median_above']['0.9']} 支"
                  f"（> 0.95：{public['same_frame_median_above']['0.95']} 支）。\n")
        timing["analyze"] = {"seconds": time.perf_counter() - t}
        d = det_summary[f"{base['thresh']:g}"]
        headline.update({
            "miss_ratio_all": d["ALL"]["miss_ratio"], "multi_face_ratio": d["ALL"]["multi_face_frame_ratio"],
            "reals_used": ident["identities_assumed_by_spec"], "pseudo_identity_cluster_sizes": check["cluster_sizes"],
            "roc": {k: {q: m[q] for q in ("auc", "eer", "far_0.01", "far_0.001")} for k, m in main_res.items()},
            "fake_primary_video_median": public["primary"]["video_cross_median"]["p50"],
            "fake_changed_video_median": public["changed"]["video_cross_median"]["p50"],
        })

        # ---- 參數掃描 ----
        if sweep_records:
            log("參數掃描彙整")
            t = time.perf_counter()
            sweep_rows, sweep_meta = analysis.sweep_analysis(sweep_records, labels, grid, base,
                                                             id_data["labels"])
            write_csv(args.out / "sweep.csv", sweep_rows)
            write_json(args.out / "sweep_meta.json", sweep_meta)
            plots.sweep(args.out / "fig_sweep.png", sweep_rows, base)
            timing["sweep_analyze"] = {"seconds": time.perf_counter() - t}
            keys = {"fps": "fps", "short_side": "short", "det_size": "det", "det_thresh": "thresh"}
            md += ["## 參數影響（一次改一項；完整 54 組見 sweep.csv）", "",
                   f"子集 {sweep_meta['videos']} 支（REAL {sweep_meta['reals']}），預期有臉 "
                   f"{sweep_meta['expected_videos']} 支；解碼中位數 {sweep_meta['decode_s_median']:.2f} s/支。", ""]
            ofat = []
            for factor in keys:
                for r in sorted((r for r in sweep_rows
                                 if all(r[f] == base[keys[f]] for f in keys if f != factor)),
                                key=lambda r: r[factor]):
                    mark = "（基準）" if r[factor] == base[keys[factor]] else ""
                    ofat.append([factor, f"{r[factor]:g}{mark}", pct(r["miss_ratio"], 3),
                                 pct(r["primary_miss_ratio"], 3), pct(r["multi_face_ratio"]),
                                 f"{r['det_ms_median']:.1f}", f"{r['ms_per_frame_mean']:.1f}",
                                 f"{r['est_s_per_video_median']:.2f}", f"{r['stability_cos_median']:.4f}",
                                 f"{r['stability_cos_p10']:.4f}", num(r["cross_video_cos_median"]),
                                 num(r["cross_video_cos_p5"]), num(r["cross_cluster_cos_p99"])])
            md.append(table(["參數", "值", "無臉幀", "主角臉缺漏", "多臉幀", "偵測 ms 中位", "每幀 ms 平均",
                             "每支秒數", "同片跨幀 cos 中位", "同片跨幀 cos p10", "跨片同群 cos 中位", "跨片同群 cos p5",
                             "跨群 cos p99"], ofat))

    # ---- 漏檢原因診斷 ----
    if "diag" in stages:
        import miss_diag

        log("漏檢原因診斷")
        t = time.perf_counter()
        # 基準門檻漏檢太少時，逐步提高門檻，直到有足夠多組出現漏檢
        for diag_thresh in cfg["diag_thresholds"]:
            stats = []
            for name, rec in main_records.items():
                v = analysis.View(rec, base["short"], base["det"], diag_thresh, base["fps"])
                stats.append((-int((v.counts == 0).sum()), float(v.score.min()) if v.score.size else 0.0, name))
            picked, seen = [], set()
            for neg, _, name in sorted(stats):
                if neg < 0 and groups_of[name] not in seen:
                    picked.append(name)
                    seen.add(groups_of[name])
                if len(picked) == cfg["miss_top"]:
                    break
            if len(picked) == cfg["miss_top"]:
                break
        diag_base = {**base, "thresh": diag_thresh}
        log(f"漏檢診斷使用 det_thresh={diag_thresh:g}，影片：{picked}")
        diag_app = common.load_app(cfg["model_root"], "cpu", diag_thresh, [base["det"]],
                                   modules=("detection", "landmark_3d_68"))
        diag = {"det_thresh": diag_thresh, "videos": {}}
        for name in picked:
            with common.ZipVideo(cfg["zip"], cfg["zip_prefix"], name, args.work_dir / "video_tmp") as path:
                found = miss_diag.diagnose(diag_app, path, main_records[name], diag_base)
            diag["videos"][name] = {"label": labels[name], "original": groups_of[name], **found}
            log(f"診斷 {name}：漏檢 {found['miss_frames']} 幀")
        write_json(args.out / "miss_diag.json", diag)
        timing["diag"] = {"seconds": time.perf_counter() - t}

    if "analyze" in stages:
        (args.out / "tables.md").write_text("\n".join(md), encoding="utf-8")

    # ---- 執行紀錄 ----
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    models = {}
    for f in ("det_10g.onnx", "w600k_r50.onnx", "1k3d68.onnx"):
        p = Path(cfg["model_root"]) / "models" / "buffalo_l" / f
        if p.exists():
            models[f] = hashlib.sha256(p.read_bytes()).hexdigest()

    def stage_perf(records, key):
        if not records:
            return None
        det = np.concatenate([r[f"{key}_det_ms"] for r in records.values()])
        emb = np.concatenate([r[f"{key}_emb_ms"] for r in records.values()])
        dec = [r["info"]["decode_s"] for r in records.values()]
        return {"frames": int(det.size), "det_ms_median": float(np.median(det)),
                "emb_ms_median": float(np.median(emb)), "decode_s_per_video_median": float(np.median(dec)),
                "resolutions": sorted({f"{r['info']['width']}x{r['info']['height']}" for r in records.values()}),
                "source_fps_range": [min(r["info"]["source_fps"] for r in records.values()),
                                     max(r["info"]["source_fps"] for r in records.values())]}

    info = {
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total_seconds": time.perf_counter() - t_start,
        "command": [Path(sys.executable).as_posix(), "-I", *sys.argv],
        "config": cfg, "stages": sorted(stages), "work_dir": str(args.work_dir),
        "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
        "cpu_count": os.cpu_count(), "load_average_at_end": os.getloadavg(),
        "packages": packages, "model_sha256": models,
        "zip_bytes": Path(cfg["zip"]).stat().st_size,
        "counts": {"reals": len(reals), "fakes": len(main_list) - len(reals), "sweep_videos": len(sweep_list)},
        "timing": {**load_info, **timing},
        "performance_main": stage_perf(main_records, common.config_key(base["short"], base["det"])),
        "errors": errors, "headline": headline,
    }
    write_json(args.out / "run_info.json", info)
    log(f"完成，總耗時 {info['total_seconds'] / 60:.1f} 分鐘；錯誤 {sum(len(v) for v in errors.values())} 支")
    log(f"輸出：{args.out}")


if __name__ == "__main__":
    main()
