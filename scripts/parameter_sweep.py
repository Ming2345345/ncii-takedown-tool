#!/usr/bin/env python3
"""Jetson parameter sweep: reuse features/matrices and keep query-level evidence."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import zipfile

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "video_copy_demo"))
import app
import numpy as np

THRESHOLDS = [.60, .65, .70, .75, .80, .82, .85, .88, .90, .92, .95, .98]
INTERVALS = [.5, 1., 2.]
MIN_SAMPLES = [3, 5, 7]


def iou(a, b):
    intersection = max(0., min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / union if union > 0 else 0.


def summarize(rows):
    positive = [r for r in rows if r["positive"]]
    negative = [r for r in rows if not r["positive"]]
    tp = sum(r["correct_source"] for r in positive)
    fp = sum(r["predicted"] and not r["correct_source"] for r in rows)
    fn = len(positive) - tp
    tn = sum(not r["predicted"] for r in negative)
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/len(positive) if positive else 0.
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    result = {"positive_queries": len(positive), "negative_queries": len(negative),
              "tp_correct_source": tp, "fp_wrong_source_or_negative": fp,
              "fn_missing_or_wrong_source": fn, "tn": tn,
              "precision": precision, "recall": recall, "f1": f1,
              "negative_fpr": sum(r["predicted"] for r in negative)/len(negative) if negative else None,
              "mean_reference_iou_all_positives": statistics.mean(r["reference_iou"] for r in positive) if positive else None,
              "mean_query_iou_all_positives": statistics.mean(r["query_iou"] for r in positive) if positive else None,
              "eligible_positive_queries": sum(r["sample_count"] >= r["min_samples"] for r in positive),
              "latency_mean_seconds": statistics.mean(r["estimated_warm_query_seconds"] for r in rows),
              "latency_p95_seconds": float(np.percentile([r["estimated_warm_query_seconds"] for r in rows], 95))}
    errors = [r["endpoint_mae_seconds"] for r in positive if r["correct_source"]]
    result["endpoint_mae_matched_only_seconds"] = statistics.mean(errors) if errors else None
    for cutoff in [.5, .8]:
        localized = sum(r["correct_source"] and r["reference_iou"] >= cutoff and r["query_iou"] >= cutoff for r in positive)
        predictions = sum(r["predicted"] for r in rows)
        lp = localized / predictions if predictions else 0.
        lr = localized / len(positive) if positive else 0.
        tag = str(int(cutoff*100))
        result[f"localization_recall_iou{tag}"] = lr
        result[f"localization_f1_iou{tag}"] = 2*lp*lr/(lp+lr) if lp+lr else 0.
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k,v in row.items()})


def extract(path, interval, repeats):
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        times, frames, duration = app.read_video(str(path), interval)
        vectors = app.extract_features(frames, CURRENT_METHOD)
        timings.append(time.perf_counter() - start)
    return times, vectors, duration, statistics.mean(timings)


def run(output, repeats):
    global CURRENT_METHOD
    manifest_path = ROOT / "data/sweep/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    configs, detailed, categories, preparation = [], [], [], []
    for method, interval in itertools.product(["pHash", "ResNet18"], INTERVALS):
        CURRENT_METHOD = method
        device = "cpu"
        if method == "ResNet18":
            _, _, device = app.get_resnet()
            if device != "cuda":
                raise RuntimeError("This sweep requires actual Jetson CUDA for ResNet18")
        start = time.perf_counter()
        indexed = [(ref, *extract(ROOT / ref["path"], interval, 1)[:3]) for ref in manifest["references"]]
        index_seconds = time.perf_counter() - start
        queries = []
        for query in manifest["queries"]:
            qt, qf, qduration, extraction_seconds = extract(ROOT / query["path"], interval, repeats)
            start = time.perf_counter()
            matrices = [app.pairwise_similarity(rf, qf, method) for _, rt, rf, rd in indexed]
            queries.append((query, qt, qduration, matrices, extraction_seconds, time.perf_counter()-start))
        preparation.append({"method": method, "interval": interval, "device": device,
                            "reference_index_seconds": index_seconds,
                            "query_extraction_timing_repeats": repeats, "query_count": len(queries)})
        for threshold, minimum in itertools.product(THRESHOLDS, MIN_SAMPLES):
            settings = {"method": method, "device": device, "interval_seconds": interval,
                        "threshold": threshold, "min_samples": minimum,
                        "nominal_min_duration_seconds": minimum*interval}
            rows = []
            for query, qt, qduration, matrices, extraction_seconds, similarity_seconds in queries:
                elapsed = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    candidates = []
                    for (ref, rt, rf, rd), matrix in zip(indexed, matrices):
                        match = app.temporal_match(rt, qt, matrix, threshold, interval, minimum)
                        if match:
                            candidates.append((match["rank"], ref, rt, rd, match))
                    best = max(candidates, key=lambda c: c[0]) if candidates else None
                    elapsed.append(time.perf_counter()-start)
                predicted = best is not None
                positive = query["expected_reference"] is not None
                reference = best[1]["id"] if best else None
                correct = positive and reference == query["expected_reference"]
                row = {**settings, "query": query["id"], "category": query["category"],
                       "positive": positive, "expected_reference": query["expected_reference"],
                       "predicted": predicted, "reference": reference, "correct_source": correct,
                       "sample_count": len(qt), "reference_start": None, "reference_end": None,
                       "query_start": None, "query_end": None, "score": None,
                       "reference_iou": 0., "query_iou": 0., "endpoint_mae_seconds": None,
                       "extraction_mean_seconds": extraction_seconds,
                       "similarity_seconds": similarity_seconds,
                       "alignment_mean_seconds": statistics.mean(elapsed),
                       "estimated_warm_query_seconds": extraction_seconds + similarity_seconds + statistics.mean(elapsed)}
                if best:
                    _, ref, rt, rd, match = best
                    first, last = match["pairs"][0], match["pairs"][-1]
                    ri = [float(rt[first[1]]), min(float(rt[last[1]])+interval, rd)]
                    qi = [float(qt[first[0]]), min(float(qt[last[0]])+interval, qduration)]
                    row.update(reference_start=ri[0], reference_end=ri[1], query_start=qi[0], query_end=qi[1], score=match["mean"])
                    if correct:
                        row["reference_iou"] = iou(ri, query["expected_reference_interval"])
                        row["query_iou"] = iou(qi, query["expected_query_interval"])
                        row["endpoint_mae_seconds"] = statistics.mean(abs(a-b) for a,b in zip(ri, query["expected_reference_interval"]))
                rows.append(row)
            detailed.extend(rows)
            configs.append({**settings, **summarize(rows)})
            for category in sorted({r["category"] for r in rows}):
                categories.append({**settings, "category": category, **summarize([r for r in rows if r["category"] == category])})
        print(json.dumps({"completed_method": method, "interval": interval, "configs_completed": len(configs)}), flush=True)
    write_csv(output / "configurations.csv", configs)
    write_csv(output / "query_results.csv", detailed)
    write_csv(output / "by_category.csv", categories)
    import torch, torchvision
    metadata = {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "app_sha256": hashlib.sha256((ROOT/"video_copy_demo/app.py").read_bytes()).hexdigest(),
                "sweep_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "thresholds": THRESHOLDS, "intervals_seconds": INTERVALS, "min_samples": MIN_SAMPLES,
                "configuration_count": len(configs), "query_prediction_count": len(detailed),
                "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                "torchvision": torchvision.__version__, "gpu": torch.cuda.get_device_name(0),
                "preparation": preparation,
                "timing_definition": "Warm estimate = mean uncached query decode+features over repeats + one similarity computation + mean alignment over repeats. Reuse identical features/matrices for thresholds. Excludes model load, reference index, rendering and file output. Not independently measured end-to-end per configuration.",
                "warning": "Exploratory same-source sweep: 45 positive queries from one reference film and 10 negatives from two films. Not held-out validation/test. FPR denominator is only 10. Variants of the same excerpt are correlated. No statistical confidence or generalization claim."}
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2))
    return configs


def render(output, configs):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for method in ["pHash", "ResNet18"]:
        rows = [r for r in configs if r["method"] == method and r["interval_seconds"] == 1 and r["min_samples"] == 3]
        for ax, metric in zip(axes, ["recall", "negative_fpr", "localization_f1_iou80"]):
            ax.plot([r["threshold"] for r in rows], [r[metric] for r in rows], "o-", label=method)
            ax.set(xlabel="Similarity threshold", ylabel=metric, ylim=(-.03,1.03))
            ax.grid(alpha=.25)
            ax.legend()
    fig.suptitle("Exploratory sweep: 45 positives / 10 negatives; interval=1s, min_samples=3")
    fig.tight_layout()
    fig.savefig(output/"threshold_sensitivity.png", dpi=140)
    plt.close(fig)
    lines = ["# Jetson 參數掃描統計", "", "216 組參數、55 個查詢，共 11880 筆預測。", "",
             "資料：45 個正樣本（3 個參考片段 × 3 個截取位置 × 5 種修改），10 個負樣本（5 個其他影片、5 個同片非重疊片段）。",
             "只有一部參考影片，修改副本彼此相關；本次是探索性參數敏感度分析，沒有獨立驗證／測試切分，不能宣稱泛化準確率。", "",
             "參數：門檻 0.60–0.98（12 個值）、取樣間隔 0.5 / 1 / 2 秒、最短連續匹配 3 / 5 / 7 個取樣點。",
             "最短點數乘以取樣間隔是輸出區間的名義最短時長；部分組合超過 8 秒查詢可提供的取樣點，無法命中是預期行為。", "",
             "## 固定 1 秒取樣、至少 3 點", "", "| 方法 | 門檻 | Precision | Recall | F1 | 負樣本 FPR | 定位 F1@IoU≥0.8 | 全正樣本平均參考 IoU |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in configs:
        if r["interval_seconds"] == 1 and r["min_samples"] == 3:
            lines.append(f"| {r['method']} | {r['threshold']:.2f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['negative_fpr']:.3f} | {r['localization_f1_iou80']:.3f} | {r['mean_reference_iou_all_positives']:.3f} |")
    lines += ["", "## 本樣本上的探索性排序", "", "以下按定位 F1@0.8、全正樣本參考 IoU、F1 排序；不能把這個排序當成已校準的最佳參數。", ""]
    for method in ["pHash", "ResNet18"]:
        best = max((r for r in configs if r["method"] == method), key=lambda r:(r["localization_f1_iou80"], r["mean_reference_iou_all_positives"], r["f1"]))
        lines.append(f"- {method}：門檻 {best['threshold']:.2f}、間隔 {best['interval_seconds']:g} 秒、最短 {best['min_samples']} 點；定位 F1@0.8={best['localization_f1_iou80']:.3f}、Recall={best['recall']:.3f}、負樣本 FPR={best['negative_fpr']:.3f}。")
    lines += ["", "## 指標定義與限制", "", "- 正確來源才計 TP；選錯來源同時計 FP 和 FN。負樣本被判有匹配計 FP。沒有預測時 Precision 定義為 0。",
              "- 定位成功須來源正確，且參考、查詢兩個時間區間的 IoU 都達指定門檻；F1 的分母保留所有預測和正樣本。",
              "- 全正樣本平均 IoU 將漏報與錯誤來源計為 0；端點 MAE 僅計正確來源的命中，不能單獨拿來比較漏報率不同的方法。",
              "- FPR 分母只有 10，每錯一個就增加 0.1；分類別 FPR 的分母只有 5。",
              "- 時間是多次量測組成的暖啟動估計：查詢解碼／特徵平均 + 一次相似度矩陣 + 對齊平均；不是每組參數各自獨立量測的端到端延遲。排除模型載入、參考建索引、繪圖與檔案輸出。",
              "- 時間戳沿用原 Demo 的要求取樣位置，不宣稱影格級定位精度。",
              "", "檔案：`configurations.csv` 為每組統計，`query_results.csv` 為每筆預測，`by_category.csv` 為修改情境分組，`metadata.json` 記錄版本、雜湊與量測設定。"]
    (output/"report.md").write_text("\n".join(lines)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timing-repeats", type=int, default=3)
    args = p.parse_args()
    if args.timing_repeats < 1:
        p.error("--timing-repeats must be positive")
    output = ROOT / "results/sweep"
    output.mkdir(parents=True, exist_ok=True)
    configs = run(output, args.timing_repeats)
    render(output, configs)
    with zipfile.ZipFile(output/"artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output.iterdir():
            if path.name != "artifacts.zip" and path.is_file():
                archive.write(path, path.name)
    print(json.dumps({"status": "complete", "configurations": len(configs), "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
