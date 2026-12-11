#!/usr/bin/env python3
"""Run provided demo against a reference library; save results and heatmaps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "video_copy_demo"))
import numpy as np
import app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["pHash", "ResNet18"], default="pHash")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    threshold = args.threshold if args.threshold is not None else (0.82 if args.method == "pHash" else 0.90)
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    output = ROOT / "results" / args.method
    output.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data/features" / args.method
    cache.mkdir(parents=True, exist_ok=True)
    if args.method == "ResNet18":
        _, _, device = app.get_resnet()
        model_id = "torchvision.ResNet18_Weights.IMAGENET1K_V1"
    else:
        device = "cpu"
        model_id = "provided-demo-phash-64"
    core_digest = hashlib.sha256((ROOT / "video_copy_demo/app.py").read_bytes()).hexdigest()
    indexed = []
    start = time.perf_counter()
    for ref in manifest["references"]:
        path = ROOT / ref["path"]
        identity = hashlib.sha256(path.read_bytes() + f"{model_id}:1fps:{core_digest}".encode()).hexdigest()
        cached = cache / f"{identity}.npz"
        if cached.exists():
            with np.load(cached) as data:
                times, features, duration = data["times"], data["features"], float(data["duration"])
        else:
            times, frames, duration = app.read_video(str(path), 1.0)
            features = app.extract_features(frames, args.method)
            np.savez_compressed(cached, times=times, features=features, duration=duration)
        indexed.append((ref, times, features, duration))
    index_seconds = time.perf_counter() - start
    rows = []
    for query in manifest["queries"]:
        tic = time.perf_counter()
        qt, frames, qduration = app.read_video(str(ROOT / query["path"]), 1.0)
        features = app.extract_features(frames, args.method)
        candidates = []
        best_matrix = None
        best_times = None
        best_match = None
        for ref, rt, rf, rduration in indexed:
            matrix = app.pairwise_similarity(rf, features, args.method)
            match = app.temporal_match(rt, qt, matrix, threshold, 1.0)
            if match:
                candidates.append((match["rank"], ref, rt, match, matrix, rduration))
        row = {"query": query["id"], "expected_reference": query["expected_reference"],
               "reference": None, "reference_interval": None, "query_interval": None,
               "score": None, "query_coverage": 0.0}
        if candidates:
            _, ref, rt, match, matrix, rduration = max(candidates, key=lambda x: x[0])
            first, last = match["pairs"][0], match["pairs"][-1]
            rinterval = [float(rt[first[1]]), min(float(rt[last[1]]) + 1, rduration)]
            qinterval = [float(qt[first[0]]), min(float(qt[last[0]]) + 1, qduration)]
            row.update(reference=ref["id"], reference_interval=rinterval, query_interval=qinterval,
                       score=match["mean"], query_coverage=len(match["pairs"]) / len(qt))
            if ref["id"] == query["expected_reference"]:
                expected = query["expected_reference_interval"]
                row["reference_endpoint_mae_seconds"] = sum(abs(a-b) for a,b in zip(rinterval, expected)) / 2
            best_matrix, best_times, best_match = matrix, rt, match
        else:
            ref, rt, rf, _ = indexed[0]
            best_matrix = app.pairwise_similarity(rf, features, args.method)
            best_times = rt
        row["query_seconds"] = time.perf_counter() - tic
        row["source_decision_correct"] = row["reference"] == query["expected_reference"]
        fig = app.make_heatmap(best_times, qt, best_matrix, best_match)
        fig.savefig(output / f"{query['id']}.png", dpi=100)
        app.plt.close(fig)
        rows.append(row)
    report = {"method": args.method, "device": device, "threshold": threshold,
              "threshold_status": "inherited demonstration default; not calibrated",
              "sampling_interval_seconds": 1, "minimum_run_samples": 3,
              "model": model_id, "core_sha256": core_digest, "numpy": np.__version__,
              "index_seconds": index_seconds, "reference_count": len(indexed),
              "warning": "Small demo with one reference film. Not a benchmark accuracy estimate. Timings exclude plotting; index time may use cache.",
              "queries": rows}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
