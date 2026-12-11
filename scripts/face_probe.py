#!/usr/bin/env python3
"""DFDC 單支影片試跑：抽幀、SCRFD 人臉偵測、ArcFace 特徵（InsightFace buffalo_l）。

課堂、非商業研究用途。影格與結果只寫到 --out 指定的資料夾（請放在專案外）。
執行：python -I scripts/face_probe.py --real R.mp4 --fake F.mp4 --out DIR --model-root DIR
"""

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from insightface.app import FaceAnalysis

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --provider 對應的 onnxruntime providers（排第一個的是必須實際啟用的主要 provider）
PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt-fp16": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
}


def installed_versions(names):
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def peak_rss_mb():
    """本行程的實體記憶體峰值（不含 GPU 驅動另外配置的部分）。"""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def all_sessions(app):
    """各模型實際用到的 session。SCRFD 會依輸入尺寸另建固定形狀的衍生 session。"""
    found = {}
    for name, model in app.models.items():
        found[name] = model.session
        for (w, h), session in getattr(model, "resolution_sessions", {}).items():
            if session is not model.session:
                found[f"{name}@{w}x{h}"] = session
    return found


def count_profile_nodes(app):
    """結束 onnxruntime profiling，依實際執行的 provider 統計節點事件。"""
    result = {}
    for name, session in all_sessions(app).items():
        path = Path(session.end_profiling())
        events = json.loads(path.read_text(encoding="utf-8"))
        calls, micros = Counter(), Counter()
        for event in events:
            provider = event.get("args", {}).get("provider")
            if event.get("cat") == "Node" and provider:
                calls[provider] += 1
                micros[provider] += event.get("dur", 0)
        result[name] = {"node_events": dict(calls), "node_time_ms": {k: v / 1000 for k, v in micros.items()},
                        "profile_file": str(path)}
    return result


def sample_frames(path, fps_out, short_side):
    """依時間點 k / fps_out 取最接近的原始影格，短邊縮到 short_side。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        raise RuntimeError(f"讀不到 FPS：{path}")

    frames, msec, index, k = [], [], 0, 0
    target = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index == target:
            h, w = frame.shape[:2]
            scale = short_side / min(h, w)
            if scale != 1:
                interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=interp)
            frames.append((index, frame))
            msec.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            k += 1
            target = round(k * src_fps / fps_out)
        index += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"沒有抽到任何影格：{path}")
    return frames, {"source_fps": src_fps, "decoded_frames": index, "sampled_msec": msec}


def stats(values):
    if len(values) == 0:
        return None
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "p5": float(np.percentile(a, 5)),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def process(app, path, label, args):
    t0 = time.perf_counter()
    frames, info = sample_frames(path, args.fps, args.short_side)
    decode_s = time.perf_counter() - t0

    per_frame, embeddings = [], []
    raw = {"face_frame": [], "bbox": [], "det_score": [], "kps": [], "embedding": []}
    for index, image in frames:
        t = time.perf_counter()
        faces = app.get(image)
        elapsed_ms = (time.perf_counter() - t) * 1000
        faces = sorted(faces, key=lambda f: float(f.bbox[0]))
        records = []
        for face in faces:
            x1, y1, x2, y2 = (float(v) for v in face.bbox)
            records.append({
                "bbox": [x1, y1, x2, y2],
                "width": x2 - x1,
                "height": y2 - y1,
                "det_score": float(face.det_score),
            })
            embeddings.append((index, np.asarray(face.normed_embedding, dtype=np.float64)))
            raw["face_frame"].append(index)
            raw["bbox"].append(np.asarray(face.bbox, dtype=np.float32))
            raw["det_score"].append(np.float32(face.det_score))
            raw["kps"].append(np.asarray(face.kps, dtype=np.float32))
            raw["embedding"].append(np.asarray(face.normed_embedding, dtype=np.float32))
        per_frame.append({"source_index": index, "elapsed_ms": elapsed_ms, "faces": records})

    # 畫框影格：最多 --save-frames 張，平均取樣（僅供人工檢查）
    saved = []
    n_save = min(args.save_frames if label == "real" else 0, len(frames))
    for i in np.linspace(0, len(frames) - 1, n_save).round().astype(int):
        index, image = frames[i]
        canvas = image.copy()
        for r in per_frame[i]["faces"]:
            x1, y1, x2, y2 = (round(v) for v in r["bbox"])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(canvas, f"{r['det_score']:.3f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        out = args.out / f"{label}_frame{index:03d}.jpg"
        if not cv2.imwrite(str(out), canvas):
            raise RuntimeError(f"寫入失敗：{out}")
        saved.append(str(out))

    all_faces = [r for f in per_frame for r in f["faces"]]
    counts = [len(f["faces"]) for f in per_frame]
    detected = sum(c > 0 for c in counts)
    times = [f["elapsed_ms"] for f in per_frame]
    summary = {
        "file": path.name,
        **info,
        "sampled_frames": len(frames),
        "sampled_size_wh": [frames[0][1].shape[1], frames[0][1].shape[0]],
        "frames_with_face": detected,
        "frames_with_face_ratio": detected / len(frames),
        "total_faces": len(all_faces),
        "faces_per_frame": counts,
        "faces_per_frame_histogram": dict(sorted(Counter(counts).items())),
        "det_score": stats([r["det_score"] for r in all_faces]),
        "bbox_width_px": stats([r["width"] for r in all_faces]),
        "bbox_height_px": stats([r["height"] for r in all_faces]),
        "detect_and_embed_ms": stats(times),
        "detect_and_embed_total_s": sum(times) / 1000,
        "decode_and_resize_s": decode_s,
        "saved_frames": saved,
        "per_frame": per_frame,
    }
    n = len(raw["face_frame"])
    arrays = {
        "frame_index": np.array([i for i, _ in frames], dtype=np.int32),
        "frame_msec": np.array(info["sampled_msec"], dtype=np.float64),
        # 縮放後像素的雜湊與灰階小圖：用來確認兩台機器解出的是同一批影格
        "frame_sha256": np.array([hashlib.sha256(im.tobytes()).hexdigest() for _, im in frames]),
        "frame_thumb": np.stack([
            cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (im.shape[1] // 8, im.shape[0] // 8),
                       interpolation=cv2.INTER_AREA) for _, im in frames]),
        "elapsed_ms": np.array(times, dtype=np.float64),
        "face_frame": np.array(raw["face_frame"], dtype=np.int32),
        "bbox": np.array(raw["bbox"], dtype=np.float32).reshape(n, 4),
        "det_score": np.array(raw["det_score"], dtype=np.float32),
        "kps": np.array(raw["kps"], dtype=np.float32).reshape(n, 5, 2),
        "embedding": np.array(raw["embedding"], dtype=np.float32).reshape(n, 512),
    }
    return summary, embeddings, arrays


def unit(v):
    return v / np.linalg.norm(v)


def pairwise_cross_frame(embeddings):
    """不同影格之間的臉兩兩 cosine（特徵已 L2 正規化）。"""
    if len(embeddings) < 2:
        return None, None
    idx = np.array([i for i, _ in embeddings])
    m = np.stack([e for _, e in embeddings])
    sim = m @ m.T
    upper = np.triu(np.ones_like(sim, dtype=bool), k=1)
    all_pairs = sim[upper & (idx[:, None] != idx[None, :])]
    # 相鄰抽樣幀：只取兩邊都有臉的連續抽樣幀
    order = sorted(set(idx.tolist()))
    adjacent = []
    for a, b in zip(order, order[1:]):
        adjacent.extend(sim[np.ix_(idx == a, idx == b)].ravel().tolist())
    return stats(all_pairs), stats(adjacent)


def fmt(s, digits=4):
    if s is None:
        return "—"
    return " / ".join(f"{s[k]:.{digits}f}" for k in ("min", "p5", "median", "mean", "p95", "max"))


def markdown(result):
    env, videos, sim = result["environment"], result["videos"], result["similarity"]
    r, f = videos["real"], videos["fake"]
    lines = [
        "# DFDC 人臉偵測＋ArcFace 試跑摘要",
        "",
        f"- REAL：`{r['file']}`　FAKE：`{f['file']}`",
        f"- 模型：buffalo_l（detection + recognition），det_size={env['det_size']}，det_thresh={env['det_thresh']}",
        f"- Provider：{', '.join(env['providers_in_use'])}",
        f"- 模型載入 {result['timing']['model_load_s']:.2f} s、暖機 {result['timing']['warmup_s']:.2f} s（皆不計入每幀耗時）",
        f"- 全程 {result['timing']['script_total_s']:.2f} s",
        "",
        "| 項目 | REAL | FAKE |",
        "|---|---|---|",
    ]
    rows = [
        ("抽幀數", lambda v: v["sampled_frames"]),
        ("抽幀尺寸 (寬×高)", lambda v: "×".join(map(str, v["sampled_size_wh"]))),
        ("有臉幀數（比例）", lambda v: f"{v['frames_with_face']}（{v['frames_with_face_ratio']:.1%}）"),
        ("每幀臉數分布 {臉數: 幀數}", lambda v: v["faces_per_frame_histogram"]),
        ("臉總數", lambda v: v["total_faces"]),
        ("偵測分數 min / median", lambda v: "—" if v["det_score"] is None else
            f"{v['det_score']['min']:.4f} / {v['det_score']['median']:.4f}"),
        ("框寬 px min / median / max", lambda v: "—" if v["bbox_width_px"] is None else
            " / ".join(f"{v['bbox_width_px'][k]:.1f}" for k in ("min", "median", "max"))),
        ("框高 px min / median / max", lambda v: "—" if v["bbox_height_px"] is None else
            " / ".join(f"{v['bbox_height_px'][k]:.1f}" for k in ("min", "median", "max"))),
        ("每幀偵測＋特徵 ms median / mean / p95 / max", lambda v:
            " / ".join(f"{v['detect_and_embed_ms'][k]:.1f}" for k in ("median", "mean", "p95", "max"))),
        ("解碼＋縮放 s（整支）", lambda v: f"{v['decode_and_resize_s']:.2f}"),
    ]
    lines += [f"| {name} | {get(r)} | {get(f)} |" for name, get in rows]
    lines += [
        "",
        "## Cosine 相似度（min / p5 / median / mean / p95 / max）",
        "",
        f"- REAL 跨幀兩兩：{fmt(sim['real_cross_frame_pairs'])}",
        f"- REAL 相鄰抽樣幀：{fmt(sim['real_adjacent_frames'])}",
        f"- FAKE 跨幀兩兩（參考）：{fmt(sim['fake_cross_frame_pairs'])}",
        f"- REAL 各臉 vs REAL 平均：{fmt(sim['real_faces_vs_real_mean'])}",
        f"- FAKE 各臉 vs REAL 平均：{fmt(sim['fake_faces_vs_real_mean'])}",
        f"- 同一抽樣幀、同順位臉 REAL vs FAKE：{fmt(sim['real_vs_fake_same_frame'])}",
        f"- **REAL 平均 vs FAKE 平均 cosine：{sim['cos_real_mean_vs_fake_mean']}**",
        "",
        "僅單一配對影片的試跑，不可當作偵測 deepfake 的效能結論。",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--fake", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="輸出資料夾（不可在專案內）")
    parser.add_argument("--model-root", type=Path, required=True, help="InsightFace 模型根目錄")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--short-side", type=int, default=720)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--det-thresh", type=float, default=0.5)
    parser.add_argument("--provider", choices=list(PROVIDERS), default="cpu")
    parser.add_argument("--save-npz", action="store_true",
                        help="把每幀偵測框、分數、5 點 landmark、512 維特徵存成 --out 下的 .npz")
    parser.add_argument("--ort-profile", action="store_true",
                        help="開啟 onnxruntime profiling 統計各 provider 執行的節點（會拖慢，不要用來量速度）")
    parser.add_argument("--save-frames", type=int, default=3, choices=range(0, 4))
    args = parser.parse_args()

    start = time.perf_counter()
    args.out = args.out.resolve()
    if args.out == PROJECT_ROOT or PROJECT_ROOT in args.out.parents:
        parser.error("--out 不可放在專案資料夾內")
    args.out.mkdir(parents=True, exist_ok=True)

    providers = PROVIDERS[args.provider]
    extra = {}
    if args.provider.startswith("tensorrt"):
        cache = args.out / f"trt_cache_{args.provider}"
        cache.mkdir(exist_ok=True)
        trt = {"trt_fp16_enable": "1" if args.provider == "tensorrt-fp16" else "0",
               "trt_engine_cache_enable": "1", "trt_engine_cache_path": str(cache)}
        extra["provider_options"] = [trt] + [{} for _ in providers[1:]]
    if args.ort_profile:
        options = onnxruntime.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(args.out / f"ortprof_{args.provider}")
        extra["sess_options"] = options

    t = time.perf_counter()
    app = FaceAnalysis(name="buffalo_l", root=str(args.model_root),
                       allowed_modules=["detection", "recognition"], providers=providers, **extra)
    app.prepare(ctx_id=0, det_thresh=args.det_thresh, det_size=(args.det_size, args.det_size))
    load_s = time.perf_counter() - t
    # onnxruntime 載不到 GPU 函式庫時會默默退回 CPU，這裡直接擋下
    if args.provider != "coreml":
        for key, model in app.models.items():
            active = model.session.get_providers()
            if active[0] != providers[0]:
                raise RuntimeError(f"{key} 要求 {providers[0]}，實際為 {active}")

    # 暖機：偵測跑一次空白圖，辨識跑一次空白對齊臉，避免首次推論計入耗時
    t = time.perf_counter()
    app.get(np.zeros((1280, 720, 3), np.uint8))
    app.models["recognition"].get_feat(np.zeros((112, 112, 3), np.uint8))
    warmup_s = time.perf_counter() - t

    videos, embeddings, arrays = {}, {}, {}
    for label, path in (("real", args.real), ("fake", args.fake)):
        videos[label], embeddings[label], arrays[label] = process(app, path, label, args)
    node_placement = count_profile_nodes(app) if args.ort_profile else None

    real, fake = embeddings["real"], embeddings["fake"]
    real_pairs, real_adjacent = pairwise_cross_frame(real)
    fake_pairs, _ = pairwise_cross_frame(fake)
    sim = {
        "real_cross_frame_pairs": real_pairs,
        "real_adjacent_frames": real_adjacent,
        "fake_cross_frame_pairs": fake_pairs,
        "real_faces_vs_real_mean": None,
        "fake_faces_vs_real_mean": None,
        "real_vs_fake_same_frame": None,
        "cos_real_mean_vs_fake_mean": None,
    }
    if real and fake:
        # 平均向量：所有臉的 L2 正規化特徵取平均後，再正規化算 cosine
        real_mean = unit(np.mean([e for _, e in real], axis=0))
        fake_mean = unit(np.mean([e for _, e in fake], axis=0))
        sim["cos_real_mean_vs_fake_mean"] = float(real_mean @ fake_mean)
        sim["real_faces_vs_real_mean"] = stats([e @ real_mean for _, e in real])
        sim["fake_faces_vs_real_mean"] = stats([e @ real_mean for _, e in fake])
        same = []
        for index in sorted({i for i, _ in real} & {i for i, _ in fake}):
            a = [e for i, e in real if i == index]
            b = [e for i, e in fake if i == index]
            same.extend(float(x @ y) for x, y in zip(a, b))
        sim["real_vs_fake_same_frame"] = stats(same)

    result = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "packages": installed_versions(
                ("insightface", "onnxruntime", "onnxruntime-gpu", "onnx", "opencv-python",
                 "opencv-python-headless", "numpy", "scipy", "scikit-image")),
            "onnxruntime_version": onnxruntime.__version__,
            "opencv_version": cv2.__version__,
            "providers_available": onnxruntime.get_available_providers(),
            "providers_requested": providers,
            "providers_in_use": sorted({p for m in app.models.values()
                                        for p in m.session.get_providers()}),
            "providers_per_model": {k: s.get_providers() for k, s in all_sessions(app).items()},
            "provider_options_per_model": {k: m.session.get_provider_options()
                                           for k, m in app.models.items()},
            "node_placement": node_placement,
            "det_size": args.det_size,
            "det_thresh": args.det_thresh,
            "sample_fps": args.fps,
            "short_side": args.short_side,
        },
        "timing": {"model_load_s": load_s, "warmup_s": warmup_s,
                   "script_total_s": time.perf_counter() - start},
        "memory": {"peak_rss_mb": peak_rss_mb()},
        "videos": videos,
        "similarity": sim,
    }
    json_path = args.out / f"face_probe_{args.provider}.json"
    md_path = args.out / f"face_probe_{args.provider}.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown(result), encoding="utf-8")
    if args.save_npz:
        npz_path = args.out / f"face_probe_{args.provider}.npz"
        np.savez_compressed(npz_path, **{f"{label}_{key}": value
                                         for label, group in arrays.items() for key, value in group.items()})
        print(npz_path)
    print(markdown(result))
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
