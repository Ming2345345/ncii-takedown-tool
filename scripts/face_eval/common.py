"""讀 ZIP、挑樣本、解碼抽幀、偵測與特徵抽取（InsightFace buffalo_l）。

課堂、非商業研究用途。影片一次只解出一支到暫存資料夾，處理完立刻刪除；
影格只留在記憶體，特徵（.npz）只寫到暫存資料夾。
"""

import hashlib
import json
import random
import re
import subprocess
import time
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

MEMBER_RE = re.compile(r"^[a-z]+\.mp4$")
EXTRACT_VERSION = 1  # 抽取邏輯有變就加一，讓舊快取失效


# ---------------------------------------------------------------- 資料集與樣本

def read_metadata(zip_path, prefix):
    out = subprocess.run(["unzip", "-p", str(zip_path), f"{prefix}/metadata.json"],
                         check=True, capture_output=True).stdout
    meta = json.loads(out)
    for name in meta:
        if not MEMBER_RE.match(name):
            raise ValueError(f"metadata 內有非預期檔名：{name!r}")
    return meta


def choose_samples(meta, seed, fakes_per_original, sweep_reals, max_reals=None):
    """全部 REAL＋每支原片隨機挑 N 支 FAKE；依 original 分組。"""
    reals = sorted(n for n, v in meta.items() if v["label"] == "REAL")
    if max_reals:
        reals = sorted(random.Random(seed + 2).sample(reals, min(max_reals, len(reals))))
    fakes = defaultdict(list)
    for name, v in meta.items():
        if v["label"] == "FAKE":
            fakes[v["original"]].append(name)
    rng = random.Random(seed)
    groups = {}
    for real in reals:
        pool = sorted(fakes.get(real, []))
        groups[real] = sorted(rng.sample(pool, min(fakes_per_original, len(pool))))
    sweep = sorted(random.Random(seed + 1).sample(reals, min(sweep_reals, len(reals))))
    return groups, sweep


class ZipVideo:
    """context manager：解出單一影片，離開時刪除。"""

    def __init__(self, zip_path, prefix, name, tmp_dir):
        if not MEMBER_RE.match(name):
            raise ValueError(f"非預期檔名：{name!r}")
        self.zip_path, self.member, self.dir = zip_path, f"{prefix}/{name}", Path(tmp_dir)
        self.path = self.dir / name

    def __enter__(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["unzip", "-o", "-q", "-j", str(self.zip_path), self.member, "-d", str(self.dir)],
                       check=True, capture_output=True)
        return self.path

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
        return False


# ---------------------------------------------------------------- 解碼

def decode_sampled(path, fps_list):
    """解碼一次，取出各抽幀率需要的影格聯集。抽樣點＝round(k × 原始fps / 抽幀fps)。"""
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{path.name}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        raise RuntimeError(f"讀不到 FPS：{path.name}")
    next_k = {f: 0 for f in fps_list}
    frames, index, members = [], 0, []
    while cap.grab():
        hit = []
        for f in fps_list:
            if index == round(next_k[f] * src_fps / f):
                hit.append(f)
                # 抽幀率高於原始 fps 時，跳過重複的目標
                while round(next_k[f] * src_fps / f) <= index:
                    next_k[f] += 1
        if hit:
            ok, frame = cap.retrieve()
            if not ok:
                break
            frames.append((index, frame))
            members.append(hit)
        index += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"沒有抽到任何影格：{path.name}")
    info = {"source_fps": src_fps, "decoded_frames": index,
            "height": frames[0][1].shape[0], "width": frames[0][1].shape[1],
            "decode_s": time.perf_counter() - t0}
    return frames, members, info


def resize_short(frame, short_side):
    h, w = frame.shape[:2]
    scale = short_side / min(h, w)
    if scale == 1:
        return frame, 1.0
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=interp), scale


# ---------------------------------------------------------------- 模型

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
}


def load_app(model_root, provider, det_thresh, det_sizes, modules=("detection", "recognition")):
    from insightface.app import FaceAnalysis

    providers = PROVIDERS[provider]
    app = FaceAnalysis(name="buffalo_l", root=str(model_root),
                       allowed_modules=list(modules), providers=providers)
    app.prepare(ctx_id=0, det_thresh=det_thresh, det_size=(det_sizes[-1], det_sizes[-1]))
    for key, model in app.models.items():
        active = model.session.get_providers()
        if active[0] != providers[0]:  # onnxruntime 會默默退回 CPU，直接擋下
            raise RuntimeError(f"{key} 要求 {providers[0]}，實際為 {active}")
    # 暖機（含 CoreML 首次編譯），不計入每幀耗時
    for size in det_sizes:
        app.det_model.detect(np.zeros((1280, 720, 3), np.uint8), input_size=(size, size))
    if "recognition" in app.models:
        app.models["recognition"].get_feat(np.zeros((112, 112, 3), np.uint8))
    return app


# ---------------------------------------------------------------- 抽取

def config_key(short, det):
    return f"s{short}_d{det}"


def cache_signature(spec):
    blob = json.dumps({"v": EXTRACT_VERSION, **spec}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def extract_video(app, path, fps_list, shorts, det_sizes, det_thresh):
    """回傳可直接 np.savez 的 dict。框座標一律換回原始解析度像素。"""
    from insightface.utils import face_align

    rec = app.models["recognition"]
    frames, members, info = decode_sampled(path, fps_list)
    n = len(frames)
    out = {"frame_index": np.array([i for i, _ in frames], np.int32)}
    for f in fps_list:
        out[f"in_fps{f:g}"] = np.array([f in m for m in members])
    out["luma"] = np.array([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean() for _, im in frames], np.float32)

    faces = defaultdict(lambda: defaultdict(list))
    det_ms = {config_key(s, d): np.zeros(n) for s in shorts for d in det_sizes}
    resize_ms = {s: np.zeros(n) for s in shorts}
    sharp = np.zeros(n, np.float32)
    # 每幀輪流跑各組設定，讓溫度、背景負載對各組的影響一致
    for pos, (_, frame) in enumerate(frames):
        for short in shorts:
            t = time.perf_counter()
            image, scale = resize_short(frame, short)
            resize_ms[short][pos] = (time.perf_counter() - t) * 1000
            if short == shorts[0]:
                small, _ = resize_short(frame, 360)
                sharp[pos] = cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            for det in det_sizes:
                key = config_key(short, det)
                t = time.perf_counter()
                boxes, kps = app.det_model.detect(image, input_size=(det, det), det_thresh=det_thresh)
                det_ms[key][pos] = (time.perf_counter() - t) * 1000
                for j in range(len(boxes)):
                    t = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)  # skimage 的棄用提示
                        crop = face_align.norm_crop(image, landmark=kps[j], image_size=112)
                    emb = rec.get_feat(crop).flatten()
                    emb = emb / np.linalg.norm(emb)
                    ms = (time.perf_counter() - t) * 1000
                    store = faces[key]
                    store["pos"].append(pos)
                    store["bbox"].append(boxes[j, :4] / scale)
                    store["score"].append(boxes[j, 4])
                    store["kps"].append(kps[j] / scale)
                    store["emb"].append(emb)
                    store["emb_ms"].append(ms)
    out["sharpness"] = sharp
    for short in shorts:
        out[f"resize_ms_s{short}"] = resize_ms[short]
    for short in shorts:
        for det in det_sizes:
            key = config_key(short, det)
            store, m = faces[key], len(faces[key]["pos"])
            out[f"{key}_det_ms"] = det_ms[key]
            out[f"{key}_pos"] = np.array(store["pos"], np.int32)
            out[f"{key}_bbox"] = np.array(store["bbox"], np.float32).reshape(m, 4)
            out[f"{key}_score"] = np.array(store["score"], np.float32)
            out[f"{key}_kps"] = np.array(store["kps"], np.float32).reshape(m, 5, 2)
            out[f"{key}_emb"] = np.array(store["emb"], np.float32).reshape(m, 512)
            out[f"{key}_emb_ms"] = np.array(store["emb_ms"], np.float64)
    out["info"] = np.array(json.dumps(info))
    return out


def load_record(path):
    with np.load(path, allow_pickle=False) as z:
        rec = {k: z[k] for k in z.files}
    rec["info"] = json.loads(str(rec["info"]))
    return rec
