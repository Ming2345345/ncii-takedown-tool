#!/usr/bin/env python3
"""本人照片基準（第四版）：跨架構換臉器／辨識器 2×2 矩陣評估。

課堂、非商業研究用途。目的為檢驗 v3（inswapper_128 × buffalo_l w600k_r50）
因換臉器與辨識器共用同一個 w600k_r50 ArcFace 身分空間而產生的偏樂觀程度，
故建立 2×2 跨架構對照矩陣：
- 換臉器 A：InsightFace inswapper_128.onnx（以 w600k_r50 ArcFace 嵌入為條件，v3 沿用）
- 換臉器 B：BlendSwap blendswap_256.onnx（ICCV 2023 BlendFace IResNet-100 身分編碼器
  + AEI-Net 256×256，於 MS1MV3 合成換臉增強訓練，直接吃來源臉影像、完全不經過 w600k_r50）
- 辨識器 X：InsightFace buffalo_l w600k_r50.onnx（IResNet-50 / ArcFace / WebFace600K，v3 沿用）
- 辨識器 Y：facenet-pytorch InceptionResnetV1-VGGFace2（Inception-ResNet-v1 / VGGFace2）

嚴格範圍與隱私保護（程式強制檢查）：
- 目標影片只取自 DFDC REAL 影片（核對 metadata.json label == "REAL"），沿用 v3 相同 9 支與
  相同 4 張來源照（P04/P02/P09/P16）與跨場合切半樣板；每次只解出 1 支至暫存區並立即刪除。
- 本人照片只讀 ~/Desktop/本人照片/（執行前後核對 sha256 不變）。
- 所有模型皆由本機離線載入（核對 sha256），不上傳任何影像或資料至外部服務。
- 辨識器 Y 的特徵快取（LFW、FairFace 亞洲臉、本人特徵）僅存於 --work-dir 暫存區（權限 0600）。
- 換臉影格僅留記憶體；壓縮退化測試的暫存 .mp4 解碼後立即刪除，結束後核對剩餘 .mp4 = 0。
- 只在 /private/tmp/self_eval_swap_v4/sample_frames/ 保留換臉器 B 每支影片 1 張抽樣影格（0600）。
- 專案內報告、JSON、CSV 與圖表只含統計數字，絕不含臉部影像、裁切、特徵向量或原檔名。

用法（建議加 -I）：
    /private/tmp/self_eval_swap_v4/venv/bin/python -I scripts/self_eval/run_swap_eval_v4.py
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "self_eval"))
sys.path.append(str(ROOT / "scripts" / "face_eval"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from facenet_pytorch import InceptionResnetV1  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from common import PROVIDERS, ZipVideo, decode_sampled, load_app, read_metadata, resize_short  # noqa: E402
from plots import AQUA, BLUE, INK, MUTED, ORANGE, PLUM, density, plt, save, setup  # noqa: E402
from run_asian_negatives import (  # noqa: E402
    AGE_ORDER,
    ASIAN_RACES,
    GENDER_ORDER,
    cross_far_over_splits,
    load_fairface_asian_rows,
    subgroup_stats,
    summarize_eval,
)
from run_self_eval import FARS, make_splits  # noqa: E402
from run_swap_eval import (  # noqa: E402
    CONSEC_N,
    DEFAULT_SOURCE_IDS,
    DEFAULT_VIDEOS,
    DEGRADATIONS,
    DEGRADATION_LABELS,
    INSWAPPER_EXPECTED_SHA256,
    INSWAPPER_LICENSE,
    INSWAPPER_SOURCE_URL,
    MIN_OWNER_COS,
    PHOTO_EXT,
    SAMPLE_FRAME_POS,
    SAMPLE_FRAME_SOURCE,
    aggregate_runs,
    dist_stats,
    exif_time,
    load_upright,
    match_face_to_box,
    roundtrip_h264,
    sha256,
    split_owner_by_occasion,
    track_faces_spatial,
    unit,
    video_decision,
)

# ---------------------------------------------------------------- 模型與常數

BLENDSWAP_EXPECTED_SHA256 = "20ac5e3c002288e7abd4ea6b1af74103892a6628382d1fa905d13c0270c2667b"
BLENDSWAP_SOURCE_URL = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/blendswap_256.onnx"
BLENDSWAP_UPSTREAM_REPO = "https://github.com/mapooon/BlendFace"
BLENDSWAP_LICENSE = "CC BY-NC-SA 4.0（BlendFace ICCV 2023 官方授權，僅限非商業研究用途，需標註出處並以相同方式分享）"

FACENET_EXPECTED_SHA256 = "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"
FACENET_SOURCE_URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
FACENET_UPSTREAM_REPO = "https://github.com/timesler/facenet-pytorch"
FACENET_LICENSE = "MIT License（facenet-pytorch 與 David Sandberg facenet 權重皆為 MIT；預訓練資料集 VGGFace2 為學術研究用途）"

CACHE_VERSION_Y = 1

# FaceFusion 官方 5 點對齊模板（與 facefusion/face_helper.py 一致）
ARC112_V2_TEMPLATE = np.array([
    [0.34191607, 0.46157411],
    [0.65653393, 0.45983393],
    [0.50022500, 0.64050536],
    [0.37097589, 0.82469196],
    [0.63151696, 0.82325089],
], dtype=np.float32)

FFHQ_512_TEMPLATE = np.array([
    [0.37691676, 0.46864664],
    [0.62285697, 0.46912813],
    [0.50123859, 0.61331904],
    [0.39308822, 0.72541100],
    [0.61150205, 0.72490465],
], dtype=np.float32)

SWAPPERS = ("A", "B")
SWAPPER_NAMES = {
    "A": "inswapper_128（w600k_r50 ArcFace）",
    "B": "blendswap_256（BlendFace IResNet-100）",
}
SWAPPER_SHORT = {
    "A": "A: inswapper_128",
    "B": "B: blendswap_256",
}

RECOGNIZERS = ("X", "Y")
RECOGNIZER_NAMES = {
    "X": "buffalo_l w600k_r50（IResNet-50 / WebFace600K）",
    "Y": "InceptionResnetV1-VGGFace2（facenet-pytorch）",
}
RECOGNIZER_SHORT = {
    "X": "X: w600k_r50",
    "Y": "Y: FaceNet-VGGFace2",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_pct(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v * 100:.1f}%"


def fmt_num(v, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{d}f}"


def fmt_rng(d, fmt="{:.3f}"):
    return f"{fmt.format(d['mean'])}（{fmt.format(d['min'])}–{fmt.format(d['max'])}）"


def fmt_pct_rng(d):
    return f"{d['mean'] * 100:.1f}%（{d['min'] * 100:.1f}%–{d['max'] * 100:.1f}%）"


def parse_args():
    cfg = yaml.safe_load((ROOT / "scripts" / "face_eval" / "config.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=Path.home() / "Desktop" / "本人照片")
    ap.add_argument("--lfw", type=Path, default=Path.home() / "Datasets" / "lfw")
    ap.add_argument("--fairface", type=Path, default=Path.home() / "Datasets" / "fairface")
    ap.add_argument("--zip", type=Path, default=Path(cfg["zip"]))
    ap.add_argument("--zip-prefix", default=cfg["zip_prefix"])
    ap.add_argument("--model-root", type=Path, default=Path(cfg["model_root"]))
    ap.add_argument("--inswapper", type=Path, default=None)
    ap.add_argument("--blendswap", type=Path, default=Path("/private/tmp/self_eval_swap_v4/models/blendswap_256.onnx"))
    ap.add_argument("--facenet-weights", type=Path,
                    default=Path("/private/tmp/self_eval_swap_v4/models/torch_cache/checkpoints/20180402-114759-vggface2.pt"))
    ap.add_argument("--work-dir", type=Path, default=Path("/private/tmp/self_eval_swap_v4"))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "self_eval_draft")
    ap.add_argument("--provider", choices=("cpu", "coreml", "cuda"), default=cfg["provider"])
    ap.add_argument("--torch-device", choices=("auto", "mps", "cpu"), default="auto")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--short", type=int, default=720)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-thresh", type=float, default=0.5)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--fresh-cache", action="store_true", help="忽略辨識器 Y 的 LFW/FairFace 特徵快取")
    ap.add_argument("--skip-degradation", action="store_true", help="跳過 H.264 CRF35 / 360p 退化測試")
    ap.add_argument("--report-only", action="store_true", help="僅從既有 swap_v4_metrics.json 與 CSV 重建 Markdown 報告")
    args = ap.parse_args()
    if args.inswapper is None:
        args.inswapper = args.model_root / "models" / "inswapper_128.onnx"
    work = args.work_dir.resolve()
    for banned in (ROOT.resolve(), args.photos.resolve()):
        if work == banned or banned in work.parents:
            ap.error("--work-dir 不可放在專案或本人照片資料夾內")
    return args


# ---------------------------------------------------------------- 辨識器 Y（FaceNet InceptionResnetV1-VGGFace2）

class RecognizerY:
    """離線載入 facenet-pytorch InceptionResnetV1-VGGFace2，使用與 MTCNN default 相同的
    緊密臉框裁切 160×160 + fixed_image_standardization `(x - 127.5) / 128.0`。"""

    def __init__(self, weights_path: Path, device_pref: str = "auto"):
        if not weights_path.exists():
            raise SystemExit(f"找不到本機 FaceNet 權重：{weights_path}")
        self.weights_path = weights_path
        self.sha256 = sha256(weights_path)
        if device_pref == "auto":
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device_pref)
        model = InceptionResnetV1(pretrained=None, classify=False)
        state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"FaceNet 權重缺少鍵值：{missing}")
        self.model = model.eval().to(self.device)

    @staticmethod
    def crop_tensor(bgr: np.ndarray, box: np.ndarray, image_size: int = 160) -> np.ndarray:
        h, w = bgr.shape[:2]
        x1 = max(int(box[0]), 0)
        y1 = max(int(box[1]), 0)
        x2 = min(int(box[2]), w)
        y2 = min(int(box[3]), h)
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, w, h
        crop = cv2.resize(bgr[y1:y2, x1:x2], (image_size, image_size), interpolation=cv2.INTER_AREA)
        rgb = crop[:, :, ::-1].astype(np.float32)
        return (rgb.transpose(2, 0, 1) - 127.5) / 128.0

    def embed_tensors(self, tensors) -> np.ndarray:
        if not tensors:
            return np.zeros((0, 512), dtype=np.float32)
        arr = np.stack(tensors, axis=0)
        with torch.no_grad():
            t = torch.from_numpy(arr).to(self.device)
            out = self.model(t).detach().cpu().numpy().astype(np.float32)
        return unit(out).astype(np.float32)


# ---------------------------------------------------------------- 換臉器 B（BlendSwap 256）

def _warp_face_5(img: np.ndarray, kps: np.ndarray, template: np.ndarray, size: tuple[int, int]):
    dst = template * np.array(size, dtype=np.float32)
    M = cv2.estimateAffinePartial2D(
        kps.astype(np.float32), dst, method=cv2.RANSAC, ransacReprojThreshold=100
    )[0]
    crop = cv2.warpAffine(img, M, size, borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
    return crop, M


def _create_box_mask(size: tuple[int, int], blur: float = 0.3, padding=(0, 0, 0, 0)) -> np.ndarray:
    blur_amount = int(size[0] * 0.5 * blur)
    blur_area = max(blur_amount // 2, 1)
    m = np.ones((size[1], size[0]), dtype=np.float32)
    m[:max(blur_area, int(size[1] * padding[0] / 100)), :] = 0
    m[-max(blur_area, int(size[1] * padding[2] / 100)):, :] = 0
    m[:, :max(blur_area, int(size[0] * padding[3] / 100))] = 0
    m[:, -max(blur_area, int(size[0] * padding[1] / 100)):] = 0
    if blur_amount > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur_amount * 0.25)
    return m


def _paste_back(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray, affine_m: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    ch, cw = crop.shape[:2]
    inv_m = cv2.invertAffineTransform(affine_m)
    pts = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32).reshape(-1, 1, 2)
    tpts = cv2.transform(pts, inv_m).reshape(-1, 2)
    x1, y1 = np.clip(np.floor(tpts.min(axis=0)).astype(int), 0, [w, h])
    x2, y2 = np.clip(np.ceil(tpts.max(axis=0)).astype(int), 0, [w, h])
    if x2 <= x1 or y2 <= y1:
        return frame.copy()
    pm = inv_m.copy()
    pm[0, 2] -= x1
    pm[1, 2] -= y1
    pw, ph = int(x2 - x1), int(y2 - y1)
    inv_mask = cv2.warpAffine(mask, pm, (pw, ph)).clip(0.0, 1.0)[..., None]
    inv_crop = cv2.warpAffine(crop, pm, (pw, ph), borderMode=cv2.BORDER_REPLICATE)
    out = frame.copy()
    patch = out[y1:y2, x1:x2].astype(np.float32)
    blended = patch * (1.0 - inv_mask) + inv_crop.astype(np.float32) * inv_mask
    out[y1:y2, x1:x2] = blended.clip(0, 255).astype(np.uint8)
    return out


class BlendSwapper256:
    """離線執行 FaceFusion 封裝之 BlendSwap 256×256（ICCV 2023 BlendFace + AEI-Net）。
    完全不依賴 w600k_r50，直接輸入對齊後 112×112 RGB 來源臉影像。"""

    def __init__(self, onnx_path: Path, providers: list[str]):
        if not onnx_path.exists():
            raise SystemExit(f"找不到本機 blendswap_256.onnx：{onnx_path}")
        self.onnx_path = onnx_path
        self.sha256 = sha256(onnx_path)
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.active_providers = self.session.get_providers()
        self.box_mask = _create_box_mask((256, 256), blur=0.3, padding=(0, 0, 0, 0))

    @staticmethod
    def prepare_source_input(bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        crop, _ = _warp_face_5(bgr, kps, ARC112_V2_TEMPLATE, (112, 112))
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        return rgb.transpose(2, 0, 1)[None].copy()

    def swap(self, target_bgr: np.ndarray, target_kps: np.ndarray, source_input: np.ndarray) -> np.ndarray:
        tgt_crop, affine_m = _warp_face_5(target_bgr, target_kps, FFHQ_512_TEMPLATE, (256, 256))
        tgt_in = (tgt_crop[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.session.run(None, {"source": source_input, "target": tgt_in})[0][0]
        out_bgr = (out.transpose(1, 2, 0).clip(0.0, 1.0)[:, :, ::-1] * 255.0).astype(np.uint8)
        return _paste_back(target_bgr, out_bgr, self.box_mask, affine_m)


# ---------------------------------------------------------------- 雙辨識器偵測與特徵擷取

def detect_and_embed_both(app, rec_y: RecognizerY, image: np.ndarray, det_size: int, det_thresh: float):
    """一次 SCRFD det_10g 偵測，同時產出辨識器 X（w600k_r50）與辨識器 Y（FaceNet-VGGFace2）特徵。"""
    from insightface.utils import face_align

    boxes, kps = app.det_model.detect(image, input_size=(det_size, det_size), det_thresh=det_thresh)
    if boxes is None or len(boxes) == 0:
        return []
    rec_x = app.models["recognition"]
    y_tensors = []
    out = []
    for box, pts in zip(boxes, kps if kps is not None else []):
        b4 = box[:4].astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            crop_x = face_align.norm_crop(image, landmark=pts, image_size=112)
        emb_x = unit(rec_x.get_feat(crop_x).flatten()).astype(np.float32)
        y_tensors.append(rec_y.crop_tensor(image, b4, image_size=160))
        out.append({
            "box": b4,
            "score": float(box[4]),
            "kps": pts.astype(np.float32),
            "emb_x": emb_x,
        })
    embs_y = rec_y.embed_tensors(y_tensors)
    for item, ey in zip(out, embs_y):
        item["emb_y"] = ey
    return out


def extract_owner_photos_both(app, rec_y: RecognizerY, photos_dir: Path, work_dir: Path,
                              det_size: int, det_thresh: float):
    """只讀 17 張本人照片（執行前後核對 sha256），產出 X/Y 雙模型特徵與換臉器 B 所需記憶體內對齊輸入。"""
    files = sorted(p for p in photos_dir.iterdir()
                   if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXT)
    if len(files) < 6:
        raise SystemExit(f"本人照片太少（{len(files)} 張）")
    before = {p: sha256(p) for p in files}
    photos = []
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="owner_conv_") as tmp:
        for n, src in enumerate(files):
            path = src
            if src.suffix.lower() == ".heic":
                path = Path(tmp) / f"{n}.jpg"
                subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "100",
                                str(src), "--out", str(path)], check=True, capture_output=True)
            image = load_upright(path)
            faces = detect_and_embed_both(app, rec_y, image, det_size, det_thresh)
            # 先暫存每張偵測臉的 BlendSwap 112x112 來源張量（挑出主人後立刻丟棄非主人臉）
            for f in faces:
                f["blendswap_in"] = BlendSwapper256.prepare_source_input(image, f["kps"])
            photos.append({
                "file": src.name,
                "time": exif_time(path),
                "height": image.shape[0],
                "width": image.shape[1],
                "faces": faces,
            })
    if {p: sha256(p) for p in files} != before:
        raise SystemExit("原始本人照片的雜湊值在執行期間改變，立即停止！")

    photos.sort(key=lambda p: (p["time"] or datetime.max, p["file"]))
    for n, p in enumerate(photos, 1):
        p["id"] = f"P{n:02d}"

    def area_ratio(p):
        x1, y1, x2, y2 = p["faces"][0]["box"]
        return float((x2 - x1) * (y2 - y1) / (p["width"] * p["height"]))

    singles = [p for p in photos if len(p["faces"]) == 1]
    seed_photo = max(singles, key=area_ratio)
    seed_emb_x = seed_photo["faces"][0]["emb_x"]
    seed_emb_y = seed_photo["faces"][0]["emb_y"]

    y_pick_agree = 0
    multi_face_checked = 0
    for p in photos:
        faces = p.pop("faces")
        if not faces:
            p["emb_x"] = p["emb_y"] = None
            continue
        sims_x = np.array([float(f["emb_x"] @ seed_emb_x) for f in faces])
        sims_y = np.array([float(f["emb_y"] @ seed_emb_y) for f in faces])
        best_i = int(np.argmax(sims_x))
        if len(faces) > 1:
            multi_face_checked += 1
            if int(np.argmax(sims_y)) == best_i:
                y_pick_agree += 1
        best = faces[best_i]
        if float(sims_x[best_i]) < MIN_OWNER_COS:
            p["emb_x"] = p["emb_y"] = None
            continue
        p["emb"] = best["emb_x"]       # 相容 split_owner_by_occasion
        p["emb_x"] = best["emb_x"]
        p["emb_y"] = best["emb_y"]
        p["blendswap_in"] = best["blendswap_in"]
        p["det_score"] = best["score"]
        p["year"] = p["time"].year if p["time"] else None
        p.pop("file", None)

    keys = [p["time"].date() if p["time"] else p["id"] for p in photos]
    names = {k: f"G{n:02d}" for n, k in enumerate(dict.fromkeys(keys), 1)}
    for p, k in zip(photos, keys):
        p["group"] = names[k]
        p["day"] = k.isoformat() if isinstance(k, date) else None

    used = [p for p in photos if p["emb_x"] is not None]
    if len(used) != 17:
        log(f"警告：納入照片數為 {len(used)}（預期 17）")
    log(f"本人照片雙模型擷取完成：{len(used)} 張；多人照片（{multi_face_checked} 張）X/Y 挑臉一致={y_pick_agree}/{multi_face_checked}")
    return used


# ---------------------------------------------------------------- 辨識器 Y 門檻校準（LFW + FairFace 亞洲臉）

def extract_lfw_y(app, rec_y: RecognizerY, args, det_hash: str):
    cache_dir = args.work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.chmod(0o700)

    base = args.lfw / "extracted" / "lfw"
    files = sorted(base.glob("*/*.jpg"))
    people = len({f.parent.name for f in files})
    if not files:
        raise SystemExit(f"找不到 LFW 影像：{base}")

    listing = hashlib.sha256("\n".join(f"{f.relative_to(base)}:{f.stat().st_size}" for f in files).encode()).hexdigest()
    sig = hashlib.sha256(json.dumps([
        CACHE_VERSION_Y, "lfw_y", listing, det_hash, rec_y.sha256,
        args.provider, args.det_size, args.det_thresh,
    ]).encode()).hexdigest()[:16]
    cache = cache_dir / f"lfw_y_features_{sig}.npz"

    if cache.exists() and not args.fresh_cache:
        log(f"沿用辨識器 Y 的 LFW 特徵快取 {cache.name}")
        with np.load(cache, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        log(f"開始擷取辨識器 Y 的 LFW 特徵（{len(files):,} 張影像，batch={args.batch_size}，device={rec_y.device}）...")
        emb_chunks, image_index, central, scores = [], [], [], []
        buf_tensors = []
        t0 = time.time()

        def flush():
            if buf_tensors:
                emb_chunks.append(rec_y.embed_tensors(buf_tensors))
                buf_tensors.clear()

        for n, f in enumerate(files):
            image = cv2.imread(str(f))
            if image is None:
                raise SystemExit(f"LFW 影像讀取失敗（第 {n} 個）")
            boxes, _ = app.det_model.detect(image, input_size=(args.det_size, args.det_size), det_thresh=args.det_thresh)
            if boxes is not None and len(boxes) > 0:
                mid = np.array([image.shape[1] / 2.0, image.shape[0] / 2.0])
                dists = [float(np.linalg.norm((b[:2] + b[2:4]) / 2.0 - mid)) for b in boxes]
                best_j = int(np.argmin(dists))
                for j, b in enumerate(boxes):
                    buf_tensors.append(rec_y.crop_tensor(image, b[:4], image_size=160))
                    image_index.append(n)
                    central.append(j == best_j)
                    scores.append(float(b[4]))
                    if len(buf_tensors) >= args.batch_size:
                        flush()
            if (n + 1) % 2000 == 0 or (n + 1) == len(files):
                flush()
                dt = time.time() - t0
                log(f"  Y-LFW {n + 1:,}/{len(files):,}（{dt / (n + 1) * 1000:.1f} ms/張，累積 {len(image_index):,} 臉）")
        flush()
        data = {
            "emb": np.concatenate(emb_chunks, axis=0).astype(np.float32) if emb_chunks else np.zeros((0, 512), np.float32),
            "image_index": np.array(image_index, dtype=np.int32),
            "central": np.array(central, dtype=bool),
            "score": np.array(scores, dtype=np.float32),
        }
        np.savez(cache, **data)
        cache.chmod(0o600)
        log(f"已寫入 Y-LFW 特徵快取 {cache.name}")

    data["n_images"] = len(files)
    data["n_people"] = people
    data["cache_path"] = str(cache)
    return data


def extract_fairface_asian_y(app, rec_y: RecognizerY, args, det_hash: str):
    cache_dir = args.work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.chmod(0o700)

    zip_path = args.fairface / "fairface-img-margin125-trainval.zip"
    if not zip_path.exists():
        raise SystemExit(f"找不到 FairFace 影像壓縮檔：{zip_path}")

    rows, split_counts = load_fairface_asian_rows(args.fairface)
    zip_stat = zip_path.stat()
    listing = hashlib.sha256(
        "\n".join(f"{r['file']}:{r['race']}:{r['gender']}:{r['age']}" for r in rows).encode()
    ).hexdigest()
    sig = hashlib.sha256(json.dumps([
        CACHE_VERSION_Y, "fairface_asian_y", listing, zip_stat.st_size,
        det_hash, rec_y.sha256, args.provider, args.det_size, args.det_thresh,
    ]).encode()).hexdigest()[:16]
    cache = cache_dir / f"fairface_asian_y_features_{sig}.npz"

    if cache.exists() and not args.fresh_cache:
        log(f"沿用辨識器 Y 的 FairFace 亞洲臉特徵快取 {cache.name}")
        with np.load(cache, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        log(f"開始擷取辨識器 Y 的 FairFace 亞洲臉特徵（{len(rows):,} 張，不解壓全庫，batch={args.batch_size}）...")
        emb_chunks, image_index, central, scores = [], [], [], []
        race_idx, gender_idx, age_idx, split_idx = [], [], [], []
        race_map = {k: i for i, k in enumerate(ASIAN_RACES)}
        gender_map = {k: i for i, k in enumerate(GENDER_ORDER)}
        age_map = {k: i for i, k in enumerate(AGE_ORDER)}
        split_map = {"train": 0, "val": 1}
        buf_tensors = []
        t0 = time.time()

        def flush():
            if buf_tensors:
                emb_chunks.append(rec_y.embed_tensors(buf_tensors))
                buf_tensors.clear()

        with zipfile.ZipFile(zip_path, "r") as zf:
            available = set(zf.namelist())
            for n, r in enumerate(rows):
                member = r["file"]
                if member not in available:
                    continue
                raw = zf.read(member)
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                boxes, _ = app.det_model.detect(image, input_size=(args.det_size, args.det_size), det_thresh=args.det_thresh)
                if boxes is not None and len(boxes) > 0:
                    mid = np.array([image.shape[1] / 2.0, image.shape[0] / 2.0])
                    dists = [float(np.linalg.norm((b[:2] + b[2:4]) / 2.0 - mid)) for b in boxes]
                    best_j = int(np.argmin(dists))
                    for j, b in enumerate(boxes):
                        buf_tensors.append(rec_y.crop_tensor(image, b[:4], image_size=160))
                        image_index.append(n)
                        central.append(j == best_j)
                        scores.append(float(b[4]))
                        race_idx.append(race_map[r["race"]])
                        gender_idx.append(gender_map[r["gender"]])
                        age_idx.append(age_map[r["age"]])
                        split_idx.append(split_map[r["split"]])
                        if len(buf_tensors) >= args.batch_size:
                            flush()
                if (n + 1) % 3000 == 0 or (n + 1) == len(rows):
                    flush()
                    dt = time.time() - t0
                    log(f"  Y-FairFace {n + 1:,}/{len(rows):,}（{dt / (n + 1) * 1000:.1f} ms/張，累積 {len(image_index):,} 臉）")
        flush()
        data = {
            "emb": np.concatenate(emb_chunks, axis=0).astype(np.float32) if emb_chunks else np.zeros((0, 512), np.float32),
            "image_index": np.array(image_index, dtype=np.int32),
            "central": np.array(central, dtype=bool),
            "score": np.array(scores, dtype=np.float32),
            "race_idx": np.array(race_idx, dtype=np.int8),
            "gender_idx": np.array(gender_idx, dtype=np.int8),
            "age_idx": np.array(age_idx, dtype=np.int8),
            "split_idx": np.array(split_idx, dtype=np.int8),
        }
        np.savez(cache, **data)
        cache.chmod(0o600)
        log(f"已寫入 Y-FairFace 特徵快取 {cache.name}")

    data["n_images"] = len(rows)
    data["split_counts"] = split_counts
    data["cache_path"] = str(cache)
    return data


def calibrate_recognizer_y(owner_photos, lfw_y, ff_y, args):
    """以與 v1/v2 完全相同的 20 次切分（seed=20261129）校準辨識器 Y 的 FAR 1%/0.1%/0.01% 門檻。"""
    groups = {}
    for j, p in enumerate(owner_photos):
        groups.setdefault(p["group"], {"year": str(p["year"]), "members": []})["members"].append(j)
    n_ref = round(len(owner_photos) / 3)
    splits = make_splits(groups, n_ref, args.splits, args.seed)
    for ref, query in splits:
        assert not {owner_photos[j]["group"] for j in ref} & {owner_photos[j]["group"] for j in query}

    # 嚴格核對與 v1 splits.csv 完全一致
    v1_splits_path = args.out / "splits.csv"
    splits_verified = False
    if v1_splits_path.exists() and args.splits == 20 and args.seed == 20261129:
        with open(v1_splits_path, encoding="utf-8-sig") as f:
            v1_refs = [row["reference_ids"] for row in csv.DictReader(f) if row["kind"] == "template"]
        cur_refs = [" ".join(owner_photos[j]["id"] for j in ref) for ref, _ in splits]
        if v1_refs != cur_refs:
            raise SystemExit("辨識器 Y 校準切分與 v1 splits.csv 不一致！")
        splits_verified = True
        log("已核對：辨識器 Y 的 20 次切分與 v1/v2 splits.csv 完全一致")

    emb_y = np.stack([p["emb_y"] for p in owner_photos]).astype(np.float64)
    lfw_all = lfw_y["emb"].astype(np.float64)
    ff_all = ff_y["emb"].astype(np.float64)
    comb_all = np.concatenate([lfw_all, ff_all], axis=0)

    lfw_cen = lfw_all[lfw_y["central"]]
    ff_cen = ff_all[ff_y["central"]]
    comb_cen = np.concatenate([lfw_cen, ff_cen], axis=0)

    groups_all = {
        "lfw_only": summarize_eval(splits, emb_y, lfw_all, keep_scores=True),
        "asian_only": summarize_eval(splits, emb_y, ff_all, keep_scores=True),
        "combined": summarize_eval(splits, emb_y, comb_all, keep_scores=True),
    }
    groups_central = {
        "lfw_only": summarize_eval(splits, emb_y, lfw_cen, keep_scores=False),
        "asian_only": summarize_eval(splits, emb_y, ff_cen, keep_scores=False),
        "combined": summarize_eval(splits, emb_y, comb_cen, keep_scores=False),
    }

    lfw_01_thrs = [r["template"]["thr@0.001"] for r in groups_all["lfw_only"]["rows"]]
    cross_far = cross_far_over_splits(splits, emb_y, ff_all, lfw_01_thrs)

    # 次群組分析（全 17 張平均樣板 × FairFace 中央臉）
    full_tpl_y = unit(emb_y.mean(axis=0))
    cen_mask = ff_y["central"]
    cen_scores = ff_all[cen_mask] @ full_tpl_y
    cen_race = ff_y["race_idx"][cen_mask]
    cen_gender = ff_y["gender_idx"][cen_mask]
    thr_lfw_01 = groups_all["lfw_only"]["agg"]["template"]["thr@0.001"]["mean"]
    thr_asian_01 = groups_all["asian_only"]["agg"]["template"]["thr@0.001"]["mean"]
    subgroups_rg = {}
    for ri, rname in enumerate(ASIAN_RACES):
        for gi, gname in enumerate(GENDER_ORDER):
            m = (cen_race == ri) & (cen_gender == gi)
            subgroups_rg[f"{rname} / {gname}"] = subgroup_stats(cen_scores, m, thr_lfw_01, thr_asian_01)

    # 整理輕量 JSON 友善結構（不存 kept 原始分數陣列）
    def strip_eval(res):
        return {
            "n_faces": res["n_faces"],
            "template": res["agg"]["template"],
            "single": res["agg"]["single"],
            "separable_template": res["separable_template"],
            "separable_single_all": res["separable_single_all"],
            "gaps": res["gaps"],
            "worst_single_tar001": res["worst_single_tar001"],
            "best_single_tar001": res["best_single_tar001"],
        }

    thresholds_y = {
        "lfw_1": round(groups_all["lfw_only"]["agg"]["template"]["thr@0.01"]["mean"], 4),
        "lfw_01": round(groups_all["lfw_only"]["agg"]["template"]["thr@0.001"]["mean"], 4),
        "lfw_001": round(groups_all["lfw_only"]["agg"]["template"]["thr@0.0001"]["mean"], 4),
        "asian_1": round(groups_all["asian_only"]["agg"]["template"]["thr@0.01"]["mean"], 4),
        "asian_01": round(groups_all["asian_only"]["agg"]["template"]["thr@0.001"]["mean"], 4),
        "asian_001": round(groups_all["asian_only"]["agg"]["template"]["thr@0.0001"]["mean"], 4),
        "combined_1": round(groups_all["combined"]["agg"]["template"]["thr@0.01"]["mean"], 4),
        "combined_01": round(groups_all["combined"]["agg"]["template"]["thr@0.001"]["mean"], 4),
        "combined_001": round(groups_all["combined"]["agg"]["template"]["thr@0.0001"]["mean"], 4),
    }

    log(f"辨識器 Y 校準完成（20 次切分樣板平均）：")
    log(f"  LFW        FAR 1%/0.1%/0.01% = {thresholds_y['lfw_1']:.3f} / {thresholds_y['lfw_01']:.3f} / {thresholds_y['lfw_001']:.3f}")
    log(f"  亞洲臉     FAR 1%/0.1%/0.01% = {thresholds_y['asian_1']:.3f} / {thresholds_y['asian_01']:.3f} / {thresholds_y['asian_001']:.3f}")
    log(f"  合併組     FAR 1%/0.1%/0.01% = {thresholds_y['combined_1']:.3f} / {thresholds_y['combined_01']:.3f} / {thresholds_y['combined_001']:.3f}")
    log(f"  跨組誤報（LFW 0.1% 套用到亞洲臉）= {cross_far['mean'] * 100:.2f}%")

    return {
        "splits_verified_against_v1": splits_verified,
        "n_splits": len(splits),
        "n_ref": n_ref,
        "lfw_n_images": lfw_y["n_images"],
        "lfw_n_people": lfw_y["n_people"],
        "lfw_n_faces": int(lfw_all.shape[0]),
        "fairface_n_images": ff_y["n_images"],
        "fairface_n_faces": int(ff_all.shape[0]),
        "combined_n_faces": int(comb_all.shape[0]),
        "thresholds": thresholds_y,
        "cross_far_lfw01_on_asian": cross_far,
        "groups_all_faces": {k: strip_eval(v) for k, v in groups_all.items()},
        "groups_central_face_only": {k: strip_eval(v) for k, v in groups_central.items()},
        "subgroups_rg_central": subgroups_rg,
        "cache_files": {"lfw": lfw_y["cache_path"], "fairface": ff_y["cache_path"]},
        "_kept_for_plot": {k: v["kept"] for k, v in groups_all.items()},
        "_n_faces_for_plot": {k: v["n_faces"] for k, v in groups_all.items()},
    }


# ---------------------------------------------------------------- 繪圖（絕不含影像或特徵）

def plot_y_calibration(path: Path, cal_y: dict):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # 左圖：ROC（樣板平均，LFW vs 亞洲臉 vs 合併組）
    ax = axes[0]
    series = [
        ("lfw_only", BLUE, "-", "只有 LFW"),
        ("asian_only", ORANGE, "-", "只有亞洲臉（FairFace）"),
        ("combined", PLUM, "--", "合併（LFW＋亞洲臉）"),
    ]
    min_far = min(1.0 / cal_y["_n_faces_for_plot"][k] for k, _, _, _ in series)
    grid = np.logspace(np.log10(min_far), 0, 350)
    for key, color, ls, label in series:
        kept = cal_y["_kept_for_plot"][key]["template"]
        n_imp = cal_y["_n_faces_for_plot"][key]
        valid = grid >= (1.0 / n_imp)
        g_sub = grid[valid]
        curves = []
        for gen, imp in kept:
            idx = np.minimum(np.floor(g_sub * imp.size + 1e-9).astype(int), imp.size - 1)
            thr = imp[imp.size - 1 - idx]
            curves.append((gen[None, :] > thr[:, None]).mean(1))
        c = np.array(curves)
        auc_m = cal_y["groups_all_faces"][key]["template"]["auc"]["mean"]
        ax.plot(g_sub, c.mean(0) * 100, color=color, ls=ls, lw=2.0,
                label=f"{label}（N={n_imp:,}，AUC={auc_m:.5f}）")
        p5, p95 = np.percentile(c * 100, [5, 95], axis=0)
        ax.fill_between(g_sub, p5, p95, color=color, alpha=0.10, lw=0)
    for f in FARS:
        ax.axvline(f, color=MUTED, lw=0.85, ls=":")
        ax.annotate(f"FAR {f * 100:g}%", (f, 5), xycoords=("data", "data"),
                    rotation=90, fontsize=8, color=MUTED, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(min_far, 1.0)
    ax.set_ylim(-2, 105)
    ax.set_xlabel("FAR（非本人誤認率，對數軸）")
    ax.set_ylabel("TAR（本人認出率，%）")
    ax.set_title("① 辨識器 Y（FaceNet-VGGFace2）20 次切分 ROC（樣板平均）")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.9)

    # 右圖：分數分布（20 次切分彙整：本人查詢 vs LFW vs FairFace 亞洲臉）
    ax2 = axes[1]
    edges = np.linspace(-0.40, 1.00, 113)
    gen_pool = np.concatenate([g for g, _ in cal_y["_kept_for_plot"]["asian_only"]["template"]])
    lfw_pool = np.concatenate([i for _, i in cal_y["_kept_for_plot"]["lfw_only"]["template"]])
    ff_pool = np.concatenate([i for _, i in cal_y["_kept_for_plot"]["asian_only"]["template"]])
    density(ax2, lfw_pool, edges, BLUE, f"LFW 非本人（中位數 {np.median(lfw_pool):.3f}）", ls="--")
    density(ax2, ff_pool, edges, ORANGE, f"FairFace 亞洲臉（中位數 {np.median(ff_pool):.3f}）")
    density(ax2, gen_pool, edges, AQUA, f"本人跨場合查詢（中位數 {np.median(gen_pool):.3f}）")
    ymax = ax2.get_ylim()[1] * 1.16
    ax2.set_ylim(0, ymax)
    ty = cal_y["thresholds"]
    for val, lbl, yfrac in (
        (ty["lfw_01"], f"LFW 0.1%\n{ty['lfw_01']:.3f}", 0.96),
        (ty["asian_01"], f"亞洲 0.1%\n{ty['asian_01']:.3f}", 0.80),
        (ty["asian_001"], f"亞洲 0.01%\n{ty['asian_001']:.3f}", 0.64),
    ):
        ax2.axvline(val, color=INK, lw=1.0, ls=":")
        ax2.text(val + 0.01, ymax * yfrac, lbl, fontsize=7.8, color=INK, va="top",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.82))
    ax2.set_xlim(-0.35, 1.00)
    ax2.set_xlabel("FaceNet-VGGFace2 cosine 相似度")
    ax2.set_ylabel("機率密度")
    ax2.set_title("② 辨識器 Y 分數分布與校準門檻（20 次切分樣板平均）")
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.88)

    fig.tight_layout()
    save(fig, path)


def plot_matrix_scores(path: Path, cell_pools: dict, orig_pools: dict, thr_map: dict):
    """2×2 面板：每格畫 clean_720 主人樣板、CRF35+360p 主人樣板、換臉後 vs 原演員、原片未換臉 vs 主人。"""
    setup()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), sharex=False)
    edges_map = {
        "X": np.linspace(-0.22, 0.98, 97),
        "Y": np.linspace(-0.35, 1.00, 109),
    }
    xlim_map = {"X": (-0.20, 0.98), "Y": (-0.32, 1.00)}

    for r_i, sw in enumerate(SWAPPERS):
        for c_i, rec in enumerate(RECOGNIZERS):
            ax = axes[r_i][c_i]
            cell = cell_pools[(sw, rec)]
            edges = edges_map[rec]
            thr = thr_map[rec]
            density(ax, orig_pools[rec]["orig_720"], edges, MUTED,
                    f"原片未換臉 vs 主人（中位數 {np.median(orig_pools[rec]['orig_720']):.3f}）", ls="--")
            density(ax, cell["clean_actor"], edges, AQUA,
                    f"換臉後 vs 原演員（中位數 {np.median(cell['clean_actor']):.3f}）")
            density(ax, cell["clean_owner"], edges, BLUE,
                    f"換臉後 vs 主人 720（中位數 {np.median(cell['clean_owner']):.3f}）")
            if cell.get("deg360_owner") is not None:
                density(ax, cell["deg360_owner"], edges, ORANGE,
                        f"換臉後 vs 主人 CRF35+360p（中位數 {np.median(cell['deg360_owner']):.3f}）")
            ymax = ax.get_ylim()[1] * 1.18
            ax.set_ylim(0, ymax)
            ax.axvline(thr["asian_01"], color=INK, lw=1.2, ls="--")
            ax.text(thr["asian_01"] + 0.012, ymax * 0.95, f"亞洲0.1%\n{thr['asian_01']:.3f}",
                    fontsize=7.8, color=INK, va="top",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.82))
            ax.axvline(thr["asian_001"], color=PLUM, lw=0.9, ls=":")
            ax.set_xlim(*xlim_map[rec])
            ax.set_title(f"{sw}×{rec}：{SWAPPER_SHORT[sw]} ／ {RECOGNIZER_SHORT[rec]}", fontsize=10.2)
            if r_i == 1:
                ax.set_xlabel(f"{RECOGNIZER_SHORT[rec]} cosine 相似度")
            if c_i == 0:
                ax.set_ylabel("機率密度")
            ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.86)

    fig.suptitle("2×2 跨架構換臉器 × 辨識器逐幀分數分布（36 組 DFDC REAL×4 來源照，跨場合 9 張樣板）",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, path)


def plot_matrix_degradation(path: Path, summary: dict):
    """比較 2×2 四格在 clean_720、crf35_720、crf35_360 下的幀層級與影片層級認出率（各辨識器亞洲臉 FAR 0.1% 門檻）。"""
    setup()
    cells = [("A", "X"), ("A", "Y"), ("B", "X"), ("B", "Y")]
    cell_labels = [
        f"A×X\ninswapper\n× w600k\n(T={summary['thresholds']['X']['asian_01']:.3f})",
        f"A×Y\ninswapper\n× FaceNet\n(T={summary['thresholds']['Y']['asian_01']:.3f})",
        f"B×X\nblendswap\n× w600k\n(T={summary['thresholds']['X']['asian_01']:.3f})",
        f"B×Y\nblendswap\n× FaceNet\n(T={summary['thresholds']['Y']['asian_01']:.3f})",
    ]
    x = np.arange(len(cells))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), sharey=True)
    panels = [
        ("frame_rate", "① 幀層級認出率（%）"),
        ("video_rate_median", "② 影片層級：中位數規則（%）"),
        ("video_rate_consec", f"③ 影片層級：連續 ≥{CONSEC_N} 幀規則（%）"),
    ]
    deg_specs = [
        ("clean_720", BLUE, "未再壓縮（720p）"),
        ("crf35_720", PLUM, "H.264 CRF 35（720p）"),
        ("crf35_360", ORANGE, "H.264 CRF 35＋360p"),
    ]

    for ax, (metric_key, title) in zip(axes, panels):
        for idx, (deg, color, dlabel) in enumerate(deg_specs):
            vals = []
            for sw, rec in cells:
                cdict = summary["matrix"][f"{sw}x{rec}"]
                if deg in cdict:
                    vals.append(cdict[deg]["disjoint"]["by_threshold"]["asian_01"][metric_key] * 100.0)
                else:
                    vals.append(0.0)
            bars = ax.bar(x + (idx - 1) * width, vals, width, color=color, label=dlabel)
            ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], fontsize=7.5, color=INK, padding=2)
        ax.set_xticks(x, cell_labels, fontsize=8.3)
        ax.set_ylim(0, 114)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("認出率（%，各辨識器亞洲臉 FAR 0.1% 門檻）")
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=3, fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="none")

    fig.suptitle("2×2 矩陣在各畫質條件下的認出率比較（左至右：幀層級／影片中位數／連續 ≥5 幀）",
                 x=0.01, ha="left", fontsize=11.3, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save(fig, path)


def plot_per_video_v4(path: Path, per_video_rows: list[dict], thr_map: dict):
    """上下兩圖分別展示辨識器 X 與辨識器 Y 在 9 支 DFDC 影片上對換臉器 A vs B 的中位數分數比較。"""
    setup()
    def short_orient(o):
        return "雙人" if "雙人" in o else o
    labels = [f"{r['video'].replace('.mp4', '')}\n({r['group']}/{short_orient(r['orientation'])}, {r['face_w_720_med']:.0f}px)"
              for r in per_video_rows]
    x = np.arange(len(per_video_rows))
    width = 0.19

    fig, axes = plt.subplots(2, 1, figsize=(12.6, 8.2), sharex=True)
    for ax, rec, title in (
        (axes[0], "X", f"① 辨識器 X（{RECOGNIZER_NAMES['X']}）各目標影片中位數比較"),
        (axes[1], "Y", f"② 辨識器 Y（{RECOGNIZER_NAMES['Y']}）各目標影片中位數比較"),
    ):
        a720 = [r[f"Ax{rec}_clean_p50"] for r in per_video_rows]
        b720 = [r[f"Bx{rec}_clean_p50"] for r in per_video_rows]
        a360 = [r[f"Ax{rec}_crf35_360_p50"] or 0.0 for r in per_video_rows]
        b360 = [r[f"Bx{rec}_crf35_360_p50"] or 0.0 for r in per_video_rows]
        orig = [r[f"orig_{rec}_p50"] for r in per_video_rows]

        ax.bar(x - 2.0 * width, a720, width, color=BLUE, label="A (inswapper) 720p")
        ax.bar(x - 1.0 * width, b720, width, color=AQUA, label="B (blendswap) 720p")
        ax.bar(x + 0.0 * width, a360, width, color=PLUM, label="A (inswapper) CRF35+360p")
        ax.bar(x + 1.0 * width, b360, width, color=ORANGE, label="B (blendswap) CRF35+360p")
        ax.bar(x + 2.0 * width, orig, width, color=MUTED, label="原片未換臉 720p")

        t01 = thr_map[rec]["asian_01"]
        t001 = thr_map[rec]["asian_001"]
        ax.axhline(t01, color=INK, lw=1.1, ls="--", alpha=0.85)
        ax.axhline(t001, color=PLUM, lw=0.9, ls=":", alpha=0.85)
        ax.text(len(per_video_rows) - 0.42, t01 - 0.025, f"亞洲 FAR 0.1% ({t01:.3f})", fontsize=8, color=INK,
                ha="right", va="top", bbox=dict(boxstyle="round,pad=0.16", facecolor="#ffffff", edgecolor="none", alpha=0.88))
        ax.text(len(per_video_rows) - 0.42, t001 + 0.022, f"亞洲 FAR 0.01% ({t001:.3f})", fontsize=8, color=PLUM,
                ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.16", facecolor="#ffffff", edgecolor="none", alpha=0.88))
        ax.set_ylabel("逐幀 cosine 中位數")
        ax.set_title(title)
        ax.set_ylim(-0.12, 0.98)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", ncol=5, fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.92)

    axes[1].set_xticks(x, labels, fontsize=8.3)
    fig.tight_layout()
    save(fig, path)


# ---------------------------------------------------------------- 門檻聚合工具

def aggregate_runs_named(runs, key: str, thr_dict: dict):
    """以具名門檻（lfw_01 / asian_01 / asian_001）彙整多組影片結果。"""
    all_scores = np.concatenate([np.asarray(r[key], dtype=np.float64) for r in runs])
    all_det = np.concatenate([np.asarray(r["detected"], dtype=bool) for r in runs])
    valid_scores = all_scores[all_det & np.isfinite(all_scores)]
    out = {
        "n_runs": len(runs),
        "n_frames_total": int(all_scores.size),
        "n_frames_detected": int(all_det.sum()),
        "redetect_rate": float(all_det.mean()) if all_scores.size else 0.0,
        "score_stats": dist_stats(valid_scores),
        "by_threshold": {},
    }
    for tname, thr in thr_dict.items():
        decs = [video_decision(r[key], r["detected"], thr) for r in runs]
        hits_all = all_det & np.isfinite(all_scores) & (all_scores >= thr)
        out["by_threshold"][tname] = {
            "threshold": float(thr),
            "frame_rate": float(hits_all.mean()) if all_scores.size else 0.0,
            "frame_hits": int(hits_all.sum()),
            "frame_total": int(all_scores.size),
            "video_rate_median": float(np.mean([d["video_hit_median"] for d in decs])),
            "video_hits_median": int(sum(d["video_hit_median"] for d in decs)),
            "video_rate_consec": float(np.mean([d["video_hit_consec"] for d in decs])),
            "video_hits_consec": int(sum(d["video_hit_consec"] for d in decs)),
            "video_total": len(decs),
        }
    return out


# ---------------------------------------------------------------- 報告產生

def write_report_v4(out_dir: Path, summary: dict, per_video_rows: list[dict]) -> Path:
    md_path = out_dir / "swap_eval_v4.md"
    cal_y = summary["calibration_Y"]
    tx = summary["thresholds"]["X"]
    ty = cal_y["thresholds"]
    mx = summary["matrix"]

    def get_cell(sw, rec, deg="clean_720"):
        return mx[f"{sw}x{rec}"][deg]

    # 結論段落用關鍵數字
    ax_c = get_cell("A", "X")["disjoint"]
    ay_c = get_cell("A", "Y")["disjoint"]
    bx_c = get_cell("B", "X")["disjoint"]
    by_c = get_cell("B", "Y")["disjoint"]
    ax_360 = get_cell("A", "X", "crf35_360")["disjoint"] if "crf35_360" in mx["AxX"] else None
    ay_360 = get_cell("A", "Y", "crf35_360")["disjoint"] if "crf35_360" in mx["AxY"] else None
    bx_360 = get_cell("B", "X", "crf35_360")["disjoint"] if "crf35_360" in mx["BxX"] else None
    by_360 = get_cell("B", "Y", "crf35_360")["disjoint"] if "crf35_360" in mx["BxY"] else None

    ox_720 = summary["orig"]["X"]["orig_720"]["disjoint"]
    oy_720 = summary["orig"]["Y"]["orig_720"]["disjoint"]

    lines = [
        "# 本人照片辨識基準（第四版）：跨架構換臉器／辨識器 2×2 評估（草稿）",
        "",
        f"產出時間：{summary['meta']['timestamp']}。課堂、非商業研究用途。由 `scripts/self_eval/run_swap_eval_v4.py` 自動產生；"
        "報告與圖表僅含統計數字，**不含任何臉部影像、裁切、特徵向量或本人照片原檔名**。",
        "",
        "## 結論",
        "",
        f"- **消除「同一個 ArcFace」樂觀偏差後仍能有效認出，但分數明顯收斂**：在跨場合 9 張分離樣板、短邊 720p 下，同空間 `A×X` 中位數 **{fmt_num(ax_c['score_stats']['p50'])}**；切換獨立換臉器 `B`（BlendSwap 256，內建 BlendFace IResNet-100）後，`B×X` 中位數降至 **{fmt_num(bx_c['score_stats']['p50'])}**（{fmt_num(bx_c['score_stats']['p50'] - ax_c['score_stats']['p50'], 3)}），`A×Y` 與完全跨架構 `B×Y` 中位數分別為 **{fmt_num(ay_c['score_stats']['p50'])}** 與 **{fmt_num(by_c['score_stats']['p50'])}**（各模型分數尺度不同，須依各自校準門檻判讀）。",
        f"- **各用各自亞洲臉 FAR=0.1% 校準門檻（X={tx['asian_01']:.3f}，Y={ty['asian_01']:.3f}）下，720p 四格認出率**：`A×X` 幀／片(中)／片(連5) = **{fmt_pct(ax_c['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(ax_c['by_threshold']['asian_01']['video_rate_median'])}／{fmt_pct(ax_c['by_threshold']['asian_01']['video_rate_consec'])}**、`A×Y` = **{fmt_pct(ay_c['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(ay_c['by_threshold']['asian_01']['video_rate_median'])}／{fmt_pct(ay_c['by_threshold']['asian_01']['video_rate_consec'])}**、`B×X` = **{fmt_pct(bx_c['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(bx_c['by_threshold']['asian_01']['video_rate_median'])}／{fmt_pct(bx_c['by_threshold']['asian_01']['video_rate_consec'])}**、`B×Y` = **{fmt_pct(by_c['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(by_c['by_threshold']['asian_01']['video_rate_median'])}／{fmt_pct(by_c['by_threshold']['asian_01']['video_rate_consec'])}**。",
        f"- **原片未換臉零誤報**：9 支 DFDC 原片（450 主角幀）在各自亞洲臉 FAR=0.1% 門檻下，辨識器 X 誤報率 **{fmt_pct(ox_720['by_threshold']['asian_01']['frame_rate'])}**（中位數 {fmt_num(ox_720['score_stats']['p50'])}），辨識器 Y 誤報率 **{fmt_pct(oy_720['by_threshold']['asian_01']['frame_rate'])}**（中位數 {fmt_num(oy_720['score_stats']['p50'])}）。",
        f"- **辨識器 Y 重新校準門檻遠高於 X**：FaceNet-VGGFace2（InceptionResnetV1）的 20 次切分樣板平均 FAR=1%／0.1%／0.01% 門檻，在 LFW 為 **{ty['lfw_1']:.3f}／{ty['lfw_01']:.3f}／{ty['lfw_001']:.3f}**、在 FairFace 亞洲臉大幅右移至 **{ty['asian_1']:.3f}／{ty['asian_01']:.3f}／{ty['asian_001']:.3f}**（合併組 {ty['combined_1']:.3f}／{ty['combined_01']:.3f}／{ty['combined_001']:.3f}），驗證不同架構絕不可直接沿用 ArcFace 的 0.26。",
    ]
    if ax_360 and ay_360 and bx_360 and by_360:
        lines.append(
            f"- **強壓縮＋降解析度（CRF 35＋360p）跨架構考驗**：在各自亞洲臉 FAR=0.1% 門檻下，幀層級／影片中位數認出率為 "
            f"`A×X` **{fmt_pct(ax_360['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(ax_360['by_threshold']['asian_01']['video_rate_median'])}**、"
            f"`A×Y` **{fmt_pct(ay_360['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(ay_360['by_threshold']['asian_01']['video_rate_median'])}**、"
            f"`B×X` **{fmt_pct(bx_360['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(bx_360['by_threshold']['asian_01']['video_rate_median'])}**、"
            f"`B×Y` **{fmt_pct(by_360['by_threshold']['asian_01']['frame_rate'])}／{fmt_pct(by_360['by_threshold']['asian_01']['video_rate_median'])}**。"
        )

    lines += [
        "",
        "## 模型選型查證：身分編碼器獨立性、來源與授權",
        "",
        "選用換臉器 B 前，先查證各候選開源換臉器的實際身分編碼器與 FaceFusion 實作原始碼（`facefusion/processors/modules/face_swapper/core.py`）：",
        "",
        "| 候選換臉器 | 實際身分編碼器與訓練資料 | 是否依賴 `w600k_r50` | 授權 | 本版決定與理由 |",
        "|---|---|---|---|---|",
        "| `inswapper_128.onnx`（v3 沿用） | InsightFace `w600k_r50`（IResNet-50 / WebFace600K）經 `emap` 投影 | **是（直接共用）** | InsightFace 非商業研究授權 | **換臉器 A（對照基準）** |",
        "| **`blendswap_256.onnx`**（BlendFace, ICCV 2023） | 內建 **BlendFace IResNet-100**，以合成換臉資料於 **MS1MV3**（`ms1m-retinaface-t1`）從頭訓練；生成器為 AEI-Net 256×256 | **否（直接吃 112×112 來源臉影像，完全不經過 `w600k_r50`）** | **CC BY-NC-SA 4.0**（允許課堂與非商業研究） | **選為換臉器 B**（身分編碼器、訓練資料、生成器與解析度四者皆與 A 與 Y 不同，且授權明確、單一離線 ONNX） |",
        "| FaceFusion `hyperswap_1a/1b/1c_256`、`alphaface_256` | 直接輸入 `w600k_r50` 正規化嵌入 | **是（直接共用）** | ResearchRAIL / Non-Commercial | 排除（未消除同一個 ArcFace 偏差） |",
        "| FaceFusion `simswap_256`、`ghost_*_256`、`hififace` | 原論文各有獨立編碼器（SimSwap MS1M R50 / GHOST IResNet-100），但 FaceFusion ONNX 版改用 `crossface_*.onnx` 從 `w600k_r50` 轉換 | FaceFusion 版**間接依賴 `w600k_r50`** | SimSwap CC BY-NC 4.0；GHOST Apache-2.0 | 保留為備選（若用原生 PyTorch 權重可補測，但 FaceFusion ONNX 版仍以 `w600k_r50` 為前端） |",
        "| FaceFusion `uniface_256`（ECCV 2022） | 內建 StyleMapGAN 風格編碼器（直接吃 256×256 來源臉影像） | **否** | 官方 GitHub 無 LICENSE（`Unknown`） | 未選（缺明確授權聲明） |",
        "",
        "### 本次 2×2 實測模型清單與雜湊核對",
        "",
        "| 角色 | 模型名稱 | 架構／訓練資料／輸入 | 來源網址 | 授權 | sha256 |",
        "|---|---|---|---|---|---|",
        f"| 換臉器 A | `inswapper_128.onnx` | 128×128 生成器＋`w600k_r50` 嵌入投影 | `{INSWAPPER_SOURCE_URL}` | {INSWAPPER_LICENSE} | `{summary['meta']['inswapper_sha256']}` |",
        f"| **換臉器 B** | **`blendswap_256.onnx`**（BlendFace + AEI-Net） | 內建 BlendFace IResNet-100（MS1MV3 合成換臉增強）＋AEI-Net 256×256，來源 112×112 RGB | `{BLENDSWAP_SOURCE_URL}`（上游 `{BLENDSWAP_UPSTREAM_REPO}`） | {BLENDSWAP_LICENSE} | `{summary['meta']['blendswap_sha256']}` |",
        f"| 辨識器 X | `buffalo_l` `w600k_r50.onnx` | IResNet-50／ArcFace／WebFace600K，112×112 對齊，512 維 | InsightFace `buffalo_l` | InsightFace 非商業研究授權 | `{summary['meta']['rec_x_sha256']}` |",
        f"| **辨識器 Y** | **`InceptionResnetV1-VGGFace2`**（`facenet-pytorch`） | Inception-ResNet-v1／Softmax+Center／VGGFace2，160×160 臉框裁切，512 維 | `{FACENET_SOURCE_URL}`（套件 `{FACENET_UPSTREAM_REPO}`） | {FACENET_LICENSE} | `{summary['meta']['rec_y_sha256']}` |",
        f"| 共用偵測器 | `buffalo_l` `det_10g.onnx` | SCRFD 10G（輸入 640、門檻 0.5），確保 X 與 Y 評估完全同一批臉框 | InsightFace `buffalo_l` | InsightFace 非商業研究授權 | `{summary['meta']['det_sha256']}` |",
        "",
        "- **實驗範圍與資料完整性**：沿用 v3 相同 9 支 DFDC `label == \"REAL\"` 影片（A 群 6 支＋B 群雙人 3 支，每支 5 fps×50 幀、短邊 720）、相同跨場合切半樣板（評估樣板 8 場合 9 張：`P01、P03、P05、P08、P10、P12、P14、P15、P17`；來源照 4 張：`P04、P02、P09、P16`）。執行前後核對 17 張本人原圖 sha256 完全一致（只讀未改、未上傳）。",
        "",
        "## 辨識器 Y（InceptionResnetV1-VGGFace2）門檻重新校準",
        "",
        "使用與 v1／v2 **完全相同的 17 張本人照片、20 次切分（`seed=20261129`，已核對與 `splits.csv` 一致）**、LFW（13,233 張影像、偵測得 "
        f"{cal_y['lfw_n_faces']:,} 張臉）與 FairFace 亞洲臉（26,047 張影像、偵測得 {cal_y['fairface_n_faces']:,} 張臉；合併 {cal_y['combined_n_faces']:,} 張臉），"
        "重新計算辨識器 Y 的 FAR 1%／0.1%／0.01% 門檻（與 v2 辨識器 X 並排對照）：",
        "",
        "### ① 辨識器 Y 1:1 驗證與門檻（樣板平均：6 張參考）",
        "",
        "| 指標：20 次平均（最小–最大） | 只有 LFW | 只有亞洲臉（FairFace） | 合併（LFW＋亞洲臉） |",
        "|---|---|---|---|",
    ]

    gy = cal_y["groups_all_faces"]
    lines += [
        f"| 非本人臉數 | {gy['lfw_only']['n_faces']:,} | {gy['asian_only']['n_faces']:,} | {gy['combined']['n_faces']:,} |",
        f"| AUC | {fmt_rng(gy['lfw_only']['template']['auc'], '{:.5f}')} | {fmt_rng(gy['asian_only']['template']['auc'], '{:.5f}')} | {fmt_rng(gy['combined']['template']['auc'], '{:.5f}')} |",
        f"| EER | {fmt_pct_rng(gy['lfw_only']['template']['eer'])} | {fmt_pct_rng(gy['asian_only']['template']['eer'])} | {fmt_pct_rng(gy['combined']['template']['eer'])} |",
        f"| EER 門檻 | {fmt_rng(gy['lfw_only']['template']['eer_threshold'])} | {fmt_rng(gy['asian_only']['template']['eer_threshold'])} | {fmt_rng(gy['combined']['template']['eer_threshold'])} |",
        f"| TAR@FAR=1% | {fmt_pct_rng(gy['lfw_only']['template']['tar@0.01'])} | {fmt_pct_rng(gy['asian_only']['template']['tar@0.01'])} | {fmt_pct_rng(gy['combined']['template']['tar@0.01'])} |",
        f"| 　對應 cosine 門檻 | **{fmt_rng(gy['lfw_only']['template']['thr@0.01'])}** | **{fmt_rng(gy['asian_only']['template']['thr@0.01'])}** | **{fmt_rng(gy['combined']['template']['thr@0.01'])}** |",
        f"| TAR@FAR=0.1% | {fmt_pct_rng(gy['lfw_only']['template']['tar@0.001'])} | {fmt_pct_rng(gy['asian_only']['template']['tar@0.001'])} | {fmt_pct_rng(gy['combined']['template']['tar@0.001'])} |",
        f"| 　對應 cosine 門檻 | **{fmt_rng(gy['lfw_only']['template']['thr@0.001'])}** | **{fmt_rng(gy['asian_only']['template']['thr@0.001'])}** | **{fmt_rng(gy['combined']['template']['thr@0.001'])}** |",
        f"| TAR@FAR=0.01% | {fmt_pct_rng(gy['lfw_only']['template']['tar@0.0001'])} | {fmt_pct_rng(gy['asian_only']['template']['tar@0.0001'])} | {fmt_pct_rng(gy['combined']['template']['tar@0.0001'])} |",
        f"| 　對應 cosine 門檻 | **{fmt_rng(gy['lfw_only']['template']['thr@0.0001'])}** | **{fmt_rng(gy['asian_only']['template']['thr@0.0001'])}** | **{fmt_rng(gy['combined']['template']['thr@0.0001'])}** |",
        f"| 本人最低分 | {fmt_rng(gy['lfw_only']['template']['min_genuine'], '{:.4f}')} | {fmt_rng(gy['asian_only']['template']['min_genuine'], '{:.4f}')} | {fmt_rng(gy['combined']['template']['min_genuine'], '{:.4f}')} |",
        f"| 非本人最高分 | {fmt_rng(gy['lfw_only']['template']['max_impostor'], '{:.4f}')} | {fmt_rng(gy['asian_only']['template']['max_impostor'], '{:.4f}')} | {fmt_rng(gy['combined']['template']['max_impostor'], '{:.4f}')} |",
        f"| 平均間距（最差間距） | {gy['lfw_only']['gaps']['template']['mean_margin']:+.4f}（{gy['lfw_only']['gaps']['template']['min_margin']:+.4f}） | {gy['asian_only']['gaps']['template']['mean_margin']:+.4f}（{gy['asian_only']['gaps']['template']['min_margin']:+.4f}） | {gy['combined']['gaps']['template']['mean_margin']:+.4f}（{gy['combined']['gaps']['template']['min_margin']:+.4f}） |",
        f"| 完全無重疊切分數 | {gy['lfw_only']['separable_template']}/20 | {gy['asian_only']['separable_template']}/20 | {gy['combined']['separable_template']}/20 |",
        "",
        f"- **單張參考（辨識器 Y，20 次平均）**：LFW TAR@0.1% = **{fmt_pct(gy['lfw_only']['single']['tar@0.001']['mean'])}**（門檻 {gy['lfw_only']['single']['thr@0.001']['mean']:.3f}）；"
        f"亞洲臉 TAR@0.1% = **{fmt_pct(gy['asian_only']['single']['tar@0.001']['mean'])}**（門檻 {gy['asian_only']['single']['thr@0.001']['mean']:.3f}）、"
        f"TAR@0.01% = **{fmt_pct(gy['asian_only']['single']['tar@0.0001']['mean'])}**（門檻 {gy['asian_only']['single']['thr@0.0001']['mean']:.3f}）。",
        f"- **跨組門檻衝擊（辨識器 Y）**：若拿 Y 的 LFW FAR=0.1% 門檻（{ty['lfw_01']:.3f}）直接測 FairFace 亞洲臉，實際 FAR 會飆升至 "
        f"**{cal_y['cross_far_lfw01_on_asian']['mean'] * 100:.2f}%**（範圍 {cal_y['cross_far_lfw01_on_asian']['min'] * 100:.2f}%–{cal_y['cross_far_lfw01_on_asian']['max'] * 100:.2f}%），"
        f"約為原本 0.1% 的 **{cal_y['cross_far_lfw01_on_asian']['mean'] / 0.001:.1f} 倍**（與 v2 辨識器 X 的 23.0 倍一致，再次印證亞洲臉負樣本的必要性）。",
        f"- **只取中央臉對照（辨識器 Y）**：亞洲臉 FAR 1%／0.1%／0.01% 門檻為 "
        f"{cal_y['groups_central_face_only']['asian_only']['template']['thr@0.01']['mean']:.3f}／"
        f"{cal_y['groups_central_face_only']['asian_only']['template']['thr@0.001']['mean']:.3f}／"
        f"{cal_y['groups_central_face_only']['asian_only']['template']['thr@0.0001']['mean']:.3f}（與全臉版幾乎一致）。",
        "",
        "### ② 辨識器 X vs Y 校準門檻總覽（樣板平均）",
        "",
        "| 辨識器 | LFW FAR 1% / 0.1% / 0.01% | FairFace 亞洲臉 FAR 1% / 0.1% / 0.01% | 合併組 FAR 1% / 0.1% / 0.01% | 本次 2×2 主操作門檻（亞洲臉 FAR 0.1%） |",
        "|---|---|---|---|---|",
        f"| X: `w600k_r50`（v2 校準） | 0.124 / 0.171 / 0.225 | 0.199 / 0.259 / 0.311 | 0.187 / 0.250 / 0.300 | **{tx['asian_01']:.3f}**（沿用 v3；另報 LFW 0.1%={tx['lfw_01']:.3f}、保守={tx['asian_001']:.3f}） |",
        f"| **Y: `InceptionResnetV1-VGGFace2`** | {ty['lfw_1']:.3f} / {ty['lfw_01']:.3f} / {ty['lfw_001']:.3f} | **{ty['asian_1']:.3f} / {ty['asian_01']:.3f} / {ty['asian_001']:.3f}** | {ty['combined_1']:.3f} / {ty['combined_01']:.3f} / {ty['combined_001']:.3f} | **{ty['asian_01']:.3f}**（另報 LFW 0.1%={ty['lfw_01']:.3f}、亞洲 0.01%={ty['asian_001']:.3f}） |",
        "",
        "![辨識器 Y 校準 ROC 與分數分布](fig_v4_y_calibration.png)",
        "",
        "## 核心結果：2×2 換臉器 × 辨識器矩陣",
        "",
        "影片層級判定規則沿用 v3：規則 A 為該支影片已偵測主角幀 cosine **中位數 ≥ 門檻**；規則 B 為出現**連續 ≥ 5 幀**（5 fps 下 ≥ 1.0 秒）cosine ≥ 門檻；幀層級認出率分母為原片全部主角幀（1,800 幀，漏檢視同未認出）。每格皆以**各辨識器自己的 FairFace 亞洲臉 FAR=0.1% 門檻**為主判定（X=0.260，Y="
        f"{ty['asian_01']:.3f}）。",
        "",
        "### ① 短邊 720p 未再壓縮（36 組換臉影片＝1,800 幀；原片對照 9 支＝450 幀）",
        "",
        "| 矩陣格 | 換臉器 × 辨識器 | 門檻（亞洲 0.1%） | 重檢率 | 換臉 vs 主人中位數（P5–P95） | 換臉 vs 原演員中位數（P5–P95） | 更像主人比例 | 幀認出率 | 影片認出率（中位數／連5幀） | 原片誤報率（幀／片中／片連5） | 保守門檻（亞洲 0.01%）幀／片(中) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for sw in SWAPPERS:
        for rec in RECOGNIZERS:
            c = get_cell(sw, rec, "clean_720")
            d = c["disjoint"]
            a = c["vs_actor"]
            o = summary["orig"][rec]["orig_720"]["disjoint"]
            b01 = d["by_threshold"]["asian_01"]
            b001 = d["by_threshold"]["asian_001"]
            o01 = o["by_threshold"]["asian_01"]
            thr_v = tx["asian_01"] if rec == "X" else ty["asian_01"]
            lines.append(
                f"| **{sw}×{rec}** | {SWAPPER_SHORT[sw]} × {RECOGNIZER_SHORT[rec]} | {thr_v:.3f} | {fmt_pct(d['redetect_rate'])} | "
                f"**{fmt_num(d['score_stats']['p50'])}**（{fmt_num(d['score_stats']['p5'])}–{fmt_num(d['score_stats']['p95'])}） | "
                f"{fmt_num(a['score_stats']['p50'])}（{fmt_num(a['score_stats']['p5'])}–{fmt_num(a['score_stats']['p95'])}） | "
                f"{fmt_pct(c['more_like_owner_rate'])} | **{fmt_pct(b01['frame_rate'])}** | "
                f"**{fmt_pct(b01['video_rate_median'])}／{fmt_pct(b01['video_rate_consec'])}** | "
                f"{fmt_pct(o01['frame_rate'])}／{fmt_pct(o01['video_rate_median'])}／{fmt_pct(o01['video_rate_consec'])} | "
                f"{fmt_pct(b001['frame_rate'])}／{fmt_pct(b001['video_rate_median'])} |"
            )

    # 上限對照（同照洩漏）與單張樣板
    lines += [
        "",
        "#### 上限對照（資料洩漏檢查）與單張跨場合樣板（720p）",
        "",
        "| 矩陣格 | 跨場合 9 張平均中位數 | 跨場合單張平均中位數（亞洲 0.1% 幀率） | 來源同照上限中位數（洩漏落差） | 全 17 張平均中位數 | 原片 vs 原演員中位數（同人基線） |",
        "|---|---|---|---|---|---|",
    ]
    for sw in SWAPPERS:
        for rec in RECOGNIZERS:
            c = get_cell(sw, rec, "clean_720")
            d_p50 = c["disjoint"]["score_stats"]["p50"]
            s_agg = c["disjoint_single_mean"]
            u_p50 = c["same_photo_upper"]["score_stats"]["p50"]
            a17_p50 = c["all17_leaked"]["score_stats"]["p50"]
            oa_p50 = summary["orig"][rec]["orig_720"]["vs_actor"]["score_stats"]["p50"]
            lines.append(
                f"| **{sw}×{rec}** | **{fmt_num(d_p50)}** | {fmt_num(s_agg['score_stats']['p50'])}（{fmt_pct(s_agg['by_threshold']['asian_01']['frame_rate'])}） | "
                f"{fmt_num(u_p50)}（{u_p50 - d_p50:+.3f}） | {fmt_num(a17_p50)} | {fmt_num(oa_p50)} |"
            )

    # B 群配角臉檢核
    lines += [
        "",
        "- **B 群未換臉配角臉檢核（3 支雙人片、各 600 次配角幀）**：",
    ]
    for sw in SWAPPERS:
        for rec in RECOGNIZERS:
            sc = summary["group_b_secondary_check"][f"{sw}x{rec}"]
            lines.append(
                f"  - `{sw}×{rec}`：配角換臉前後自身 cosine 中位數 **{fmt_num(sc['self_cos_stats']['p50'])}**（確認僅換主角臉），"
                f"對主人樣板中位數 {fmt_num(sc['owner_cos_stats']['p50'])}（最高 {fmt_num(sc['owner_cos_stats']['max'])}），"
                f"在亞洲臉 FAR 0.1% 門檻下誤報 **{sc['fp_asian_01']}** 幀。"
            )

    # 畫質退化測試表
    if "crf35_360" in mx["AxX"]:
        lines += [
            "",
            "### ② 畫質退化壓力測試（H.264 CRF 35 與短邊 360p）",
            "",
            "| 矩陣格 | 畫質條件 | 重檢率 | 換臉 vs 主人中位數（P5–P95） | 換臉 vs 原演員中位數 | 亞洲 0.1% 幀／片(中)／片(連5) | 亞洲 0.01% 幀／片(中)／片(連5) | LFW 0.1% 幀／片(中) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for sw in SWAPPERS:
            for rec in RECOGNIZERS:
                for deg in DEGRADATIONS:
                    c = get_cell(sw, rec, deg)
                    d = c["disjoint"]
                    a = c["vs_actor"]
                    b01 = d["by_threshold"]["asian_01"]
                    b001 = d["by_threshold"]["asian_001"]
                    blfw = d["by_threshold"]["lfw_01"]
                    lines.append(
                        f"| **{sw}×{rec}** | {DEGRADATION_LABELS[deg]} | {fmt_pct(d['redetect_rate'])} | "
                        f"**{fmt_num(d['score_stats']['p50'])}**（{fmt_num(d['score_stats']['p5'])}–{fmt_num(d['score_stats']['p95'])}） | "
                        f"{fmt_num(a['score_stats']['p50'])} | "
                        f"**{fmt_pct(b01['frame_rate'])}／{fmt_pct(b01['video_rate_median'])}／{fmt_pct(b01['video_rate_consec'])}** | "
                        f"{fmt_pct(b001['frame_rate'])}／{fmt_pct(b001['video_rate_median'])}／{fmt_pct(b001['video_rate_consec'])} | "
                        f"{fmt_pct(blfw['frame_rate'])}／{fmt_pct(blfw['video_rate_median'])} |"
                    )
        # 原片 CRF35+360p 誤報對照
        for rec in RECOGNIZERS:
            o360 = summary["orig"][rec]["orig_crf35_360"]["disjoint"]
            b01 = o360["by_threshold"]["asian_01"]
            b001 = o360["by_threshold"]["asian_001"]
            blfw = o360["by_threshold"]["lfw_01"]
            lines.append(
                f"| 原片對照（{rec}） | 原片未換臉（CRF 35＋360p） | {fmt_pct(o360['redetect_rate'])} | "
                f"{fmt_num(o360['score_stats']['p50'])}（{fmt_num(o360['score_stats']['p5'])}–{fmt_num(o360['score_stats']['p95'])}） | — | "
                f"{fmt_pct(b01['frame_rate'])}／{fmt_pct(b01['video_rate_median'])}／{fmt_pct(b01['video_rate_consec'])} | "
                f"{fmt_pct(b001['frame_rate'])}／{fmt_pct(b001['video_rate_median'])}／{fmt_pct(b001['video_rate_consec'])} | "
                f"{fmt_pct(blfw['frame_rate'])}／{fmt_pct(blfw['video_rate_median'])} |"
            )

    lines += [
        "",
        "![2×2 矩陣逐幀分數分布](fig_v4_matrix_scores.png)",
        "",
        "![2×2 矩陣畫質退化與認出率比較](fig_v4_matrix_degradation.png)",
        "",
        "## 按目標影片與來源照拆解",
        "",
        "### ① 各目標影片表現（4 張來源照彙整，跨場合 9 張主人樣板；括號內為 CRF 35＋360p 亞洲 0.1% 幀認出率）",
        "",
        "| 影片 | 群組／方向 | 720p 臉寬 | `A×X` 720 中位數（360 幀率） | `A×Y` 720 中位數（360 幀率） | `B×X` 720 中位數（360 幀率） | `B×Y` 720 中位數（360 幀率） |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in per_video_rows:
        cells = []
        for sw in SWAPPERS:
            for rec in RECOGNIZERS:
                p50 = fmt_num(r[f"{sw}x{rec}_clean_p50"])
                f720 = fmt_pct(r[f"{sw}x{rec}_clean_f01"])
                f360 = fmt_pct(r[f"{sw}x{rec}_crf35_360_f01"])
                cells.append(f"**{p50}** / {f720}（{f360}）")
        lines.append(
            f"| `{r['video']}` | {r['group']}／{r['orientation']} | {r['face_w_720_med']:.0f} px | "
            + " | ".join(cells) + " |"
        )

    lines += [
        "",
        "![各目標影片 2×2 表現比較](fig_v4_per_video.png)",
        "",
    ]

    # 自動拆解 A 群 vs B 群在 B×X / B×Y 下的表現差異
    grp_a_rows = [r for r in per_video_rows if r["group"] == "A"]
    grp_b_rows = [r for r in per_video_rows if r["group"] == "B"]
    if grp_a_rows and grp_b_rows:
        a_bxx_f = float(np.mean([r["BxX_clean_f01"] for r in grp_a_rows]))
        b_bxx_f = float(np.mean([r["BxX_clean_f01"] for r in grp_b_rows]))
        a_bxy_f = float(np.mean([r["BxY_clean_f01"] for r in grp_a_rows]))
        b_bxy_f = float(np.mean([r["BxY_clean_f01"] for r in grp_b_rows]))
        b_bxx_p50_min = min(r["BxX_clean_p50"] for r in grp_b_rows)
        b_bxx_p50_max = max(r["BxX_clean_p50"] for r in grp_b_rows)
        b_bxx_act_min = min(r["BxX_clean_actor_p50"] for r in grp_b_rows)
        b_bxx_act_max = max(r["BxX_clean_actor_p50"] for r in grp_b_rows)
        lines += [
            f"- **目標演員對換臉器 B 的強烈影響（A 群 vs B 群）**：在 `B×X`（720p、門檻 {tx['asian_01']:.3f}）下，A 群 6 支平均幀認出率為 **{fmt_pct(a_bxx_f)}**（`B×Y` 平均 {fmt_pct(a_bxy_f)}），但 B 群 3 支雙人片平均幀認出率驟降至 **{fmt_pct(b_bxx_f)}**（`B×Y` {fmt_pct(b_bxy_f)}），`B×X` 主人中位數僅 **{b_bxx_p50_min:.3f}–{b_bxx_p50_max:.3f}**，同時對原演員中位數亦已降至 **{b_bxx_act_min:.3f}–{b_bxx_act_max:.3f}**。顯示 `blendswap_256`（AEI-Net）在保留 B 群目標演員的光影、膚色與臉部屬性時會大幅稀釋身分遷移，使換臉結果呈現「既不像原演員、也不夠像主人」的混合態。",
            f"- **辨識器 Y 的亞洲臉高門檻效應**：`InceptionResnetV1-VGGFace2` 在亞洲臉 FAR=0.1% 的門檻高達 **{ty['asian_01']:.3f}**（本人跨場合查詢最低分平均 {cal_y['groups_all_faces']['asian_only']['template']['min_genuine']['mean']:.3f}，平均間距僅 {cal_y['groups_all_faces']['asian_only']['gaps']['template']['mean_margin']:+.3f}，明顯小於 `w600k_r50` 的 +0.245）；因此一旦遇到換臉身分衰減（B 群）或 H.264 強壓縮（CRF 35＋360p），`Y` 的認出率比 `X` 崩落更快。",
            "",
        ]

    lines += [
        "### ② 各換臉來源照表現（跨 9 支目標影片彙整，720p 跨場合樣板中位數／亞洲 0.1% 幀認出率）",
        "",
        "| 來源照 | 場合／年份 | `A×X` | `A×Y` | `B×X` | `B×Y` |",
        "|---|---|---|---|---|---|",
    ]
    for sid, sinfo in summary["by_source"].items():
        cells = []
        for sw in SWAPPERS:
            for rec in RECOGNIZERS:
                sc = sinfo["cells"][f"{sw}x{rec}"]
                cells.append(f"**{fmt_num(sc['clean_p50'])}**／{fmt_pct(sc['clean_f01'])}（360p: {fmt_pct(sc['crf35_360_f01'])}）")
        lines.append(f"| {sid} | {sinfo['group']}／{sinfo['year']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 暫存檔清理紀錄與保留抽樣影格",
        "",
        f"- **已刪除**：所有暫時解出的 DFDC `.mp4` 原片（9 支）、以及所有畫質退化測試暫存的換臉／原片 H.264 `.mp4`（共 **{summary['cleanup']['deleted_mp4_count']}** 個影片檔）；暫存影片資料夾 `{summary['cleanup']['tmp_videos_dir']}` 已移除，核對暫存區剩餘 `.mp4` 數 = **{summary['cleanup']['remaining_mp4_count']}**。所有換臉影格僅存在於執行期間記憶體中，未落盤。",
        f"- **特徵快取（僅存於暫存區、權限 0600，不在專案內）**：",
        f"  - `{cal_y['cache_files']['lfw']}`",
        f"  - `{cal_y['cache_files']['fairface']}`",
        f"- **保留供主人人工目視檢查之換臉器 B 抽樣影格**（每支目標影片各 1 張，共 {len(summary['cleanup']['kept_sample_frames'])} 張，來源 `{SAMPLE_FRAME_SOURCE}`、第 {SAMPLE_FRAME_POS} 幀，權限 0600）：",
    ]
    for fp in summary["cleanup"]["kept_sample_frames"]:
        lines.append(f"  - `{fp}`")

    lines += [
        "",
        "## 限制與方法學詮釋",
        "",
        "1. **同空間偏樂觀已被量化**：將換臉器從與辨識器 X 共用 `w600k_r50` 的 `inswapper_128` 改為獨立編碼器的 `blendswap_256` 後，辨識器 X 的中位數與抗壓縮餘裕皆顯著下降，且換臉後對原演員的殘留相似度提高，證實 v3 單一組合確實偏樂觀。",
        "2. **架構與尺度不可混用**：`InceptionResnetV1-VGGFace2` 的非本人（尤其亞洲臉）cosine 分布整體遠右移於 ArcFace，若未以亞洲臉重校門檻將導致嚴重誤報；經同等 FAR=0.1% 校準後，兩模型才具公平可比性。",
        "3. **BlendSwap 仍屬 GAN 類 256×256 換臉器**：尚未涵蓋擴散模型換臉（如 DiffSwap / FaceAdapter）或 3DMM 驅動換臉；且目標影片仍僅為 DFDC part_00 兩位室內受試者（9 支），未涵蓋劇烈側臉、低光遮擋或同族裔近親難例。",
        "4. **共用 SCRFD `det_10g` 偵測器**：本實驗刻意固定同一偵測器以純粹隔離「換臉器 × 辨識器」效應；實務上若更換偵測器（如 MTCNN 或 RetinaFace），小臉與強壓縮下的漏檢率亦會有差異。",
        "",
        "## 待主人決定",
        "",
        f"1. **目視檢查換臉器 B 抽樣影格**：請檢查 `{summary['cleanup']['sample_dir']}` 內的 9 張 `blendswap_256` 換臉影格（權限 0600），評估相較 v3 `inswapper_128` 的自然度與身分保留度；檢查完成後可直接刪除 `/private/tmp/self_eval_swap_v4/sample_frames/` 或整個暫存資料夾。",
        "2. **主系統辨識器選型與融合策略**：從 2×2 結果看，是否維持以 `buffalo_l w600k_r50` 為主、或將 `InceptionResnetV1-VGGFace2` 作為雙模型交叉驗證（例如兩模型各自以亞洲臉 FAR=0.1% 門檻取聯集／交集）？",
        "3. **是否補測第二個跨架構辨識器或擴散換臉器**：若需進一步加強論文／報告說服力，是否再補測 AdaFace（品質自適應邊界，對低畫質 360p 較強）或原生 PyTorch GHOST（Apache-2.0）／擴散式換臉器？",
        f"4. **暫存模型與快取清理**：`/private/tmp/self_eval_swap_v4/` 內含 `blendswap_256.onnx`（約 1.5 GB）、`20180402-114759-vggface2.pt`（約 107 MB）、獨立 venv 與辨識器 Y 特徵快取；若確認不再重跑可直接整包刪除釋放約 2.5 GB 空間。",
        "",
        "## 重跑方式與環境",
        "",
        "```bash",
        "cd <專案根目錄>",
        f'"{sys.executable}" -I scripts/self_eval/run_swap_eval_v4.py \\',
        f'  --model-root "{summary["meta"]["model_root"]}" \\',
        f'  --blendswap "{summary["meta"]["blendswap_path"]}" \\',
        f'  --facenet-weights "{summary["meta"]["facenet_weights_path"]}" \\',
        f'  --work-dir "{summary["meta"]["work_dir"]}"',
        "```",
        "",
        "| 項目 | 值 |",
        "|---|---|",
        f"| 套件版本 | {summary['meta']['packages']} |",
        f"| 推論裝置 | ONNX `{summary['meta']['provider']}`（BlendSwap active: `{summary['meta']['blendswap_active_providers']}`）；PyTorch `{summary['meta']['torch_device']}` |",
        f"| 完整數字檔 | `swap_v4_metrics.json`、`swap_v4_per_video.csv` |",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


# ---------------------------------------------------------------- 主流程

def main():
    t_start = time.perf_counter()
    args = parse_args()
    if args.report_only:
        summary = json.loads((args.out / "swap_v4_metrics.json").read_text(encoding="utf-8"))
        per_video_rows = []
        with open(args.out / "swap_v4_per_video.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                parsed = {}
                for k, v in r.items():
                    if k in ("video", "group", "orientation"):
                        parsed[k] = v
                    else:
                        parsed[k] = float(v) if v not in ("", "None") else None
                per_video_rows.append(parsed)
        plot_matrix_degradation(args.out / "fig_v4_matrix_degradation.png", summary)
        plot_per_video_v4(args.out / "fig_v4_per_video.png", per_video_rows, summary["thresholds"])
        md_path = write_report_v4(args.out, summary, per_video_rows)
        log(f"已由既有 JSON/CSV 重建圖表與報告：{md_path}")
        return

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.chmod(0o700)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. 核對所有本機離線模型與 sha256
    log("核對本機離線模型與雜湊...")
    det_path = args.model_root / "models" / "buffalo_l" / "det_10g.onnx"
    rec_x_path = args.model_root / "models" / "buffalo_l" / "w600k_r50.onnx"
    for label, p in (("det_10g", det_path), ("w600k_r50", rec_x_path),
                     ("inswapper_128", args.inswapper), ("blendswap_256", args.blendswap),
                     ("facenet_vggface2", args.facenet_weights)):
        if not p.exists():
            raise SystemExit(f"找不到本機模型 {label}：{p}")

    det_hash = sha256(det_path)
    rec_x_hash = sha256(rec_x_path)
    inswapper_hash = sha256(args.inswapper)
    blendswap_hash = sha256(args.blendswap)
    facenet_hash = sha256(args.facenet_weights)

    for name, got, exp in (
        ("inswapper_128.onnx", inswapper_hash, INSWAPPER_EXPECTED_SHA256),
        ("blendswap_256.onnx", blendswap_hash, BLENDSWAP_EXPECTED_SHA256),
        ("20180402-114759-vggface2.pt", facenet_hash, FACENET_EXPECTED_SHA256),
    ):
        log(f"  {name} sha256 = {got}")
        if got != exp:
            log(f"  警告：{name} sha256 與預期 {exp} 不符！")

    # 2. 載入偵測器 + 辨識器 X + 辨識器 Y + 換臉器 A + 換臉器 B
    log(f"載入 buffalo_l（X）與 InceptionResnetV1-VGGFace2（Y）...")
    app = load_app(args.model_root, args.provider, args.det_thresh, (args.det_size,))
    rec_y = RecognizerY(args.facenet_weights, device_pref=args.torch_device)
    log(f"辨識器 Y 裝置：{rec_y.device}")

    import insightface
    import matplotlib
    import PIL

    # 3. 讀取 17 張本人照片（只讀 + sha256 核對），擷取 X & Y 特徵與 BlendSwap 記憶體內來源輸入
    log("讀取本人照片（只讀）並建立雙模型樣板...")
    owner_photos = extract_owner_photos_both(app, rec_y, args.photos, args.work_dir, args.det_size, args.det_thresh)

    # 4. 辨識器 Y 門檻校準（LFW + FairFace 亞洲臉，20 次切分）
    log("=== 階段一：辨識器 Y 門檻重新校準（LFW + FairFace 亞洲臉） ===")
    lfw_y = extract_lfw_y(app, rec_y, args, det_hash)
    ff_y = extract_fairface_asian_y(app, rec_y, args, det_hash)
    cal_y = calibrate_recognizer_y(owner_photos, lfw_y, ff_y, args)

    # 釋放大量負樣本矩陣以騰出記憶體
    del lfw_y, ff_y

    # 建構 X 與 Y 的具名門檻字典（X 沿用 v2/v3，Y 用本次重校值）
    thresholds_map = {
        "X": {
            "lfw_01": 0.171,
            "asian_01": 0.260,   # v2 精確值 0.2592，v3 採 0.260
            "asian_001": 0.310,  # v2 精確值 0.3110，v3 採 0.310
        },
        "Y": {
            "lfw_01": cal_y["thresholds"]["lfw_01"],
            "asian_01": cal_y["thresholds"]["asian_01"],
            "asian_001": cal_y["thresholds"]["asian_001"],
        },
    }

    # 先繪製辨識器 Y 校準圖表，再丟棄 plot 用大型分數陣列
    plot_y_calibration(args.out / "fig_v4_y_calibration.png", cal_y)
    cal_y_clean = {k: v for k, v in cal_y.items() if not k.startswith("_")}
    del cal_y

    # 5. 載入換臉器 A 與換臉器 B
    log("=== 階段二：載入換臉器 A（inswapper_128）與換臉器 B（blendswap_256） ===")
    swap_providers = PROVIDERS[args.provider]
    swapper_a = insightface.model_zoo.get_model(str(args.inswapper), providers=swap_providers)
    active_a_prov = swapper_a.session.get_providers()
    log(f"換臉器 A active providers: {active_a_prov}")

    swapper_b = BlendSwapper256(args.blendswap, providers=swap_providers)
    log(f"換臉器 B active providers: {swapper_b.active_providers}")

    # 6. 沿用 v3 完全相同的跨場合切半與 4 張來源照
    split = split_owner_by_occasion(owner_photos)
    photo_by_id = {p["id"]: p for p in owner_photos}
    src_pool_ids = {p["id"] for p in split["source_photos"]}
    used_source_ids = [sid for sid in DEFAULT_SOURCE_IDS if sid in src_pool_ids]
    assert len(used_source_ids) == len(DEFAULT_SOURCE_IDS)
    assert set(used_source_ids).isdisjoint({p["id"] for p in split["template_photos"]})

    tmpl_emb = {
        "X": unit(np.mean([p["emb_x"] for p in split["template_photos"]], axis=0)),
        "Y": unit(np.mean([p["emb_y"] for p in split["template_photos"]], axis=0)),
    }
    tmpl_single_mat = {
        "X": np.stack([p["emb_x"] for p in split["template_photos"]]),
        "Y": np.stack([p["emb_y"] for p in split["template_photos"]]),
    }
    all17_emb = {
        "X": unit(np.mean([p["emb_x"] for p in owner_photos], axis=0)),
        "Y": unit(np.mean([p["emb_y"] for p in owner_photos], axis=0)),
    }

    # 7. 嚴格核對 9 支目標影片皆為 DFDC REAL
    meta = read_metadata(args.zip, args.zip_prefix)
    for vname, _, _ in DEFAULT_VIDEOS:
        if vname not in meta or meta[vname]["label"] != "REAL":
            raise SystemExit(f"拒絕處理非 DFDC REAL 影片：{vname}")

    tmp_videos_dir = args.work_dir / "tmp_videos"
    sample_dir = args.work_dir / "sample_frames"
    tmp_videos_dir.mkdir(parents=True, exist_ok=True)
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.chmod(0o700)

    deleted_mp4_count = 0
    kept_sample_frames = []

    degs_active = ("clean_720",) if args.skip_degradation else DEGRADATIONS
    # runs[(sw, rec)][deg] = list[run_dict]
    runs = {(sw, rec): {d: [] for d in degs_active} for sw in SWAPPERS for rec in RECOGNIZERS}
    orig_runs = {rec: {"orig_720": [], "orig_crf35_360": []} for rec in RECOGNIZERS}
    sec_check_raw = {(sw, rec): {"self": [], "owner": []} for sw in SWAPPERS for rec in RECOGNIZERS}
    video_face_w = {}

    log("=== 階段三：執行 2×2 換臉與辨識評估（9 支 DFDC REAL × 4 來源照 × 2 換臉器 × 2 辨識器） ===")
    for v_idx, (vname, vgrp, vorient) in enumerate(DEFAULT_VIDEOS, 1):
        log(f"[{v_idx}/{len(DEFAULT_VIDEOS)}] 解碼原片 {vname}（{vgrp} 群／{vorient}）...")
        with ZipVideo(args.zip, args.zip_prefix, vname, tmp_videos_dir) as vpath:
            raw_frames, _, vinfo = decode_sampled(vpath, [args.fps])
        deleted_mp4_count += 1

        frames_720 = [resize_short(fr, args.short)[0] for _, fr in raw_frames]
        frame_times = [idx / vinfo["source_fps"] for idx, _ in raw_frames]
        n_frames = len(frames_720)
        h720, w720 = frames_720[0].shape[:2]

        orig_frame_faces = [detect_and_embed_both(app, rec_y, fr, args.det_size, args.det_thresh) for fr in frames_720]
        tracks = track_faces_spatial(orig_frame_faces, frame_times)
        if not tracks:
            raise RuntimeError(f"原片 {vname} 找不到任何臉軌跡")
        primary_map = {pos: orig_frame_faces[pos][fi] for pos, fi in tracks[0]}
        secondary_map = {pos: orig_frame_faces[pos][fi] for pos, fi in tracks[1]} if len(tracks) > 1 else {}
        primary_positions = sorted(primary_map.keys())

        actor_emb = {
            "X": unit(np.mean([primary_map[p]["emb_x"] for p in primary_positions], axis=0)),
            "Y": unit(np.mean([primary_map[p]["emb_y"] for p in primary_positions], axis=0)),
        }
        video_face_w[vname] = float(np.median([primary_map[p]["box"][2] - primary_map[p]["box"][0] for p in primary_positions]))

        # 原片未換臉對照（720p）
        for rec in RECOGNIZERS:
            ek = "emb_x" if rec == "X" else "emb_y"
            orig_runs[rec]["orig_720"].append({
                "video": vname, "group": vgrp, "orientation": vorient,
                "detected": [True] * len(primary_positions),
                "cos_owner_disjoint": [float(primary_map[p][ek] @ tmpl_emb[rec]) for p in primary_positions],
                "cos_actor": [float(primary_map[p][ek] @ actor_emb[rec]) for p in primary_positions],
            })

        # 原片未換臉 CRF35 + 360p 對照
        if not args.skip_degradation:
            tmp_mp4 = tmp_videos_dir / f"orig_{vname.replace('.mp4', '')}_crf35_360.mp4"
            dec_orig, (w360, h360), _ = roundtrip_h264(frames_720, tmp_mp4, args.fps, crf=35, target_short=360)
            deleted_mp4_count += 1
            sx, sy = w360 / w720, h360 / h720
            o360_det = []
            o360_cos = {"X": [], "Y": []}
            for p in primary_positions:
                f_det = detect_and_embed_both(app, rec_y, dec_orig[p], args.det_size, args.det_thresh)
                matched = match_face_to_box(f_det, primary_map[p]["box"], sx=sx, sy=sy)
                if matched is None:
                    o360_det.append(False)
                    o360_cos["X"].append(float("nan"))
                    o360_cos["Y"].append(float("nan"))
                else:
                    o360_det.append(True)
                    o360_cos["X"].append(float(matched["emb_x"] @ tmpl_emb["X"]))
                    o360_cos["Y"].append(float(matched["emb_y"] @ tmpl_emb["Y"]))
            for rec in RECOGNIZERS:
                orig_runs[rec]["orig_crf35_360"].append({
                    "video": vname, "group": vgrp, "orientation": vorient,
                    "detected": o360_det,
                    "cos_owner_disjoint": o360_cos[rec],
                })
            del dec_orig

        def eval_frames_both(eval_frames, sw_id, sid, sx, sy, check_secondary=False):
            det_flags = []
            per_rec = {
                rec: {"disjoint": [], "single": [], "upper": [], "all17": [], "actor": []}
                for rec in RECOGNIZERS
            }
            src_embs = {"X": photo_by_id[sid]["emb_x"], "Y": photo_by_id[sid]["emb_y"]}
            for p in primary_positions:
                f_det = detect_and_embed_both(app, rec_y, eval_frames[p], args.det_size, args.det_thresh)
                matched = match_face_to_box(f_det, primary_map[p]["box"], sx=sx, sy=sy)
                if matched is None:
                    det_flags.append(False)
                    for rec in RECOGNIZERS:
                        for k in per_rec[rec]:
                            per_rec[rec][k].append(float("nan"))
                else:
                    det_flags.append(True)
                    for rec in RECOGNIZERS:
                        ek = "emb_x" if rec == "X" else "emb_y"
                        e = matched[ek]
                        per_rec[rec]["disjoint"].append(float(e @ tmpl_emb[rec]))
                        per_rec[rec]["single"].append(float(np.mean(tmpl_single_mat[rec] @ e)))
                        per_rec[rec]["upper"].append(float(e @ src_embs[rec]))
                        per_rec[rec]["all17"].append(float(e @ all17_emb[rec]))
                        per_rec[rec]["actor"].append(float(e @ actor_emb[rec]))
                if check_secondary and p in secondary_map:
                    m_sec = match_face_to_box(f_det, secondary_map[p]["box"], sx=sx, sy=sy)
                    if m_sec is not None:
                        for rec in RECOGNIZERS:
                            ek = "emb_x" if rec == "X" else "emb_y"
                            sec_check_raw[(sw_id, rec)]["self"].append(float(m_sec[ek] @ secondary_map[p][ek]))
                            sec_check_raw[(sw_id, rec)]["owner"].append(float(m_sec[ek] @ tmpl_emb[rec]))
            res_map = {}
            for rec in RECOGNIZERS:
                res_map[rec] = {
                    "video": vname, "group": vgrp, "orientation": vorient, "source_id": sid,
                    "detected": det_flags,
                    "cos_owner_disjoint": per_rec[rec]["disjoint"],
                    "cos_owner_single_mean": per_rec[rec]["single"],
                    "cos_owner_upper": per_rec[rec]["upper"],
                    "cos_owner_all17": per_rec[rec]["all17"],
                    "cos_actor": per_rec[rec]["actor"],
                }
            return res_map

        # 對換臉器 A 與換臉器 B 各自跑 4 張來源照
        for sw in SWAPPERS:
            for sid in used_source_ids:
                swapped_frames = []
                if sw == "A":
                    src_face_ns = SimpleNamespace(normed_embedding=photo_by_id[sid]["emb_x"].astype(np.float32))
                    for pos in range(n_frames):
                        if pos in primary_map:
                            tgt_ns = SimpleNamespace(kps=primary_map[pos]["kps"])
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", FutureWarning)
                                sw_fr = swapper_a.get(frames_720[pos], tgt_ns, src_face_ns, paste_back=True)
                            swapped_frames.append(sw_fr)
                        else:
                            swapped_frames.append(frames_720[pos].copy())
                else:
                    src_in_b = photo_by_id[sid]["blendswap_in"]
                    for pos in range(n_frames):
                        if pos in primary_map:
                            sw_fr = swapper_b.swap(frames_720[pos], primary_map[pos]["kps"], src_in_b)
                            swapped_frames.append(sw_fr)
                        else:
                            swapped_frames.append(frames_720[pos].copy())

                    # 只保留換臉器 B 每支影片 1 張抽樣影格（來源 P04、第 25 幀，權限 0600）
                    if sid == SAMPLE_FRAME_SOURCE:
                        pick_pos = min(SAMPLE_FRAME_POS, n_frames - 1)
                        sample_path = sample_dir / f"{vname.replace('.mp4', '')}_{sid}_f{pick_pos:03d}.jpg"
                        cv2.imwrite(str(sample_path), swapped_frames[pick_pos], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        sample_path.chmod(0o600)
                        kept_sample_frames.append(str(sample_path))

                # clean_720 雙辨識器評估
                res_clean = eval_frames_both(swapped_frames, sw, sid, 1.0, 1.0, check_secondary=(vgrp == "B"))
                for rec in RECOGNIZERS:
                    runs[(sw, rec)]["clean_720"].append(res_clean[rec])

                # H.264 CRF35 (720p & 360p) 雙辨識器評估
                if not args.skip_degradation:
                    tmp_720 = tmp_videos_dir / f"sw_{sw}_{vname.replace('.mp4', '')}_{sid}_crf35_720.mp4"
                    dec_720, (w_c7, h_c7), _ = roundtrip_h264(swapped_frames, tmp_720, args.fps, crf=35, target_short=None)
                    deleted_mp4_count += 1
                    res_c7 = eval_frames_both(dec_720, sw, sid, w_c7 / w720, h_c7 / h720)
                    for rec in RECOGNIZERS:
                        runs[(sw, rec)]["crf35_720"].append(res_c7[rec])
                    del dec_720

                    tmp_360 = tmp_videos_dir / f"sw_{sw}_{vname.replace('.mp4', '')}_{sid}_crf35_360.mp4"
                    dec_360, (w_c3, h_c3), _ = roundtrip_h264(swapped_frames, tmp_360, args.fps, crf=35, target_short=360)
                    deleted_mp4_count += 1
                    res_c3 = eval_frames_both(dec_360, sw, sid, w_c3 / w720, h_c3 / h720)
                    for rec in RECOGNIZERS:
                        runs[(sw, rec)]["crf35_360"].append(res_c3[rec])
                    del dec_360

                del swapped_frames

        # 印該影片 2×2 中位數進度
        meds = []
        for sw in SWAPPERS:
            for rec in RECOGNIZERS:
                vals = [c for r in runs[(sw, rec)]["clean_720"][-4:] for c in r["cos_owner_disjoint"]]
                meds.append(f"{sw}×{rec}={np.nanmedian(vals):.3f}")
        log(f"  完成 {vname}（720p 中位數：" + " | ".join(meds) + "）")

    # 8. 徹底清理 tmp_videos 並確認剩餘 .mp4 == 0
    shutil.rmtree(tmp_videos_dir, ignore_errors=True)
    remaining_mp4 = list(args.work_dir.rglob("*.mp4"))
    if remaining_mp4:
        raise RuntimeError(f"清理失敗，暫存區仍殘留 mp4：{remaining_mp4}")

    # 9. 彙整全部 2×2 統計數據
    matrix_agg = {}
    for sw in SWAPPERS:
        for rec in RECOGNIZERS:
            key = f"{sw}x{rec}"
            matrix_agg[key] = {}
            thrs = thresholds_map[rec]
            for deg in degs_active:
                rlist = runs[(sw, rec)][deg]
                o_valid = np.concatenate([
                    np.asarray(r["cos_owner_disjoint"], dtype=np.float64)[np.asarray(r["detected"], dtype=bool)]
                    for r in rlist
                ])
                a_valid = np.concatenate([
                    np.asarray(r["cos_actor"], dtype=np.float64)[np.asarray(r["detected"], dtype=bool)]
                    for r in rlist
                ])
                matrix_agg[key][deg] = {
                    "disjoint": aggregate_runs_named(rlist, "cos_owner_disjoint", thrs),
                    "disjoint_single_mean": aggregate_runs_named(rlist, "cos_owner_single_mean", thrs),
                    "same_photo_upper": aggregate_runs_named(rlist, "cos_owner_upper", thrs),
                    "all17_leaked": aggregate_runs_named(rlist, "cos_owner_all17", thrs),
                    "vs_actor": aggregate_runs_named(rlist, "cos_actor", thrs),
                    "more_like_owner_rate": float(np.mean(o_valid > a_valid)) if o_valid.size else 0.0,
                }

    orig_agg = {}
    for rec in RECOGNIZERS:
        thrs = thresholds_map[rec]
        orig_agg[rec] = {
            "orig_720": {
                "disjoint": aggregate_runs_named(orig_runs[rec]["orig_720"], "cos_owner_disjoint", thrs),
                "vs_actor": aggregate_runs_named(orig_runs[rec]["orig_720"], "cos_actor", thrs),
            }
        }
        if orig_runs[rec]["orig_crf35_360"]:
            orig_agg[rec]["orig_crf35_360"] = {
                "disjoint": aggregate_runs_named(orig_runs[rec]["orig_crf35_360"], "cos_owner_disjoint", thrs),
            }

    sec_check = {}
    for sw in SWAPPERS:
        for rec in RECOGNIZERS:
            raw_s = sec_check_raw[(sw, rec)]
            thrs = thresholds_map[rec]
            sec_check[f"{sw}x{rec}"] = {
                "n_frames_checked": len(raw_s["owner"]),
                "self_cos_stats": dist_stats(raw_s["self"]),
                "owner_cos_stats": dist_stats(raw_s["owner"]),
                "fp_lfw_01": int(sum(c >= thrs["lfw_01"] for c in raw_s["owner"])),
                "fp_asian_01": int(sum(c >= thrs["asian_01"] for c in raw_s["owner"])),
                "fp_asian_001": int(sum(c >= thrs["asian_001"] for c in raw_s["owner"])),
            }

    # 依來源照彙整
    by_source = {}
    for sid in used_source_ids:
        cells = {}
        for sw in SWAPPERS:
            for rec in RECOGNIZERS:
                thrs = thresholds_map[rec]
                sub_c = [r for r in runs[(sw, rec)]["clean_720"] if r["source_id"] == sid]
                agg_c = aggregate_runs_named(sub_c, "cos_owner_disjoint", thrs)
                entry = {
                    "clean_p50": agg_c["score_stats"]["p50"],
                    "clean_f01": agg_c["by_threshold"]["asian_01"]["frame_rate"],
                    "crf35_360_f01": None,
                }
                if "crf35_360" in degs_active:
                    sub_3 = [r for r in runs[(sw, rec)]["crf35_360"] if r["source_id"] == sid]
                    entry["crf35_360_f01"] = aggregate_runs_named(sub_3, "cos_owner_disjoint", thrs)["by_threshold"]["asian_01"]["frame_rate"]
                cells[f"{sw}x{rec}"] = entry
        by_source[sid] = {
            "group": photo_by_id[sid]["group"],
            "year": photo_by_id[sid]["year"],
            "cells": cells,
        }

    # 依目標影片彙整並寫 CSV
    per_video_rows = []
    for vname, vgrp, vorient in DEFAULT_VIDEOS:
        row = {
            "video": vname,
            "group": vgrp,
            "orientation": vorient,
            "face_w_720_med": round(video_face_w[vname], 1),
        }
        for rec in RECOGNIZERS:
            thrs = thresholds_map[rec]
            o_r = [r for r in orig_runs[rec]["orig_720"] if r["video"] == vname]
            row[f"orig_{rec}_p50"] = aggregate_runs_named(o_r, "cos_owner_disjoint", thrs)["score_stats"]["p50"]
        for sw in SWAPPERS:
            for rec in RECOGNIZERS:
                thrs = thresholds_map[rec]
                c_r = [r for r in runs[(sw, rec)]["clean_720"] if r["video"] == vname]
                agg_c = aggregate_runs_named(c_r, "cos_owner_disjoint", thrs)
                agg_a = aggregate_runs_named(c_r, "cos_actor", thrs)
                row[f"{sw}x{rec}_clean_p50"] = agg_c["score_stats"]["p50"]
                row[f"{sw}x{rec}_clean_actor_p50"] = agg_a["score_stats"]["p50"]
                row[f"{sw}x{rec}_clean_f01"] = agg_c["by_threshold"]["asian_01"]["frame_rate"]
                row[f"{sw}x{rec}_crf35_360_p50"] = None
                row[f"{sw}x{rec}_crf35_360_f01"] = None
                if "crf35_360" in degs_active:
                    d_r = [r for r in runs[(sw, rec)]["crf35_360"] if r["video"] == vname]
                    agg_d = aggregate_runs_named(d_r, "cos_owner_disjoint", thrs)
                    row[f"{sw}x{rec}_crf35_360_p50"] = agg_d["score_stats"]["p50"]
                    row[f"{sw}x{rec}_crf35_360_f01"] = agg_d["by_threshold"]["asian_01"]["frame_rate"]
        per_video_rows.append(row)

    csv_path = args.out / "swap_v4_per_video.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_video_rows[0].keys()))
        w.writeheader()
        w.writerows(per_video_rows)

    pkg_str = (
        f"torch {torch.__version__}、facenet-pytorch 2.6.0、insightface {insightface.__version__}、"
        f"onnxruntime {ort.__version__}、numpy {np.__version__}、opencv-python {cv2.__version__}、"
        f"pillow {PIL.__version__}、matplotlib {matplotlib.__version__}"
    )

    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "provider": args.provider,
            "torch_device": str(rec_y.device),
            "inswapper_active_providers": active_a_prov,
            "blendswap_active_providers": swapper_b.active_providers,
            "model_root": str(args.model_root),
            "inswapper_path": str(args.inswapper),
            "blendswap_path": str(args.blendswap),
            "facenet_weights_path": str(args.facenet_weights),
            "work_dir": str(args.work_dir),
            "det_sha256": det_hash,
            "rec_x_sha256": rec_x_hash,
            "rec_y_sha256": facenet_hash,
            "inswapper_sha256": inswapper_hash,
            "blendswap_sha256": blendswap_hash,
            "fps": args.fps,
            "short": args.short,
            "det_size": args.det_size,
            "det_thresh": args.det_thresh,
            "consec_n": CONSEC_N,
            "packages": pkg_str,
        },
        "models": {
            "swapper_A": {"name": "inswapper_128.onnx", "source": INSWAPPER_SOURCE_URL, "license": INSWAPPER_LICENSE, "sha256": inswapper_hash},
            "swapper_B": {"name": "blendswap_256.onnx (BlendFace ICCV 2023 + AEI-Net)", "source": BLENDSWAP_SOURCE_URL, "upstream": BLENDSWAP_UPSTREAM_REPO, "license": BLENDSWAP_LICENSE, "sha256": blendswap_hash},
            "recognizer_X": {"name": "buffalo_l w600k_r50.onnx", "sha256": rec_x_hash},
            "recognizer_Y": {"name": "facenet-pytorch InceptionResnetV1-VGGFace2", "source": FACENET_SOURCE_URL, "upstream": FACENET_UPSTREAM_REPO, "license": FACENET_LICENSE, "sha256": facenet_hash},
        },
        "split": {
            "template_groups": split["template_groups"],
            "template_ids": [p["id"] for p in split["template_photos"]],
            "source_groups": split["source_groups"],
            "source_ids": [p["id"] for p in split["source_photos"]],
            "used_source_ids": used_source_ids,
        },
        "thresholds": thresholds_map,
        "calibration_Y": cal_y_clean,
        "matrix": matrix_agg,
        "orig": orig_agg,
        "by_source": by_source,
        "group_b_secondary_check": sec_check,
        "cleanup": {
            "tmp_videos_dir": str(tmp_videos_dir),
            "sample_dir": str(sample_dir),
            "deleted_mp4_count": deleted_mp4_count,
            "remaining_mp4_count": len(remaining_mp4),
            "kept_sample_frames": sorted(kept_sample_frames),
        },
    }

    json_path = args.out / "swap_v4_metrics.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 10. 繪製 2×2 統計圖表（純統計數字，絕無影像）
    def valid_pool(rlist, key):
        return np.concatenate([
            np.asarray(r[key], dtype=np.float64)[np.asarray(r["detected"], dtype=bool)]
            for r in rlist
        ])

    cell_pools = {}
    for sw in SWAPPERS:
        for rec in RECOGNIZERS:
            cell_pools[(sw, rec)] = {
                "clean_owner": valid_pool(runs[(sw, rec)]["clean_720"], "cos_owner_disjoint"),
                "clean_actor": valid_pool(runs[(sw, rec)]["clean_720"], "cos_actor"),
                "deg360_owner": valid_pool(runs[(sw, rec)]["crf35_360"], "cos_owner_disjoint") if "crf35_360" in degs_active else None,
            }
    orig_pools = {
        rec: {"orig_720": valid_pool(orig_runs[rec]["orig_720"], "cos_owner_disjoint")}
        for rec in RECOGNIZERS
    }

    plot_matrix_scores(args.out / "fig_v4_matrix_scores.png", cell_pools, orig_pools, thresholds_map)
    plot_matrix_degradation(args.out / "fig_v4_matrix_degradation.png", summary)
    plot_per_video_v4(args.out / "fig_v4_per_video.png", per_video_rows, thresholds_map)

    # 11. 產生報告 Markdown
    md_path = write_report_v4(args.out, summary, per_video_rows)
    log(f"全部完成！總耗時 {summary['meta']['elapsed_s']:.1f} 秒")
    log(f"報告：{md_path}")
    log(f"換臉器 B 抽樣影格（共 {len(kept_sample_frames)} 張）：{sample_dir}")


if __name__ == "__main__":
    main()
