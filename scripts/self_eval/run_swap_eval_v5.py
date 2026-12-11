#!/usr/bin/env python3
"""本人照片基準（第五版）：提升耐壓縮與跨架構（AdaFace＋整段軌跡投票）。

課堂、非商業研究用途。目的為針對 v4 中最貼近真實跨架構場景的
「換臉器 B（blendswap_256）× 辨識器 X（buffalo_l w600k_r50）」在
CRF 35＋360p 強壓縮下影片認出率僅 8.3%–33.3% 的瓶頸，系統性驗證：
1. 新增耐低畫質辨識器 Z：AdaFace IR-101 WebFace12M（上游 mk-minchul/AdaFace &
   CVLface，MIT 授權，本機離線 PyTorch 推論，並以 v1/v2 相同 20 次切分於 LFW＋
   FairFace 亞洲臉重新校準 FAR 1%／0.1%／0.01% 門檻）。
2. 整段臉部軌跡投票：以純空間／IoU 軌跡為單位，比較：
   - v4 逐幀基線（軌跡中位數、連續 ≥5 幀）
   - 軌跡平均特徵 vs 樣板（track_mean_emb）
   - 品質加權平均特徵（AdaFace 特徵範數 norm 或偵測分數×√臉寬，丟棄最差 30%／50% 幀）
   - 超過逐幀門檻之幀比例 ≥ k（k 掃 0.1–0.5）
   - 多模型分數融合（X 與 Z 依 FairFace 亞洲臉標準化後平均或取大）
3. 非換臉軌跡誤報校準與雙演員偏樂觀審計：使用 DFDC part_00 全部 86 支 REAL 原片
   ＋ 321 支未換到主人的 DFDC FAKE 片（共 407 支非主人片；另檢 86 支 REAL 經
   CRF28+480p 與 CRF35+360p 壓縮後之軌跡誤報），量測每條規則之軌跡層級誤報率；
   同時以 FairFace 亞洲臉（35,124 張）反查純 DFDC 1% 門檻之實際亞洲臉誤報，量化
   DFDC 雙演員偏樂觀風險，並提供三個操作點：
   - Op1（DFDC 軌跡 FPR ≤1% 校準，附亞洲臉審計）
   - Op2（亞洲臉 FAR 1% ＋ DFDC 軌跡 FPR ≤1% 雙重安全門檻）
   - Op3（亞洲臉 FAR 0.1% ＋ DFDC 軌跡 FPR ≤1%，嚴格對齊 v4 標準）
4. 三畫質評估：720p 未再壓縮、CRF 28＋480p（中間畫質）、CRF 35＋360p（強壓縮），
   沿用 v4 相同 9 支 DFDC REAL、4 張來源照（P04/P02/P09/P16）、相同跨場合切半樣板
   （8 場合 9 張），重跑換臉器 A 與 B；並實測 Mac 推論耗時與估算 Jetson 可行性。

嚴格範圍與隱私保護（程式強制檢查）：
- 換臉目標僅使用 DFDC REAL（核對 metadata.json label == "REAL"）；絕不處理其他影像。
- 本人照片 ~/Desktop/本人照片/ 只讀（執行前後核對 sha256 不變），不上傳。
- 所有模型本機離線載入並核對 sha256。
- 換臉影片與暫存影格評估後全部刪除（不留抽樣影格），結束前核對剩餘 .mp4 與 .jpg = 0。
- 專案內報告、JSON、CSV 與圖表僅含統計數字，絕不含任何臉部影像、裁切、特徵向量或原檔名。

用法（建議加 -I）：
    /private/tmp/self_eval_swap_v4/venv/bin/python -I scripts/self_eval/run_swap_eval_v5.py
"""

import argparse
import atexit
import csv
import hashlib
import json
from importlib import metadata as pkg_meta
import random
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from collections import Counter, deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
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
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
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
    INSWAPPER_EXPECTED_SHA256,
    INSWAPPER_LICENSE,
    INSWAPPER_SOURCE_URL,
    MIN_OWNER_COS,
    PHOTO_EXT,
    dist_stats,
    exif_time,
    iou,
    load_upright,
    max_consecutive_true,
    roundtrip_h264,
    sha256,
    split_owner_by_occasion,
    track_faces_spatial,
    unit,
)
from run_swap_eval_v4 import (  # noqa: E402
    BLENDSWAP_EXPECTED_SHA256,
    BLENDSWAP_LICENSE,
    BLENDSWAP_SOURCE_URL,
    BLENDSWAP_UPSTREAM_REPO,
    BlendSwapper256,
)

# ---------------------------------------------------------------- 常數與模型元資料

ADAFACE_EXPECTED_SHA256 = "e312d79222d28027f146ed495e182e48fe0dddf404cdbbdabcccdbdd07cc3758"
ADAFACE_SOURCE_URL = "https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/main/pretrained_model/model.pt"
ADAFACE_UPSTREAM_REPO = "https://github.com/mk-minchul/AdaFace（CVLface 封裝：https://github.com/mk-minchul/CVLface）"
ADAFACE_LICENSE = ("程式碼：MIT（mk-minchul/AdaFace 與 mk-minchul/CVLface 的 LICENSE）；"
                   "權重：Hugging Face 模型卡未另標授權，僅要求引用論文並遵守訓練資料集（WebFace12M，學術非商業研究）授權")
ADAFACE_HF_REVISION = "54f602a0737bd1ee4a4e7e9fd089a485f397fefd"

CACHE_VERSION_V5 = 2
MIN_TRACK_LEN = 3
NEVER_PASS = -1e9
NEG_BUCKETS = ("clean_all", "real_crf28_480", "real_crf35_360")
TARGET_TRACK_FPR = 0.01
OPS = ("dfdc_fpr1", "asian_1", "asian_01")
OP_SHORT = {"dfdc_fpr1": "D", "asian_1": "A1", "asian_01": "A01"}
OP_LABELS = {
    "dfdc_fpr1": "D：DFDC 軌跡誤報 ≤1%",
    "asian_1": "A1：D＋亞洲臉 FAR 1%",
    "asian_01": "A01：D＋亞洲臉 FAR 0.1%（同 v4）",
}

SWAPPERS = ("A", "B")
SWAPPER_SHORT = {"A": "A: inswapper_128", "B": "B: blendswap_256"}

QUALITIES = ("clean_720", "crf28_480", "crf35_360")
QUALITY_LABELS = {
    "clean_720": "720p 未再壓縮",
    "crf28_480": "CRF 28＋480p（中間）",
    "crf35_360": "CRF 35＋360p（強壓縮）",
}
QUALITY_PARAMS = {
    "clean_720": (None, None),
    "crf28_480": (28, 480),
    "crf35_360": (35, 360),
}

K_SWEEP = (0.1, 0.2, 0.3, 0.4, 0.5)
MODELS_ALL = ("X", "Z", "XZ_mean", "XZ_max")
MODEL_LABELS = {
    "X": "X (w600k_r50)",
    "Z": "Z (AdaFace IR-101)",
    "XZ_mean": "X+Z 融合 (標準化平均)",
    "XZ_max": "X+Z 融合 (標準化取大)",
}

# v4 B×X 基準數字（用於報告對照）
V4_BXX_BASELINE = {
    "clean_720": {"frame": 0.704, "med": 0.667, "consec5": 0.722},
    "crf35_360": {"frame": 0.154, "med": 0.083, "consec5": 0.333},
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
    ap.add_argument("--adaface-weights", type=Path,
                    default=Path("/private/tmp/self_eval_swap_v5/models/adaface_ir101_webface12m.pt"))
    ap.add_argument("--work-dir", type=Path, default=Path("/private/tmp/self_eval_swap_v5"))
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
    ap.add_argument("--fakes-per-orig", type=int, default=4,
                    help="每支 DFDC REAL 原片抽幾支 DFDC FAKE 另做 CRF28+480p／CRF35+360p 壓縮負軌跡；720p 負軌跡一律用 part_00 全部影片")
    ap.add_argument("--fresh-cache", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.inswapper is None:
        args.inswapper = args.model_root / "models" / "inswapper_128.onnx"
    work = args.work_dir.resolve()
    for banned in (ROOT.resolve(), args.photos.resolve()):
        if work == banned or banned in work.parents:
            ap.error("--work-dir 不可放在專案或本人照片資料夾內")
    return args


# ---------------------------------------------------------------- 辨識器 Z（AdaFace IR-101 WebFace12M）

class _Flatten(nn.Module):
    def forward(self, x):
        return x.reshape(x.size(0), -1)


class _BasicBlockIR(nn.Module):
    def __init__(self, in_channel: int, depth: int, stride: int):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                nn.BatchNorm2d(depth),
            )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            nn.BatchNorm2d(depth),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            nn.BatchNorm2d(depth),
        )

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


_BlockSpec = namedtuple("_BlockSpec", ["in_channel", "depth", "stride"])


def _get_ir101_blocks():
    def stage(in_c, depth, n):
        return [_BlockSpec(in_c, depth, 2)] + [_BlockSpec(depth, depth, 1) for _ in range(n - 1)]
    return stage(64, 64, 3) + stage(64, 128, 13) + stage(128, 256, 30) + stage(256, 512, 3)


class AdaFaceIR101Net(nn.Module):
    """與官方 mk-minchul/CVLface models/iresnet/model.py IR_101 完全一致之純 PyTorch 實作。"""

    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(0.4),
            _Flatten(),
            nn.Linear(512 * 7 * 7, output_dim),
            nn.BatchNorm1d(output_dim, affine=False),
        )
        self.body = nn.Sequential(*[
            _BasicBlockIR(b.in_channel, b.depth, b.stride) for b in _get_ir101_blocks()
        ])

    def forward(self, x):
        x = self.input_layer(x)
        x = self.body(x)
        return self.output_layer(x)


class RecognizerZ:
    """離線載入 AdaFace IR-101 WebFace12M（CVLface RGB 版本）。
    輸入：112×112 5 點對齊臉（BGR 影像轉 RGB、正規化至 [-1, 1]）。
    輸出：(unit_emb [N, 512], feature_norm [N])。
    """

    def __init__(self, weights_path: Path, device_pref: str = "auto", onnx_path: Path | None = None,
                 providers: list[str] | None = None):
        if not weights_path.exists():
            raise SystemExit(f"找不到本機 AdaFace 權重：{weights_path}")
        self.weights_path = weights_path
        self.sha256 = sha256(weights_path)
        self.size_bytes = weights_path.stat().st_size
        if device_pref == "auto":
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device_pref)

        raw_sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]
        sd = {(k[4:] if k.startswith("net.") else k): v for k, v in raw_sd.items()}
        model = AdaFaceIR101Net(output_dim=512)
        model.load_state_dict(sd, strict=True)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.model = model.eval().to(self.device)
        # 由已核對 sha256 的 .pt 匯出 ONNX，以 ONNX Runtime（CoreML）推論；並與 PyTorch CPU 對照
        self.session = None
        self.runtime = f"PyTorch {self.device}"
        self.parity_min_cos = None
        if onnx_path is not None:
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            cpu_model = AdaFaceIR101Net(output_dim=512)
            cpu_model.load_state_dict(sd, strict=True)
            cpu_model.eval()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.onnx.export(cpu_model, (torch.zeros(1, 3, 112, 112),), str(onnx_path), input_names=["x"],
                                  output_names=["y"], dynamo=False, opset_version=17)
            self.session = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
            self.runtime = "ONNX Runtime " + self.session.get_providers()[0].replace("ExecutionProvider", "")
            x = np.random.default_rng(0).uniform(-1, 1, (16, 3, 112, 112)).astype(np.float32)
            with torch.no_grad():
                ref = cpu_model(torch.from_numpy(x)).numpy()
            got = self._run_onnx(x)
            cos = (ref * got).sum(1) / np.linalg.norm(ref, axis=1) / np.linalg.norm(got, axis=1)
            self.parity_min_cos = float(cos.min())
            if self.parity_min_cos < 0.999:
                raise SystemExit(f"AdaFace ONNX 與 PyTorch 輸出不一致（最小 cos {self.parity_min_cos}）")
            del cpu_model

    def _run_onnx(self, arr: np.ndarray) -> np.ndarray:
        return np.concatenate([self.session.run(None, {"x": arr[i:i + 1]})[0] for i in range(len(arr))], axis=0)

    @staticmethod
    def preprocess_crop(crop_bgr_112: np.ndarray) -> np.ndarray:
        rgb = crop_bgr_112[:, :, ::-1].astype(np.float32)
        return ((rgb / 255.0) - 0.5) / 0.5  # HWC float32 [-1, 1]

    def embed_crops(self, crops_bgr_112: list[np.ndarray], batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
        if not crops_bgr_112:
            return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        embs_list, norms_list = [], []
        for start in range(0, len(crops_bgr_112), batch_size):
            batch = crops_bgr_112[start:start + batch_size]
            arr = np.stack([self.preprocess_crop(c) for c in batch], axis=0)
            arr = np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
            if self.session is not None:
                raw = self._run_onnx(arr).astype(np.float32)
            else:
                with torch.no_grad():
                    t = torch.from_numpy(arr).to(self.device)
                    raw = self.model(t).detach().cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(raw, axis=1).astype(np.float32)
            embs = (raw / np.maximum(norms[:, None], 1e-12)).astype(np.float32)
            embs_list.append(embs)
            norms_list.append(norms)
        return np.concatenate(embs_list, axis=0), np.concatenate(norms_list, axis=0)


# ---------------------------------------------------------------- 雙模型偵測與特徵擷取（X + Z）

def detect_and_embed_xz_frames(app, rec_z: RecognizerZ, frames: list[np.ndarray],
                               det_size: int, det_thresh: float, batch_size: int = 128):
    """對整段影格批次跑 det_10g + X (w600k_r50) + Z (AdaFace IR-101)，大幅降低 MPS 啟動開銷。"""
    from insightface.utils import face_align

    rec_x = app.models["recognition"]
    all_crops = []
    frame_faces = []
    for image in frames:
        boxes, kps = app.det_model.detect(image, input_size=(det_size, det_size), det_thresh=det_thresh)
        if boxes is None or len(boxes) == 0:
            frame_faces.append([])
            continue
        cur = []
        for box, pts in zip(boxes, kps if kps is not None else []):
            b4 = box[:4].astype(np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                crop = face_align.norm_crop(image, landmark=pts, image_size=112)
            emb_x = unit(rec_x.get_feat(crop).flatten()).astype(np.float32)
            crop_idx = len(all_crops)
            all_crops.append(crop)
            cur.append({
                "box": b4,
                "score": float(box[4]),
                "kps": pts.astype(np.float32),
                "emb_x": emb_x,
                "_crop_idx": crop_idx,
            })
        frame_faces.append(cur)

    if all_crops:
        embs_z, norms_z = rec_z.embed_crops(all_crops, batch_size=batch_size)
        for cur in frame_faces:
            for f in cur:
                ci = f.pop("_crop_idx")
                f["emb_z"] = embs_z[ci]
                f["norm_z"] = float(norms_z[ci])
    return frame_faces


def extract_owner_photos_xz(app, rec_z: RecognizerZ, photos_dir: Path, work_dir: Path,
                            det_size: int, det_thresh: float):
    """只讀 17 張本人照片（執行前後核對 sha256），擷取 X & Z 特徵、norm_z 與 BlendSwap 來源張量。"""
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
            faces = detect_and_embed_xz_frames(app, rec_z, [image], det_size, det_thresh)[0]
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
    seed_emb_z = seed_photo["faces"][0]["emb_z"]

    z_pick_agree = 0
    multi_face_checked = 0
    for p in photos:
        faces = p.pop("faces")
        if not faces:
            p["emb_x"] = p["emb_z"] = None
            continue
        sims_x = np.array([float(f["emb_x"] @ seed_emb_x) for f in faces])
        sims_z = np.array([float(f["emb_z"] @ seed_emb_z) for f in faces])
        best_i = int(np.argmax(sims_x))
        if len(faces) > 1:
            multi_face_checked += 1
            if int(np.argmax(sims_z)) == best_i:
                z_pick_agree += 1
        best = faces[best_i]
        if float(sims_x[best_i]) < MIN_OWNER_COS:
            p["emb_x"] = p["emb_z"] = None
            continue
        p["emb"] = best["emb_x"]
        p["emb_x"] = best["emb_x"]
        p["emb_z"] = best["emb_z"]
        p["norm_z"] = best["norm_z"]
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
    log(f"本人照片雙模型擷取完成：{len(used)} 張；多人照片（{multi_face_checked} 張）X/Z 挑臉一致={z_pick_agree}/{multi_face_checked}；owner norm_z 中位={np.median([p['norm_z'] for p in used]):.2f}")
    return used


# ---------------------------------------------------------------- 階段一：Z（及 X+Z 融合）LFW + FairFace 校準

def extract_lfw_xz(app, rec_z: RecognizerZ, args, det_hash: str, rec_x_hash: str):
    from insightface.utils import face_align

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
        CACHE_VERSION_V5, "lfw_xz", listing, det_hash, rec_x_hash, rec_z.sha256,
        args.provider, args.det_size, args.det_thresh,
    ]).encode()).hexdigest()[:16]
    cache = cache_dir / f"lfw_xz_features_{sig}.npz"

    if cache.exists() and not args.fresh_cache:
        log(f"沿用 X+Z 的 LFW 特徵快取 {cache.name}")
        with np.load(cache, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        log(f"開始擷取 X+Z 的 LFW 特徵（{len(files):,} 張，batch={args.batch_size}，Z device={rec_z.device}）...")
        rec_x = app.models["recognition"]
        ex_list, ez_chunks, nz_chunks = [], [], []
        image_index, central, scores = [], [], []
        buf_crops = []
        t0 = time.time()

        def flush():
            if buf_crops:
                ez, nz = rec_z.embed_crops(buf_crops, batch_size=args.batch_size)
                ez_chunks.append(ez)
                nz_chunks.append(nz)
                buf_crops.clear()

        for n, f in enumerate(files):
            image = cv2.imread(str(f))
            if image is None:
                raise SystemExit(f"LFW 影像讀取失敗（第 {n} 個）")
            boxes, kps = app.det_model.detect(image, input_size=(args.det_size, args.det_size), det_thresh=args.det_thresh)
            if boxes is not None and len(boxes) > 0:
                mid = np.array([image.shape[1] / 2.0, image.shape[0] / 2.0])
                dists = [float(np.linalg.norm((b[:2] + b[2:4]) / 2.0 - mid)) for b in boxes]
                best_j = int(np.argmin(dists))
                for j, (b, pts) in enumerate(zip(boxes, kps)):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)
                        crop = face_align.norm_crop(image, landmark=pts, image_size=112)
                    ex_list.append(unit(rec_x.get_feat(crop).flatten()).astype(np.float32))
                    buf_crops.append(crop)
                    image_index.append(n)
                    central.append(j == best_j)
                    scores.append(float(b[4]))
                    if len(buf_crops) >= args.batch_size:
                        flush()
            if (n + 1) % 2000 == 0 or (n + 1) == len(files):
                flush()
                dt = time.time() - t0
                log(f"  XZ-LFW {n + 1:,}/{len(files):,}（{dt / (n + 1) * 1000:.1f} ms/張，累積 {len(image_index):,} 臉）")
        flush()
        data = {
            "emb_x": np.stack(ex_list, axis=0).astype(np.float32) if ex_list else np.zeros((0, 512), np.float32),
            "emb_z": np.concatenate(ez_chunks, axis=0).astype(np.float32) if ez_chunks else np.zeros((0, 512), np.float32),
            "norm_z": np.concatenate(nz_chunks, axis=0).astype(np.float32) if nz_chunks else np.zeros((0,), np.float32),
            "image_index": np.array(image_index, dtype=np.int32),
            "central": np.array(central, dtype=bool),
            "score": np.array(scores, dtype=np.float32),
        }
        np.savez(cache, **data)
        cache.chmod(0o600)
        log(f"已寫入 XZ-LFW 特徵快取 {cache.name}")

    data["n_images"] = len(files)
    data["n_people"] = people
    data["cache_path"] = str(cache)
    return data


def extract_fairface_asian_xz(app, rec_z: RecognizerZ, args, det_hash: str, rec_x_hash: str):
    from insightface.utils import face_align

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
        CACHE_VERSION_V5, "fairface_asian_xz", listing, zip_stat.st_size,
        det_hash, rec_x_hash, rec_z.sha256, args.provider, args.det_size, args.det_thresh,
    ]).encode()).hexdigest()[:16]
    cache = cache_dir / f"fairface_asian_xz_features_{sig}.npz"

    if cache.exists() and not args.fresh_cache:
        log(f"沿用 X+Z 的 FairFace 亞洲臉特徵快取 {cache.name}")
        with np.load(cache, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        log(f"開始擷取 X+Z 的 FairFace 亞洲臉特徵（{len(rows):,} 張，不解壓全庫，batch={args.batch_size}）...")
        rec_x = app.models["recognition"]
        ex_list, ez_chunks, nz_chunks = [], [], []
        image_index, central, scores = [], [], []
        race_idx, gender_idx, age_idx, split_idx = [], [], [], []
        race_map = {k: i for i, k in enumerate(ASIAN_RACES)}
        gender_map = {k: i for i, k in enumerate(GENDER_ORDER)}
        age_map = {k: i for i, k in enumerate(AGE_ORDER)}
        split_map = {"train": 0, "val": 1}
        buf_crops = []
        t0 = time.time()

        def flush():
            if buf_crops:
                ez, nz = rec_z.embed_crops(buf_crops, batch_size=args.batch_size)
                ez_chunks.append(ez)
                nz_chunks.append(nz)
                buf_crops.clear()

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
                boxes, kps = app.det_model.detect(image, input_size=(args.det_size, args.det_size), det_thresh=args.det_thresh)
                if boxes is not None and len(boxes) > 0:
                    mid = np.array([image.shape[1] / 2.0, image.shape[0] / 2.0])
                    dists = [float(np.linalg.norm((b[:2] + b[2:4]) / 2.0 - mid)) for b in boxes]
                    best_j = int(np.argmin(dists))
                    for j, (b, pts) in enumerate(zip(boxes, kps)):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", FutureWarning)
                            crop = face_align.norm_crop(image, landmark=pts, image_size=112)
                        ex_list.append(unit(rec_x.get_feat(crop).flatten()).astype(np.float32))
                        buf_crops.append(crop)
                        image_index.append(n)
                        central.append(j == best_j)
                        scores.append(float(b[4]))
                        race_idx.append(race_map[r["race"]])
                        gender_idx.append(gender_map[r["gender"]])
                        age_idx.append(age_map[r["age"]])
                        split_idx.append(split_map[r["split"]])
                        if len(buf_crops) >= args.batch_size:
                            flush()
                if (n + 1) % 3000 == 0 or (n + 1) == len(rows):
                    flush()
                    dt = time.time() - t0
                    log(f"  XZ-FairFace {n + 1:,}/{len(rows):,}（{dt / (n + 1) * 1000:.1f} ms/張，累積 {len(image_index):,} 臉）")
        flush()
        data = {
            "emb_x": np.stack(ex_list, axis=0).astype(np.float32) if ex_list else np.zeros((0, 512), np.float32),
            "emb_z": np.concatenate(ez_chunks, axis=0).astype(np.float32) if ez_chunks else np.zeros((0, 512), np.float32),
            "norm_z": np.concatenate(nz_chunks, axis=0).astype(np.float32) if nz_chunks else np.zeros((0,), np.float32),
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
        log(f"已寫入 XZ-FairFace 特徵快取 {cache.name}")

    data["n_images"] = len(rows)
    data["split_counts"] = split_counts
    data["cache_path"] = str(cache)
    return data


def _eval_scores_20splits(splits, owner_ex, owner_ez, neg_ex, neg_ez, std_params, mode: str):
    """計算多模型融合分數（XZ_mean / XZ_max）於 20 次切分下的 FAR 1%/0.1%/0.01% 門檻與 TAR。"""
    mu_x, sd_x = std_params["X"]["mean"], std_params["X"]["std"]
    mu_z, sd_z = std_params["Z"]["mean"], std_params["Z"]["std"]
    fars = (0.01, 0.001, 0.0001)
    rows = []
    for ref, query in splits:
        tx = unit(owner_ex[ref].mean(axis=0))
        tz = unit(owner_ez[ref].mean(axis=0))
        gx = (owner_ex[query] @ tx - mu_x) / sd_x
        gz = (owner_ez[query] @ tz - mu_z) / sd_z
        ix = (neg_ex @ tx - mu_x) / sd_x
        iz = (neg_ez @ tz - mu_z) / sd_z
        if mode == "XZ_mean":
            gen = 0.5 * (gx + gz)
            imp = 0.5 * (ix + iz)
        elif mode == "XZ_max":
            gen = np.maximum(gx, gz)
            imp = np.maximum(ix, iz)
        else:
            raise ValueError(mode)
        imp_s = np.sort(imp)
        n = imp_s.size
        rec = {"min_genuine": float(gen.min()), "max_impostor": float(imp_s[-1])}
        for f in fars:
            idx = min(int(np.floor(f * n + 1e-9)), n - 1)
            thr = float(imp_s[n - 1 - idx])
            rec[f"thr@{f}"] = thr
            rec[f"tar@{f}"] = float(np.mean(gen > thr))
        rows.append(rec)

    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    return out


def lfw_sanity_check(args, lfw_xz: dict, seed: int) -> dict:
    """前處理健全性檢查：用 LFW 資料夾名稱當身分，取中央臉組同人配對與等量級異人配對，
    比較 X 與 Z 的 TAR@FAR=0.1%（色彩順序或對齊錯誤會讓數字明顯崩掉）。"""
    base = args.lfw / "extracted" / "lfw"
    files = sorted(base.glob("*/*.jpg"))
    cen = np.where(lfw_xz["central"])[0]
    names = [files[i].parent.name for i in lfw_xz["image_index"][cen]]
    by = {}
    for j, nm in zip(cen, names):
        by.setdefault(nm, []).append(int(j))
    rng = np.random.default_rng(seed)
    gen = []
    for ids in by.values():
        pairs = [(a, b) for k, a in enumerate(ids) for b in ids[k + 1:]]
        if len(pairs) > 20:
            pairs = [pairs[i] for i in rng.choice(len(pairs), 20, replace=False)]
        gen.extend(pairs)
    name_of = dict(zip(cen.tolist(), names))
    a = rng.choice(cen, 400000)
    b = rng.choice(cen, 400000)
    keep = np.array([name_of[int(i)] != name_of[int(j)] for i, j in zip(a, b)])
    a, b = a[keep], b[keep]
    gen = np.array(gen)
    out = {"n_genuine": int(len(gen)), "n_impostor": int(len(a))}
    for m, key in (("X", "emb_x"), ("Z", "emb_z")):
        e = lfw_xz[key]
        g = np.einsum("ij,ij->i", e[gen[:, 0]], e[gen[:, 1]])
        imp = np.sort(np.einsum("ij,ij->i", e[a], e[b]))
        thr = float(imp[int(np.ceil(len(imp) * (1 - 0.001))) - 1])
        out[m] = {"tar_at_far_0.1pct": float((g > thr).mean()), "thr": thr}
    log(f"LFW 健全性檢查（同人 {out['n_genuine']:,} 對）：X TAR@0.1%={out['X']['tar_at_far_0.1pct']*100:.2f}%、"
        f"Z TAR@0.1%={out['Z']['tar_at_far_0.1pct']*100:.2f}%")
    return out


def count_macs_g(model: nn.Module, device) -> float:
    """以 forward hook 計算 Conv2d／Linear 的乘加次數（G MACs，輸入 1×3×112×112）。"""
    total = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            total[0] += out.numel() * mod.weight[0].numel()
        else:
            total[0] += out.numel() * mod.in_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(torch.zeros((1, 3, 112, 112), dtype=torch.float32, device=device))
    for h in hs:
        h.remove()
    return total[0] / 1e9


def calibrate_z_and_fusion(owner_photos, lfw_xz, ff_xz, args):
    """以與 v1/v2/v4 完全相同的 20 次切分校準 Z（AdaFace IR-101），同時算出 X/Z 亞洲臉標準化參數與 X+Z 融合門檻。"""
    groups = {}
    for j, p in enumerate(owner_photos):
        groups.setdefault(p["group"], {"year": str(p["year"]), "members": []})["members"].append(j)
    n_ref = round(len(owner_photos) / 3)
    splits = make_splits(groups, n_ref, args.splits, args.seed)
    for ref, query in splits:
        assert not {owner_photos[j]["group"] for j in ref} & {owner_photos[j]["group"] for j in query}

    v1_splits_path = args.out / "splits.csv"
    splits_verified = False
    if v1_splits_path.exists() and args.splits == 20 and args.seed == 20261129:
        with open(v1_splits_path, encoding="utf-8-sig") as f:
            v1_refs = [row["reference_ids"] for row in csv.DictReader(f) if row["kind"] == "template"]
        cur_refs = [" ".join(owner_photos[j]["id"] for j in ref) for ref, _ in splits]
        if v1_refs != cur_refs:
            raise SystemExit("辨識器 Z 校準切分與 v1 splits.csv 不一致！")
        splits_verified = True
        log("已核對：辨識器 Z 的 20 次切分與 v1/v2/v4 splits.csv 完全一致")

    emb_x = np.stack([p["emb_x"] for p in owner_photos]).astype(np.float64)
    emb_z = np.stack([p["emb_z"] for p in owner_photos]).astype(np.float64)

    lfw_x = lfw_xz["emb_x"].astype(np.float64)
    lfw_z = lfw_xz["emb_z"].astype(np.float64)
    ff_x = ff_xz["emb_x"].astype(np.float64)
    ff_z = ff_xz["emb_z"].astype(np.float64)
    comb_x = np.concatenate([lfw_x, ff_x], axis=0)
    comb_z = np.concatenate([lfw_z, ff_z], axis=0)

    lfw_z_cen = lfw_z[lfw_xz["central"]]
    ff_z_cen = ff_z[ff_xz["central"]]
    comb_z_cen = np.concatenate([lfw_z_cen, ff_z_cen], axis=0)

    # 1. Z 完整校準（與 v2/v4 格式完全一致）
    groups_all_z = {
        "lfw_only": summarize_eval(splits, emb_z, lfw_z, keep_scores=True),
        "asian_only": summarize_eval(splits, emb_z, ff_z, keep_scores=True),
        "combined": summarize_eval(splits, emb_z, comb_z, keep_scores=True),
    }
    groups_cen_z = {
        "lfw_only": summarize_eval(splits, emb_z, lfw_z_cen, keep_scores=False),
        "asian_only": summarize_eval(splits, emb_z, ff_z_cen, keep_scores=False),
        "combined": summarize_eval(splits, emb_z, comb_z_cen, keep_scores=False),
    }
    lfw_01_thrs_z = [r["template"]["thr@0.001"] for r in groups_all_z["lfw_only"]["rows"]]
    cross_far_z = cross_far_over_splits(splits, emb_z, ff_z, lfw_01_thrs_z)

    # Z 次群組分析
    full_tpl_z = unit(emb_z.mean(axis=0))
    cen_mask = ff_xz["central"]
    cen_scores_z = ff_z[cen_mask] @ full_tpl_z
    cen_race = ff_xz["race_idx"][cen_mask]
    cen_gender = ff_xz["gender_idx"][cen_mask]
    thr_lfw_01_z = groups_all_z["lfw_only"]["agg"]["template"]["thr@0.001"]["mean"]
    thr_asian_01_z = groups_all_z["asian_only"]["agg"]["template"]["thr@0.001"]["mean"]
    subgroups_rg_z = {}
    for ri, rname in enumerate(ASIAN_RACES):
        for gi, gname in enumerate(GENDER_ORDER):
            m = (cen_race == ri) & (cen_gender == gi)
            subgroups_rg_z[f"{rname} / {gname}"] = subgroup_stats(cen_scores_z, m, thr_lfw_01_z, thr_asian_01_z)

    # 2. X 同步核對（應與 v2 完全一致）並計算 FairFace 亞洲臉標準化 (mu, sd)
    groups_asian_x = summarize_eval(splits, emb_x, ff_x, keep_scores=True)
    ff_scores_x_pool = np.concatenate([imp for _, imp in groups_asian_x["kept"]["template"]])
    ff_scores_z_pool = np.concatenate([imp for _, imp in groups_all_z["asian_only"]["kept"]["template"]])
    std_params = {
        "X": {"mean": float(ff_scores_x_pool.mean()), "std": float(ff_scores_x_pool.std())},
        "Z": {"mean": float(ff_scores_z_pool.mean()), "std": float(ff_scores_z_pool.std())},
    }
    log(f"FairFace 亞洲臉標準化參數：X mean={std_params['X']['mean']:.4f} sd={std_params['X']['std']:.4f} | "
        f"Z mean={std_params['Z']['mean']:.4f} sd={std_params['Z']['std']:.4f}")

    # 3. X+Z 融合（XZ_mean / XZ_max）於 LFW / 亞洲臉 / 合併組校準
    fusion_cal = {}
    for mode in ("XZ_mean", "XZ_max"):
        fusion_cal[mode] = {
            "lfw_only": _eval_scores_20splits(splits, emb_x, emb_z, lfw_x, lfw_z, std_params, mode),
            "asian_only": _eval_scores_20splits(splits, emb_x, emb_z, ff_x, ff_z, std_params, mode),
            "combined": _eval_scores_20splits(splits, emb_x, emb_z, comb_x, comb_z, std_params, mode),
        }

    # 4. 建立供「亞洲臉審計」使用的完整 35,124 張 FairFace 亞洲臉分數（對跨場合 9 張評估樣板）
    split_occ = split_owner_by_occasion(owner_photos)
    tmpl_x_9 = unit(np.mean([p["emb_x"] for p in split_occ["template_photos"]], axis=0)).astype(np.float64)
    tmpl_z_9 = unit(np.mean([p["emb_z"] for p in split_occ["template_photos"]], axis=0)).astype(np.float64)
    audit_ff_x = (ff_x @ tmpl_x_9).astype(np.float64)
    audit_ff_z = (ff_z @ tmpl_z_9).astype(np.float64)
    audit_ff_zx = (audit_ff_x - std_params["X"]["mean"]) / std_params["X"]["std"]
    audit_ff_zz = (audit_ff_z - std_params["Z"]["mean"]) / std_params["Z"]["std"]
    asian_audit_scores = {
        "X": audit_ff_x,
        "Z": audit_ff_z,
        "XZ_mean": 0.5 * (audit_ff_zx + audit_ff_zz),
        "XZ_max": np.maximum(audit_ff_zx, audit_ff_zz),
    }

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

    def pack_thrs_z(g):
        return {
            "lfw_1": round(g["lfw_only"]["agg"]["template"]["thr@0.01"]["mean"], 4),
            "lfw_01": round(g["lfw_only"]["agg"]["template"]["thr@0.001"]["mean"], 4),
            "lfw_001": round(g["lfw_only"]["agg"]["template"]["thr@0.0001"]["mean"], 4),
            "asian_1": round(g["asian_only"]["agg"]["template"]["thr@0.01"]["mean"], 4),
            "asian_01": round(g["asian_only"]["agg"]["template"]["thr@0.001"]["mean"], 4),
            "asian_001": round(g["asian_only"]["agg"]["template"]["thr@0.0001"]["mean"], 4),
            "combined_1": round(g["combined"]["agg"]["template"]["thr@0.01"]["mean"], 4),
            "combined_01": round(g["combined"]["agg"]["template"]["thr@0.001"]["mean"], 4),
            "combined_001": round(g["combined"]["agg"]["template"]["thr@0.0001"]["mean"], 4),
        }

    thresholds_z = pack_thrs_z(groups_all_z)
    thresholds_x_check = {
        "asian_1": round(groups_asian_x["agg"]["template"]["thr@0.01"]["mean"], 4),
        "asian_01": round(groups_asian_x["agg"]["template"]["thr@0.001"]["mean"], 4),
        "asian_001": round(groups_asian_x["agg"]["template"]["thr@0.0001"]["mean"], 4),
    }
    thresholds_fusion = {}
    for mode in ("XZ_mean", "XZ_max"):
        fc = fusion_cal[mode]
        thresholds_fusion[mode] = {
            "lfw_1": round(fc["lfw_only"]["thr@0.01"]["mean"], 4),
            "lfw_01": round(fc["lfw_only"]["thr@0.001"]["mean"], 4),
            "lfw_001": round(fc["lfw_only"]["thr@0.0001"]["mean"], 4),
            "asian_1": round(fc["asian_only"]["thr@0.01"]["mean"], 4),
            "asian_01": round(fc["asian_only"]["thr@0.001"]["mean"], 4),
            "asian_001": round(fc["asian_only"]["thr@0.0001"]["mean"], 4),
            "combined_1": round(fc["combined"]["thr@0.01"]["mean"], 4),
            "combined_01": round(fc["combined"]["thr@0.001"]["mean"], 4),
            "combined_001": round(fc["combined"]["thr@0.0001"]["mean"], 4),
        }

    log("辨識器 Z（AdaFace IR-101 WebFace12M）校準完成（20 次切分樣板平均）：")
    log(f"  LFW    FAR 1%/0.1%/0.01% = {thresholds_z['lfw_1']:.3f} / {thresholds_z['lfw_01']:.3f} / {thresholds_z['lfw_001']:.3f}")
    log(f"  亞洲臉 FAR 1%/0.1%/0.01% = {thresholds_z['asian_1']:.3f} / {thresholds_z['asian_01']:.3f} / {thresholds_z['asian_001']:.3f}")
    log(f"  合併組 FAR 1%/0.1%/0.01% = {thresholds_z['combined_1']:.3f} / {thresholds_z['combined_01']:.3f} / {thresholds_z['combined_001']:.3f}")
    log(f"  跨組誤報（Z LFW 0.1% 套用到亞洲臉）= {cross_far_z['mean'] * 100:.2f}%")
    log(f"  同步核對 X 亞洲臉 1%/0.1%/0.01% = {thresholds_x_check['asian_1']:.3f} / {thresholds_x_check['asian_01']:.3f} / {thresholds_x_check['asian_001']:.3f}")
    for mode in ("XZ_mean", "XZ_max"):
        tf = thresholds_fusion[mode]
        log(f"  {mode:7s} 亞洲臉 FAR 1%/0.1%/0.01% (z-score) = {tf['asian_1']:.3f} / {tf['asian_01']:.3f} / {tf['asian_001']:.3f} "
            f"(TAR@0.1%={fusion_cal[mode]['asian_only']['tar@0.001']['mean']*100:.1f}%)")

    return {
        "splits_verified_against_v1": splits_verified,
        "n_splits": len(splits),
        "n_ref": n_ref,
        "lfw_n_images": lfw_xz["n_images"],
        "lfw_n_people": lfw_xz["n_people"],
        "lfw_n_faces": int(lfw_z.shape[0]),
        "fairface_n_images": ff_xz["n_images"],
        "fairface_n_faces": int(ff_z.shape[0]),
        "combined_n_faces": int(comb_z.shape[0]),
        "thresholds_z": thresholds_z,
        "thresholds_x_recheck": thresholds_x_check,
        "thresholds_fusion": thresholds_fusion,
        "std_params_asian": std_params,
        "cross_far_lfw01_on_asian_z": cross_far_z,
        "groups_all_faces_z": {k: strip_eval(v) for k, v in groups_all_z.items()},
        "groups_central_face_only_z": {k: strip_eval(v) for k, v in groups_cen_z.items()},
        "fusion_calibration": fusion_cal,
        "subgroups_rg_central_z": subgroups_rg_z,
        "cache_files": {"lfw": lfw_xz["cache_path"], "fairface": ff_xz["cache_path"]},
        "_kept_for_plot_z": {k: v["kept"] for k, v in groups_all_z.items()},
        "_n_faces_for_plot_z": {k: v["n_faces"] for k, v in groups_all_z.items()},
        "_asian_audit_scores": asian_audit_scores,
    }


# ---------------------------------------------------------------- 軌跡層級特徵與投票規則

def build_track_records(frame_faces, frame_times, tmpl_emb: dict, std_params: dict,
                        min_len: int = MIN_TRACK_LEN, primary_map=None, secondary_map=None,
                        sx: float = 1.0, sy: float = 1.0):
    """把整支影片的偵測結果串成純空間／IoU 臉部軌跡，計算每條軌跡於所有投票規則下的分數。

    注意：絕不將原始特徵向量寫入專案 JSON/CSV，僅保留彙總後的純量軌跡分數與中繼統計。
    """
    tracks = track_faces_spatial(frame_faces, frame_times, max_gap_s=1.5)
    mu_x, sd_x = std_params["X"]["mean"], std_params["X"]["std"]
    mu_z, sd_z = std_params["Z"]["mean"], std_params["Z"]["std"]
    tx = tmpl_emb["X"].astype(np.float64)
    tz = tmpl_emb["Z"].astype(np.float64)

    n_short_dropped = 0
    records = []
    for tr_idx, tr in enumerate(tracks):
        if len(tr) < min_len:
            n_short_dropped += 1
            continue

        ex = np.stack([frame_faces[p][fi]["emb_x"] for p, fi in tr], axis=0).astype(np.float64)
        ez = np.stack([frame_faces[p][fi]["emb_z"] for p, fi in tr], axis=0).astype(np.float64)
        nz = np.array([frame_faces[p][fi]["norm_z"] for p, fi in tr], dtype=np.float64)
        ds = np.array([frame_faces[p][fi]["score"] for p, fi in tr], dtype=np.float64)
        fw = np.array([max(float(frame_faces[p][fi]["box"][2] - frame_faces[p][fi]["box"][0]), 1.0)
                       for p, fi in tr], dtype=np.float64)
        positions = [p for p, _ in tr]

        # 逐幀分數
        fx = ex @ tx
        fz = ez @ tz
        zfx = (fx - mu_x) / sd_x
        zfz = (fz - mu_z) / sd_z
        f_xz_mean = 0.5 * (zfx + zfz)
        f_xz_max = np.maximum(zfx, zfz)
        frame_scores = {"X": fx, "Z": fz, "XZ_mean": f_xz_mean, "XZ_max": f_xz_max}

        # 品質代理 1：AdaFace 特徵範數；品質代理 2：det_score * sqrt(face_w)
        q_norm = np.maximum(nz, 1e-6)
        q_detw = np.maximum(ds * np.sqrt(fw), 1e-6)

        def weighted_mean_emb_scores(q: np.ndarray, keep_frac: float):
            L = len(q)
            k_keep = max(min(L, MIN_TRACK_LEN), int(np.ceil(L * keep_frac)))
            idx = np.argsort(q)[-k_keep:]
            w = q[idx][:, None]
            mx = unit((ex[idx] * w).sum(axis=0))
            mz = unit((ez[idx] * w).sum(axis=0))
            sx_val = float(mx @ tx)
            sz_val = float(mz @ tz)
            zx_val = (sx_val - mu_x) / sd_x
            zz_val = (sz_val - mu_z) / sd_z
            return {
                "X": sx_val,
                "Z": sz_val,
                "XZ_mean": 0.5 * (zx_val + zz_val),
                "XZ_max": float(max(zx_val, zz_val)),
            }

        # R1：軌跡平均特徵 vs 樣板（等權）
        mean_x = float(unit(ex.mean(axis=0)) @ tx)
        mean_z = float(unit(ez.mean(axis=0)) @ tz)
        z_mean_x = (mean_x - mu_x) / sd_x
        z_mean_z = (mean_z - mu_z) / sd_z
        r_mean_emb = {
            "X": mean_x,
            "Z": mean_z,
            "XZ_mean": 0.5 * (z_mean_x + z_mean_z),
            "XZ_max": float(max(z_mean_x, z_mean_z)),
        }

        # R0：逐幀中位數
        r_frame_med = {m: float(np.median(frame_scores[m])) for m in MODELS_ALL}

        # R2：品質加權平均（丟掉最差 30% / 50%）
        r_qw_norm_30 = weighted_mean_emb_scores(q_norm, 0.70)
        r_qw_norm_50 = weighted_mean_emb_scores(q_norm, 0.50)
        r_qw_detw_30 = weighted_mean_emb_scores(q_detw, 0.70)
        r_qw_detw_50 = weighted_mean_emb_scores(q_detw, 0.50)

        # R3：幀比例 >= k 等價分數（order statistic：要讓至少 ceil(k*L) 幀 >= tau，
        # 等價於第 ceil(k*L) 大的逐幀分數 >= tau！）
        r_frac_equiv = {}
        for k in K_SWEEP:
            req = max(1, int(np.ceil(k * len(tr) - 1e-12)))
            r_frac_equiv[k] = {
                m: float(np.sort(frame_scores[m])[-req]) for m in MODELS_ALL
            }

        # 判別此軌跡屬於主角或配角（僅在換臉評估影片有提供 primary_map 時）
        role = "neg"
        if primary_map is not None:
            pri_hits = 0
            sec_hits = 0
            for p, fi in tr:
                box = frame_faces[p][fi]["box"]
                if p in primary_map:
                    pb = primary_map[p]["box"]
                    sc_p = np.array([pb[0] * sx, pb[1] * sy, pb[2] * sx, pb[3] * sy], dtype=np.float32)
                    if iou(box, sc_p) >= 0.15 or np.linalg.norm((box[:2] + box[2:]) / 2 - (sc_p[:2] + sc_p[2:]) / 2) <= 0.8 * max(sc_p[2] - sc_p[0], 1.0):
                        pri_hits += 1
                if secondary_map and p in secondary_map:
                    sb = secondary_map[p]["box"]
                    sc_s = np.array([sb[0] * sx, sb[1] * sy, sb[2] * sx, sb[3] * sy], dtype=np.float32)
                    if iou(box, sc_s) >= 0.15 or np.linalg.norm((box[:2] + box[2:]) / 2 - (sc_s[:2] + sc_s[2:]) / 2) <= 0.8 * max(sc_s[2] - sc_s[0], 1.0):
                        sec_hits += 1
            if pri_hits >= sec_hits and pri_hits > 0:
                role = "primary"
            elif sec_hits > pri_hits:
                role = "secondary"
            else:
                role = "other"

        # R0b：連續 >= CONSEC_N 幀的純量等價分數＝所有「原始時間軸上連續 5 幀」視窗最小值之最大值
        #（缺幀即中斷；沒有任何完整視窗時給極小值，代表任何門檻都不通過）
        r_consec = {}
        for m in MODELS_ALL:
            best_win = NEVER_PASS
            for a in range(0, len(positions) - CONSEC_N + 1):
                if positions[a + CONSEC_N - 1] - positions[a] == CONSEC_N - 1:
                    best_win = max(best_win, float(frame_scores[m][a:a + CONSEC_N].min()))
            r_consec[m] = best_win

        records.append({
            "frame_scores": frame_scores if primary_map is not None else None,
            "track_idx": tr_idx,
            "role": role,
            "length": len(tr),
            "positions": positions,
            "med_face_w": float(np.median(fw)),
            "med_det_score": float(np.median(ds)),
            "med_norm_z": float(np.median(nz)),
            "corr_norm_z_cos_z": float(np.corrcoef(nz, fz)[0, 1]) if (len(tr) >= 5 and np.std(nz) > 1e-6 and np.std(fz) > 1e-6) else float("nan"),
            "corr_detw_cos_z": float(np.corrcoef(q_detw, fz)[0, 1]) if (len(tr) >= 5 and np.std(q_detw) > 1e-6 and np.std(fz) > 1e-6) else float("nan"),
            "scores": {
                "frame_median": r_frame_med,
                "consec5": r_consec,
                "track_mean_emb": r_mean_emb,
                "qw_norm_drop30": r_qw_norm_30,
                "qw_norm_drop50": r_qw_norm_50,
                "qw_detw_drop30": r_qw_detw_30,
                "qw_detw_drop50": r_qw_detw_50,
                **{f"frac_k{int(round(k * 10)):02d}": r_frac_equiv[k] for k in K_SWEEP},
            },
        })
    return records, n_short_dropped


# ---------------------------------------------------------------- 階段二：DFDC 非主人負軌跡收集

def select_dfdc_negative_videos(meta: dict, fakes_per_orig: int, seed: int):
    reals = sorted(k for k, v in meta.items() if v.get("label") == "REAL")
    by_orig = {}
    for k, v in meta.items():
        if v.get("label") == "FAKE":
            orig = v.get("original")
            by_orig.setdefault(orig, []).append(k)
    rng = random.Random(seed)
    fakes = []
    for r in reals:
        pool = sorted(by_orig.get(r, []))
        if len(pool) <= fakes_per_orig:
            picked = pool
        else:
            picked = sorted(rng.sample(pool, fakes_per_orig))
        fakes.extend(picked)
    return reals, fakes


def collect_dfdc_negative_tracks(app, rec_z: RecognizerZ, meta: dict, tmpl_emb: dict,
                                 std_params: dict, args, det_hash: str, rec_x_hash: str,
                                 tmp_videos_dir: Path):
    """擷取 DFDC 全部 86 支 REAL ＋ 抽樣之 DFDC FAKE（均未換到主人）之軌跡分數，
    並對全部 86 支 REAL 額外測試 CRF28+480p 與 CRF35+360p 壓縮下之非主人軌跡誤報。
    快取僅存軌跡分數（純量，不含臉部影像或特徵向量）於 --work-dir/cache/（權限 0600）。
    """
    reals, fakes_deg = select_dfdc_negative_videos(meta, args.fakes_per_orig, args.seed)
    _, fakes = select_dfdc_negative_videos(meta, 10 ** 9, args.seed)
    deg_set = set(reals) | set(fakes_deg)
    all_vids = [(v, "REAL") for v in reals] + [(v, "FAKE") for v in fakes]

    cache_dir = args.work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.chmod(0o700)

    tmpl_sig = hashlib.sha256(
        np.concatenate([tmpl_emb["X"].astype(np.float32), tmpl_emb["Z"].astype(np.float32)]).tobytes()
    ).hexdigest()[:16]
    sig = hashlib.sha256(json.dumps([
        CACHE_VERSION_V5 + 1, "dfdc_neg_tracks", len(reals), len(fakes), args.fakes_per_orig,
        args.seed, args.fps, args.short, args.det_size, args.det_thresh,
        det_hash, rec_x_hash, rec_z.sha256, tmpl_sig,
    ]).encode()).hexdigest()[:16]
    cache_path = cache_dir / f"dfdc_neg_tracks_{sig}.json"

    if cache_path.exists() and not args.fresh_cache:
        log(f"沿用 DFDC 非主人軌跡分數快取 {cache_path.name}")
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached, int(cached.get("deleted_mp4", 0))

    log(f"開始擷取 DFDC 非主人軌跡：720p {len(reals)} REAL + {len(fakes)} FAKE = {len(all_vids)} 支；壓縮畫質 {len(deg_set)} 支...")
    clean_tracks = []
    deg480_tracks = []
    deg360_tracks = []
    short_dropped = {"clean_all": 0, "real_crf28_480": 0, "real_crf35_360": 0}
    deleted_mp4 = 0
    t0 = time.time()

    def strip_for_json(rec, vname, vlabel):
        return {
            "video": vname,
            "label": vlabel,
            "track_idx": rec["track_idx"],
            "length": rec["length"],
            "positions": rec["positions"],
            "med_face_w": rec["med_face_w"],
            "med_det_score": rec["med_det_score"],
            "med_norm_z": rec["med_norm_z"],
            "scores": rec["scores"],
        }

    def prepare(item):
        vname, vlabel = item
        with ZipVideo(args.zip, args.zip_prefix, vname, tmp_videos_dir) as vpath:
            raw_frames, _, vinfo = decode_sampled(vpath, [args.fps])
        frames_720 = [resize_short(fr, args.short)[0] for _, fr in raw_frames]
        frame_times = [fidx / vinfo["source_fps"] for fidx, _ in raw_frames]
        degraded = []
        if vname in deg_set:
            for qname, crf, tshort, _ in deg_specs:
                tmp_mp4 = tmp_videos_dir / f"neg_{vname.replace('.mp4', '')}_{qname}.mp4"
                dec_fr, _, _ = roundtrip_h264(frames_720, tmp_mp4, args.fps, crf=crf, target_short=tshort)
                degraded.append(dec_fr)
        return vname, vlabel, frames_720, frame_times, degraded

    def prefetch(items, workers=3, depth=4):
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pending = deque()
            for item in items:
                pending.append(ex.submit(prepare, item))
                if len(pending) >= depth:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()

    deg_specs = (("real_crf28_480", 28, 480, deg480_tracks), ("real_crf35_360", 35, 360, deg360_tracks))
    for idx, (vname, vlabel, frames_720, frame_times, degraded) in enumerate(prefetch(all_vids), 1):
        deleted_mp4 += 1 + len(degraded)
        ff720 = detect_and_embed_xz_frames(app, rec_z, frames_720, args.det_size, args.det_thresh, batch_size=args.batch_size)
        recs, n_drop = build_track_records(ff720, frame_times, tmpl_emb, std_params)
        short_dropped["clean_all"] += n_drop
        for r in recs:
            clean_tracks.append(strip_for_json(r, vname, vlabel))

        for (qname, _, _, dst_list), dec_fr in zip(deg_specs, degraded):
            ff_d = detect_and_embed_xz_frames(app, rec_z, dec_fr, args.det_size, args.det_thresh, batch_size=args.batch_size)
            drecs, dn_drop = build_track_records(ff_d, frame_times, tmpl_emb, std_params)
            short_dropped[qname] += dn_drop
            for r in drecs:
                dst_list.append(strip_for_json(r, vname, vlabel))
        del degraded

        if idx % 50 == 0 or idx == len(all_vids):
            dt = time.time() - t0
            log(f"  DFDC 非主人 {idx}/{len(all_vids)}（{dt / idx:.2f} s/片；累積 clean 軌跡 {len(clean_tracks)}、"
                f"480p {len(deg480_tracks)}、360p {len(deg360_tracks)}）")

    payload = {
        "n_real_videos": len(reals),
        "n_fake_videos": len(fakes),
        "n_total_videos": len(all_vids),
        "n_deg_videos": len(deg_set),
        "n_deg_fake_videos": len(fakes_deg),
        "short_dropped": short_dropped,
        "clean_all": clean_tracks,
        "real_crf28_480": deg480_tracks,
        "real_crf35_360": deg360_tracks,
    }
    payload["deleted_mp4"] = deleted_mp4
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    cache_path.chmod(0o600)
    log(f"已寫入 DFDC 非主人軌跡分數快取 {cache_path.name}（clean 軌跡={len(clean_tracks)}，480p={len(deg480_tracks)}，360p={len(deg360_tracks)}）")

    return payload, deleted_mp4


# ---------------------------------------------------------------- 階段三：換臉重跑與軌跡評估

def run_swaps_and_track_eval(app, rec_z: RecognizerZ, swapper_a, swapper_b,
                             owner_photos, split, used_source_ids, tmpl_emb,
                             std_params, meta, args, tmp_videos_dir: Path):
    """用與 v4 相同的 9 支 DFDC REAL、4 張來源照、相同跨場合樣板，重跑換臉器 A 與 B，
    在 clean_720 / crf28_480 / crf35_360 三畫質下直接對換臉影片做純空間軌跡追蹤與投票評估。
    所有換臉影格僅存記憶體、壓縮暫存 .mp4 立即刪除、不留任何抽樣影格。
    """
    for vname, _, _ in DEFAULT_VIDEOS:
        if vname not in meta or meta[vname]["label"] != "REAL":
            raise SystemExit(f"拒絕處理非 DFDC REAL 影片：{vname}")

    photo_by_id = {p["id"]: p for p in owner_photos}
    deleted_mp4 = 0
    swap_eval_runs = {(sw, q): [] for sw in SWAPPERS for q in QUALITIES}
    video_face_w = {}

    log("=== 階段三：重跑換臉器 A 與 B（9 支 DFDC REAL × 4 來源照 × 3 畫質，全軌跡評估） ===")
    for v_idx, (vname, vgrp, vorient) in enumerate(DEFAULT_VIDEOS, 1):
        log(f"[{v_idx}/{len(DEFAULT_VIDEOS)}] 解碼原片 {vname}（{vgrp} 群／{vorient}）...")
        with ZipVideo(args.zip, args.zip_prefix, vname, tmp_videos_dir) as vpath:
            raw_frames, _, vinfo = decode_sampled(vpath, [args.fps])
        deleted_mp4 += 1

        frames_720 = [resize_short(fr, args.short)[0] for _, fr in raw_frames]
        frame_times = [fidx / vinfo["source_fps"] for fidx, _ in raw_frames]
        n_frames = len(frames_720)
        h720, w720 = frames_720[0].shape[:2]

        orig_ff = detect_and_embed_xz_frames(app, rec_z, frames_720, args.det_size, args.det_thresh, batch_size=args.batch_size)
        orig_tracks = track_faces_spatial(orig_ff, frame_times, max_gap_s=1.5)
        if not orig_tracks:
            raise RuntimeError(f"原片 {vname} 找不到任何臉軌跡")
        primary_map = {pos: orig_ff[pos][fi] for pos, fi in orig_tracks[0]}
        secondary_map = {pos: orig_ff[pos][fi] for pos, fi in orig_tracks[1]} if len(orig_tracks) > 1 else {}
        primary_positions = sorted(primary_map.keys())
        video_face_w[vname] = float(np.median([primary_map[p]["box"][2] - primary_map[p]["box"][0] for p in primary_positions]))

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

                for qname in QUALITIES:
                    crf, tshort = QUALITY_PARAMS[qname]
                    if crf is None:
                        eval_frames = swapped_frames
                        sx, sy = 1.0, 1.0
                    else:
                        tmp_mp4 = tmp_videos_dir / f"sw_{sw}_{vname.replace('.mp4', '')}_{sid}_{qname}.mp4"
                        eval_frames, (wq, hq), _ = roundtrip_h264(swapped_frames, tmp_mp4, args.fps, crf=crf, target_short=tshort)
                        deleted_mp4 += 1
                        sx, sy = wq / w720, hq / h720

                    ff = detect_and_embed_xz_frames(app, rec_z, eval_frames, args.det_size, args.det_thresh, batch_size=args.batch_size)
                    recs, n_drop = build_track_records(
                        ff, frame_times, tmpl_emb, std_params,
                        primary_map=primary_map, secondary_map=secondary_map, sx=sx, sy=sy,
                    )
                    pri_recs = [r for r in recs if r["role"] == "primary"]
                    sec_recs = [r for r in recs if r["role"] == "secondary"]
                    pri_det_frames = len({p for r in pri_recs for p in r["positions"]})
                    swap_eval_runs[(sw, qname)].append({
                        "video": vname,
                        "group": vgrp,
                        "orientation": vorient,
                        "source_id": sid,
                        "n_primary_expected": len(primary_positions),
                        "n_primary_detected": pri_det_frames,
                        "n_primary_tracks": len(pri_recs),
                        "n_secondary_tracks": len(sec_recs),
                        "n_short_dropped": n_drop,
                        "primary_tracks": pri_recs,
                        "secondary_tracks": sec_recs,
                    })
                    if crf is not None:
                        del eval_frames

                del swapped_frames

        # 印該片 B 換臉器於三畫質下的軌跡平均特徵中位數（X vs Z）
        b_info = []
        for qname in QUALITIES:
            sub = swap_eval_runs[("B", qname)][-4:]
            xv = [r["scores"]["track_mean_emb"]["X"] for run in sub for r in run["primary_tracks"]]
            zv = [r["scores"]["track_mean_emb"]["Z"] for run in sub for r in run["primary_tracks"]]
            b_info.append(f"{qname}: X={np.median(xv):.3f}/Z={np.median(zv):.3f}" if xv else f"{qname}: 無軌跡")
        log(f"  完成 {vname}（B 軌跡平均特徵：" + " | ".join(b_info) + "）")

    return swap_eval_runs, video_face_w, deleted_mp4


# ---------------------------------------------------------------- 階段四：規則矩陣彙整與操作點評比

RULE_SPECS = [
    ("frame_median", "R0a 逐幀中位數（v4 基準）"),
    ("consec5", "R0b 連續 ≥5 幀（v4 基準）"),
    ("track_mean_emb", "R1 軌跡平均特徵 vs 樣板"),
    ("qw_norm_drop30", "R2a 品質加權（AdaFace norm，去最差 30%）"),
    ("qw_norm_drop50", "R2b 品質加權（AdaFace norm，去最差 50%）"),
    ("qw_detw_drop30", "R2c 品質加權（偵測分×√臉寬，去最差 30%）"),
    ("qw_detw_drop50", "R2d 品質加權（偵測分×√臉寬，去最差 50%）"),
    ("frac_k01", "R3a 幀比例 ≥ 0.1"),
    ("frac_k02", "R3b 幀比例 ≥ 0.2"),
    ("frac_k03", "R3c 幀比例 ≥ 0.3"),
    ("frac_k04", "R3d 幀比例 ≥ 0.4"),
    ("frac_k05", "R3e 幀比例 ≥ 0.5"),
]


def _dfdc_threshold_for_fpr(neg_values: np.ndarray, target_fpr: float = TARGET_TRACK_FPR) -> float:
    """回傳門檻 tau，使得 mean(neg_values >= tau) 嚴格 <= target_fpr。"""
    s = np.sort(neg_values)
    n = s.size
    max_fp = int(np.floor(target_fpr * n + 1e-12))
    # 允許最多 max_fp 個 >= tau，因此第 (n - max_fp) 個（0-based index: n - 1 - max_fp）必須 < tau
    idx = max(0, n - 1 - max_fp)
    return float(s[idx] + 1e-6)


def _video_hit(run: dict, rule: str, model: str, thr: float) -> bool:
    return any(tr["scores"][rule][model] >= thr for tr in run["primary_tracks"])


def evaluate_all_rules(swap_runs: dict, neg_data: dict, cal: dict, thresholds_base: dict):
    """MODELS_ALL × RULE_SPECS × 三個操作點。軌跡門檻 thr_dfdc1 取三個畫質桶（720p 全部影片、
    480p／360p 壓縮子集）各自「軌跡誤報 <= 1%」門檻中的最大值，因此任一畫質桶誤報皆 <= 1%。
    - dfdc_fpr1: thr_dfdc1（任務定義的主指標），附 FairFace 亞洲臉單臉誤報審計。
    - asian_1:   max(亞洲臉單臉 FAR 1% 門檻, thr_dfdc1)
    - asian_01:  max(亞洲臉單臉 FAR 0.1% 門檻, thr_dfdc1)（對齊 v4）
    """
    asian_audit = cal["_asian_audit_scores"]
    quality_corrs = {}
    for sw in SWAPPERS:
        for qname in QUALITIES:
            cn = [tr["corr_norm_z_cos_z"] for run in swap_runs[(sw, qname)] for tr in run["primary_tracks"]
                  if np.isfinite(tr["corr_norm_z_cos_z"])]
            cd = [tr["corr_detw_cos_z"] for run in swap_runs[(sw, qname)] for tr in run["primary_tracks"]
                  if np.isfinite(tr["corr_detw_cos_z"])]
            quality_corrs[f"{sw}_{qname}"] = {
                "norm_z_vs_cos_z_med": float(np.median(cn)) if cn else None,
                "detw_vs_cos_z_med": float(np.median(cd)) if cd else None,
            }

    all_rows = []
    for model in MODELS_ALL:
        t_base = thresholds_base[model]
        audit_arr = asian_audit[model]
        for rule_id, rule_label in RULE_SPECS:
            negs = {bk: np.array([r["scores"][rule_id][model] for r in neg_data[bk]], dtype=np.float64)
                    for bk in NEG_BUCKETS}
            bucket_thr = {bk: _dfdc_threshold_for_fpr(v) for bk, v in negs.items()}
            thr_dfdc1 = max(bucket_thr.values())
            for op_id, thr in (
                ("dfdc_fpr1", thr_dfdc1),
                ("asian_1", max(float(t_base["asian_1"]), thr_dfdc1)),
                ("asian_01", max(float(t_base["asian_01"]), thr_dfdc1)),
            ):
                clean = neg_data["clean_all"]
                fp_mask = negs["clean_all"] >= thr
                fp_vid = len({clean[i]["video"] for i in np.where(fp_mask)[0]})
                row = {
                    "model": model,
                    "rule": rule_id,
                    "rule_label": rule_label,
                    "op": op_id,
                    "threshold": round(float(thr), 4),
                    "thr_bucket_720": round(bucket_thr["clean_all"], 4),
                    "thr_bucket_480": round(bucket_thr["real_crf28_480"], 4),
                    "thr_bucket_360": round(bucket_thr["real_crf35_360"], 4),
                    "dfdc_track_fpr": float(fp_mask.mean()),
                    "dfdc_track_fp_cnt": int(fp_mask.sum()),
                    "dfdc_video_fpr": fp_vid / neg_data["n_total_videos"],
                    "dfdc_480_track_fpr": float((negs["real_crf28_480"] >= thr).mean()),
                    "dfdc_360_track_fpr": float((negs["real_crf35_360"] >= thr).mean()),
                    "asian_single_face_far": float(np.mean(audit_arr >= thr)),
                }
                for sw in SWAPPERS:
                    for qname in QUALITIES:
                        rlist = swap_runs[(sw, qname)]
                        hits = sum(_video_hit(run, rule_id, model, thr) for run in rlist)
                        row[f"{sw}_{qname}_vid_hits"] = int(hits)
                        row[f"{sw}_{qname}_n"] = len(rlist)
                        row[f"{sw}_{qname}_vid_rate"] = hits / len(rlist)
                        row[f"{sw}_{qname}_sec_fp"] = int(sum(
                            tr["scores"][rule_id][model] >= thr for run in rlist for tr in run["secondary_tracks"]))
                        row[f"{sw}_{qname}_sec_n"] = int(sum(len(run["secondary_tracks"]) for run in rlist))
                all_rows.append(row)

    return all_rows, quality_corrs


def asian_track_far_proxy(neg_clean: list[dict], audit_scores: dict, rows: list[dict]) -> dict:
    """粗估（非實測）：沒有亞洲臉影片，改假設「亞洲非主人軌跡的逐幀中位分數」服從 FairFace 單臉分布，
    而軌跡規則分數相對中位數的偏移量與 DFDC 非主人軌跡相同，據此換算各規則在其門檻下的軌跡誤報。"""
    out = {}
    for r in rows:
        m, rule, thr = r["model"], r["rule"], r["threshold"]
        a = np.sort(audit_scores[m])
        off = np.array([t["scores"][rule][m] - t["scores"]["frame_median"][m] for t in neg_clean], dtype=np.float64)
        far = 1.0 - np.searchsorted(a, thr - off, side="left") / a.size
        out[f"{r['op']}|{m}|{rule}"] = float(far.mean())
    return out


def leave_one_target_out(swap_runs: dict, rule_rows: list[dict], op_id: str) -> dict:
    """組合挑選的樂觀偏差檢查：每次拿掉 1 支目標影片，只用其餘 8 支（B 換臉器 360→480→720）挑組合，
    再用挑到的組合評估被拿掉那支。回傳三畫質彙總認出率與被挑中的組合次數。"""
    cands = [r for r in rule_rows if r["op"] == op_id]
    videos = [v for v, _, _ in DEFAULT_VIDEOS]
    hits = {q: 0 for q in QUALITIES}
    total = {q: 0 for q in QUALITIES}
    picked = Counter()
    order = ("crf35_360", "crf28_480", "clean_720")
    for held in videos:
        def key(r):
            vals = [sum(_video_hit(run, r["rule"], r["model"], r["threshold"])
                        for run in swap_runs[("B", q)] if run["video"] != held) for q in order]
            return (*vals, -r["dfdc_360_track_fpr"], -r["asian_single_face_far"])
        top = max(cands, key=key)
        picked[f"{top['model']} × {top['rule']}"] += 1
        for q in QUALITIES:
            sub = [run for run in swap_runs[("B", q)] if run["video"] == held]
            hits[q] += sum(_video_hit(run, top["rule"], top["model"], top["threshold"]) for run in sub)
            total[q] += len(sub)
    return {"rates": {q: hits[q] / total[q] for q in QUALITIES}, "hits": hits, "n": total, "picked": dict(picked)}


# ---------------------------------------------------------------- 速度與 Jetson 可行性實測

def benchmark_latency(app, rec_z: RecognizerZ, det_path: Path, rec_x_path: Path):
    """在固定合成輸入上實測 det_10g / w600k_r50 (X) / AdaFace IR-101 (Z) 單幀與小批次耗時（毫秒）。"""
    log("=== 階段五：實測各模型推論耗時（Mac 實測）與整理 Jetson 可行性參數 ===")
    dummy_frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    dummy_crop = np.full((112, 112, 3), 128, dtype=np.uint8)
    rec_x = app.models["recognition"]

    def time_fn(fn, warmup=15, iters=60):
        for _ in range(warmup):
            fn()
        if rec_z.device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if rec_z.device.type == "mps":
            torch.mps.synchronize()
        return (time.perf_counter() - t0) / iters * 1000.0

    det640_ms = time_fn(lambda: app.det_model.detect(dummy_frame, input_size=(640, 640), det_thresh=0.5), warmup=10, iters=40)
    det320_ms = time_fn(lambda: app.det_model.detect(dummy_frame, input_size=(320, 320), det_thresh=0.5), warmup=10, iters=40)
    x_b1_ms = time_fn(lambda: rec_x.get_feat(dummy_crop), warmup=15, iters=100)

    z_ort_ms = time_fn(lambda: rec_z.embed_crops([dummy_crop]), warmup=15, iters=100)
    # PyTorch（MPS FP32）batch=1 與 batch=16 對照
    z_in_1 = torch.zeros((1, 3, 112, 112), dtype=torch.float32, device=rec_z.device)
    z_in_16 = torch.zeros((16, 3, 112, 112), dtype=torch.float32, device=rec_z.device)
    with torch.no_grad():
        z_b1_ms = time_fn(lambda: rec_z.model(z_in_1), warmup=15, iters=60)
        z_b16_ms = time_fn(lambda: rec_z.model(z_in_16), warmup=10, iters=30) / 16.0

    # Z FP16 on MPS (測試不改原模型，另建半精度副本)
    z_fp16_b1_ms = None
    z_fp16_b16_ms = None
    if rec_z.device.type == "mps":
        try:
            m16 = AdaFaceIR101Net().eval().to(device=rec_z.device, dtype=torch.float16)
            m16.load_state_dict({k: v.to(torch.float16) for k, v in rec_z.model.state_dict().items()}, strict=True)
            t1 = torch.zeros((1, 3, 112, 112), dtype=torch.float16, device=rec_z.device)
            t16 = torch.zeros((16, 3, 112, 112), dtype=torch.float16, device=rec_z.device)
            with torch.no_grad():
                z_fp16_b1_ms = time_fn(lambda: m16(t1), warmup=15, iters=60)
                z_fp16_b16_ms = time_fn(lambda: m16(t16), warmup=10, iters=30) / 16.0
            del m16, t1, t16
        except Exception as e:
            log(f"  MPS FP16 測試略過：{e}")

    res = {
        "det_10g": {
            "size_mib": round(det_path.stat().st_size / (1024 * 1024), 1),
            "gflops_640": 10.0,
            "mac_ms_640": round(det640_ms, 2),
            "mac_ms_320": round(det320_ms, 2),
        },
        "rec_x_w600k_r50": {
            "size_mib": round(rec_x_path.stat().st_size / (1024 * 1024), 1),
            "params_m": 43.6,
            "gflops": 6.3,
            "mac_ms_b1": round(x_b1_ms, 2),
        },
        "rec_z_adaface_ir101": {
            "size_mib": round(rec_z.size_bytes / (1024 * 1024), 1),
            "size_fp16_mib": round(rec_z.size_bytes / (2 * 1024 * 1024), 1),
            "params_m": round(rec_z.n_params / 1e6, 2),
            "gflops": 12.1,
            "mac_device": str(rec_z.device),
            "runtime": rec_z.runtime,
            "mac_ms_b1": round(z_ort_ms, 2),
            "mac_ms_fp32_b1": round(z_b1_ms, 2),
            "mac_ms_fp32_b16_per_face": round(z_b16_ms, 2),
            "mac_ms_fp16_b1": round(z_fp16_b1_ms, 2) if z_fp16_b1_ms is not None else None,
            "mac_ms_fp16_b16_per_face": round(z_fp16_b16_ms, 2) if z_fp16_b16_ms is not None else None,
        },
    }
    log(f"Mac 實測每幀耗時：det640={det640_ms:.1f}ms | det320={det320_ms:.1f}ms | "
        f"X={x_b1_ms:.2f}ms | Z(ORT)={z_ort_ms:.2f}ms | Z(torch FP32 b1/b16)={z_b1_ms:.2f}/{z_b16_ms:.2f}ms | "
        f"Z(FP16 b1/b16)={z_fp16_b1_ms}/{z_fp16_b16_ms}")
    return res


# ---------------------------------------------------------------- 繪圖（純統計數字，絕無影像）

def plot_z_calibration(path: Path, cal: dict):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    ax = axes[0]
    series = [
        ("lfw_only", BLUE, "-", "只有 LFW"),
        ("asian_only", ORANGE, "-", "只有亞洲臉（FairFace）"),
        ("combined", PLUM, "--", "合併（LFW＋亞洲臉）"),
    ]
    min_far = min(1.0 / cal["_n_faces_for_plot_z"][k] for k, _, _, _ in series)
    grid = np.logspace(np.log10(min_far), 0, 350)
    for key, color, ls, label in series:
        kept = cal["_kept_for_plot_z"][key]["template"]
        n_imp = cal["_n_faces_for_plot_z"][key]
        valid = grid >= (1.0 / n_imp)
        g_sub = grid[valid]
        curves = []
        for gen, imp in kept:
            idx = np.minimum(np.floor(g_sub * imp.size + 1e-9).astype(int), imp.size - 1)
            thr = imp[imp.size - 1 - idx]
            curves.append((gen[None, :] > thr[:, None]).mean(1))
        c = np.array(curves)
        auc_m = cal["groups_all_faces_z"][key]["template"]["auc"]["mean"]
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
    ax.set_title("① 辨識器 Z（AdaFace IR-101 WebFace12M）20 次切分 ROC")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.9)

    ax2 = axes[1]
    edges = np.linspace(-0.25, 0.95, 121)
    gen_pool = np.concatenate([g for g, _ in cal["_kept_for_plot_z"]["asian_only"]["template"]])
    lfw_pool = np.concatenate([i for _, i in cal["_kept_for_plot_z"]["lfw_only"]["template"]])
    ff_pool = np.concatenate([i for _, i in cal["_kept_for_plot_z"]["asian_only"]["template"]])
    density(ax2, lfw_pool, edges, BLUE, f"LFW 非本人（中位數 {np.median(lfw_pool):.3f}）", ls="--")
    density(ax2, ff_pool, edges, ORANGE, f"FairFace 亞洲臉（中位數 {np.median(ff_pool):.3f}）")
    density(ax2, gen_pool, edges, AQUA, f"本人跨場合查詢（中位數 {np.median(gen_pool):.3f}）")
    ymax = ax2.get_ylim()[1] * 1.18
    ax2.set_ylim(0, ymax)
    tz = cal["thresholds_z"]
    for val, lbl, yfrac in (
        (tz["lfw_01"], f"LFW 0.1%\n{tz['lfw_01']:.3f}", 0.96),
        (tz["asian_1"], f"亞洲 1%\n{tz['asian_1']:.3f}", 0.80),
        (tz["asian_01"], f"亞洲 0.1%\n{tz['asian_01']:.3f}", 0.64),
        (tz["asian_001"], f"亞洲 0.01%\n{tz['asian_001']:.3f}", 0.48),
    ):
        ax2.axvline(val, color=INK, lw=0.95, ls=":")
        ax2.text(val + 0.008, ymax * yfrac, lbl, fontsize=7.6, color=INK, va="top",
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="#ffffff", edgecolor="none", alpha=0.84))
    ax2.set_xlim(-0.22, 0.95)
    ax2.set_xlabel("AdaFace IR-101 cosine 相似度")
    ax2.set_ylabel("機率密度")
    ax2.set_title("② 辨識器 Z 分數分布與校準門檻（20 次切分樣板平均）")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.88)

    fig.tight_layout()
    save(fig, path)


def plot_voting_rules_b(path: Path, rule_rows: list[dict]):
    """比較換臉器 B 在 CRF35+360p 與 CRF28+480p 下，各辨識器 × 投票規則之影片認出率（Op3 亞洲 0.1% 與 Op2 亞洲 1%）。"""
    setup()
    fig, axes = plt.subplots(3, 1, figsize=(11.6, 12.6), sharey=True)
    key_rules = [
        ("frame_median", "逐幀中位數\n(v4 基線)"),
        ("consec5", "連續 ≥5 幀\n(v4 基線)"),
        ("track_mean_emb", "軌跡平均\n特徵"),
        ("qw_norm_drop30", "品質加權\n(AdaFace norm)"),
        ("qw_detw_drop30", "品質加權\n(偵測×√臉寬)"),
        ("frac_k01", "幀比例\n≥ 0.1"),
        ("frac_k02", "幀比例\n≥ 0.2"),
    ]
    colors = {"X": BLUE, "Z": ORANGE, "XZ_mean": AQUA, "XZ_max": PLUM}
    lookup = {(r["model"], r["rule"], r["op"]): r for r in rule_rows}

    for ax, (op_id, op_title) in zip(axes, (
        ("dfdc_fpr1", "① D：只控 DFDC 軌跡誤報 ≤1%"),
        ("asian_1", "② A1：D＋亞洲臉單幀 FAR 1% 下限"),
        ("asian_01", "③ A01：D＋亞洲臉單幀 FAR 0.1% 下限（同 v4）"),
    )):
        ax.set_ylabel("影片認出率（%）")
        x = np.arange(len(key_rules))
        w = 0.19
        for mi, m in enumerate(MODELS_ALL):
            vals = [lookup[(m, rid, op_id)]["B_crf35_360_vid_rate"] * 100.0 for rid, _ in key_rules]
            bars = ax.bar(x + (mi - 1.5) * w, vals, width=w, color=colors[m], alpha=0.88, label=MODEL_LABELS[m])
            for bar, v in zip(bars, vals):
                if v >= 5:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}",
                            ha="center", va="bottom", fontsize=7.0, color=INK)
        ax.axhline(V4_BXX_BASELINE["crf35_360"]["med"] * 100, color=MUTED, ls="--", lw=1.0,
                   label="v4 B×X 360p 中位數 (8.3%)")
        ax.axhline(V4_BXX_BASELINE["crf35_360"]["consec5"] * 100, color=INK, ls=":", lw=1.0,
                   label="v4 B×X 360p 連5幀 (33.3%)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in key_rules], fontsize=8.4)
        ax.set_ylim(0, 132)
        ax.set_title(op_title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.9)

    fig.suptitle("換臉器 B（blendswap_256）在強壓縮 CRF 35＋360p 下：模型 × 軌跡投票規則比較", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save(fig, path)


def plot_frac_k_and_quality(path: Path, rule_rows: list[dict], best_combo: dict):
    """左圖：k 掃描（0.1–0.5）在 CRF35+360p 下的影片認出率；右圖：最佳組合與基線跨三畫質曲線。"""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    lookup = {(r["model"], r["rule"], r["op"]): r for r in rule_rows}
    colors = {"X": BLUE, "Z": ORANGE, "XZ_mean": AQUA, "XZ_max": PLUM}

    # 左圖：k 掃描（Op3 亞洲 0.1% 與 Op2 亞洲 1%）
    ax = axes[0]
    ks = list(K_SWEEP)
    for m in MODELS_ALL:
        y01 = [lookup[(m, f"frac_k{int(round(k*10)):02d}", "asian_01")]["B_crf35_360_vid_rate"] * 100 for k in ks]
        y1 = [lookup[(m, f"frac_k{int(round(k*10)):02d}", "asian_1")]["B_crf35_360_vid_rate"] * 100 for k in ks]
        ax.plot(ks, y01, color=colors[m], marker="o", lw=2.0, ls="-", label=f"{MODEL_LABELS[m]}（亞洲 0.1%）")
        ax.plot(ks, y1, color=colors[m], marker="s", lw=1.4, ls="--", alpha=0.65, label=f"{MODEL_LABELS[m]}（亞洲 1%）")
    ax.set_xticks(ks)
    ax.set_ylim(-2, 105)
    ax.set_xlabel("幀比例門檻 k（軌跡內超過逐幀門檻之比例 ≥ k）")
    ax.set_ylabel("換臉器 B（CRF 35＋360p）影片認出率（%）")
    ax.set_title("① 幀比例規則 k 掃描（0.1–0.5，實線=亞洲 0.1%／虛線=亞洲 1%）")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.9)

    # 右圖：跨三種畫質比較（720p -> CRF28+480p -> CRF35+360p）
    ax2 = axes[1]
    qx = np.arange(len(QUALITIES))
    series_q = [
        ("v4 基準：X 逐幀中位數（亞洲 0.1%）", ("X", "frame_median", "asian_01"), MUTED, "--", "o"),
        ("v4 基準：X 連 5 幀（亞洲 0.1%）", ("X", "consec5", "asian_01"), BLUE, ":", "^"),
        ("Z 軌跡平均特徵（亞洲 0.1%）", ("Z", "track_mean_emb", "asian_01"), ORANGE, "-", "s"),
        (f"最佳（亞洲 0.1%）：{best_combo['asian_01']['short_label']}",
         (best_combo["asian_01"]["model"], best_combo["asian_01"]["rule"], "asian_01"), AQUA, "-", "D"),
        (f"最佳（亞洲 1%）：{best_combo['asian_1']['short_label']}",
         (best_combo["asian_1"]["model"], best_combo["asian_1"]["rule"], "asian_1"), PLUM, "-", "P"),
    ]
    for lbl, key, col, ls, mk in series_q:
        r = lookup[key]
        ys = [r[f"B_{q}_vid_rate"] * 100 for q in QUALITIES]
        ax2.plot(qx, ys, color=col, ls=ls, marker=mk, lw=2.2, ms=6.5, label=lbl)
        for xi, yv in zip(qx, ys):
            ax2.annotate(f"{yv:.1f}%", (xi, yv), textcoords="offset points", xytext=(0, 6),
                         ha="center", fontsize=7.5, color=col)
    ax2.set_xticks(qx)
    ax2.set_xticklabels([QUALITY_LABELS[q] for q in QUALITIES], fontsize=8.8)
    ax2.set_ylim(-2, 110)
    ax2.set_ylabel("換臉器 B 影片層級認出率（%，36 組）")
    ax2.set_title("② 三畫質曲線（換臉器 B，DFDC 軌跡誤報皆 ≤1%）")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.92)

    fig.tight_layout()
    save(fig, path)


def plot_per_video_v5(path: Path, per_video_rows: list[dict], best01_label: str, best1_label: str):
    """各目標影片（9 支：A 群 6 + B 群 3）在 CRF 35+360p 下：v4 B×X 基準 vs v5 最佳組合認出率。"""
    setup()
    fig, ax = plt.subplots(figsize=(12.4, 4.9))
    x = np.arange(len(per_video_rows))
    w = 0.25
    v4_med = [r["B_360_v4_X_med"] * 100 for r in per_video_rows]
    b01 = [r["B_360_best_asian01"] * 100 for r in per_video_rows]
    b1 = [r["B_360_best_asian1"] * 100 for r in per_video_rows]

    ax.bar(x - w, v4_med, width=w, color=MUTED, alpha=0.85, label="v4 基線：X 逐幀中位數（亞洲 0.1%）")
    ax.bar(x, b01, width=w, color=AQUA, alpha=0.9, label=f"v5 最佳（亞洲 0.1%）：{best01_label}")
    ax.bar(x + w, b1, width=w, color=PLUM, alpha=0.9, label=f"v5 最佳（亞洲 1%）：{best1_label}")

    ax.axvline(5.5, color=INK, ls="--", lw=1.0, alpha=0.6)
    ax.text(2.5, 103, "A 群（單人 6 支）", ha="center", fontsize=9.0, color=INK)
    ax.text(7.0, 103, "B 群（雙人 3 支）", ha="center", fontsize=9.0, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['video'].replace('.mp4', '')}\n({r['group']}群/{r['face_w_720_med']:.0f}px)"
                        for r in per_video_rows], fontsize=8.0)
    ax.set_ylim(0, 138)
    ax.set_ylabel("CRF 35＋360p 影片認出率（%，每片 4 張來源照）")
    ax.set_title("換臉器 B（CRF 35＋360p）各目標影片拆解：v4 基線 vs v5 最佳軌跡投票組合")
    ax.grid(axis="y", alpha=0.25)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(loc="upper center", ncol=3, fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.92)
    fig.tight_layout()
    save(fig, path)


# ---------------------------------------------------------------- 報告產生（結論先寫 ≤5 行，末列待主人決定）

def pick_best_combos(rule_rows: list[dict]):
    """每個操作點選出 B 換臉器在 CRF35+360p 下認出支數最多的組合（三個畫質桶軌跡誤報皆 <=1% 為前提）；
    平手時依序比 480p、720p、360p 誤報較低、亞洲臉單臉誤報較低。n_ties_360 記錄 360p 同支數的組合數。"""
    best = {}
    for op_id in OPS:
        cands = [r for r in rule_rows if r["op"] == op_id
                 and max(r["dfdc_track_fpr"], r["dfdc_480_track_fpr"], r["dfdc_360_track_fpr"]) <= TARGET_TRACK_FPR + 1e-9]
        cands.sort(key=lambda r: (
            r["B_crf35_360_vid_hits"],
            r["B_crf28_480_vid_hits"],
            r["B_clean_720_vid_hits"],
            -round(r["dfdc_360_track_fpr"], 6),
            -round(r["asian_single_face_far"], 6),
            1 if r["rule"] == "track_mean_emb" else 0,
            1 if r["model"] == "Z" else 0,
        ), reverse=True)
        top = dict(cands[0])
        top["n_ties_360"] = sum(c["B_crf35_360_vid_hits"] == top["B_crf35_360_vid_hits"] for c in cands)
        top["short_label"] = f"{top['model']} × {top['rule']}"
        best[op_id] = top
    return best


def write_report_v5(out_dir: Path, summary: dict, rule_rows: list[dict], per_video_rows: list[dict]):
    md_path = out_dir / "swap_eval_v5.md"
    meta = summary["meta"]
    cal = summary["calibration_Z"]
    tz = cal["thresholds_z"]
    tf = cal["thresholds_fusion"]
    tb = summary["thresholds_base"]
    best = summary["best_combos"]
    loto = summary["leave_one_target_out"]
    lat = summary["latency_benchmark"]
    neg = summary["dfdc_negative_summary"]
    san = summary["lfw_sanity_check"]
    clean = summary["cleanup"]
    lookup = {(r["model"], r["rule"], r["op"]): r for r in rule_rows}
    fr = {(r["swapper"], r["quality"], r["model"], r["op"]): r["frame_rate"] for r in summary["frame_rates"]}
    ga = cal["groups_all_faces_z"]
    qs = QUALITIES

    def rates(r, sw="B"):
        return "／".join(fmt_pct(r[f"{sw}_{q}_vid_rate"]) for q in qs)

    def counts(r, sw="B"):
        return "／".join(f"{r[f'{sw}_{q}_vid_hits']}" for q in qs) + f"（各 {r[f'{sw}_clean_720_n']} 支）"

    def fprs(r):
        return f"{fmt_pct(r['dfdc_track_fpr'])}／{fmt_pct(r['dfdc_480_track_fpr'])}／{fmt_pct(r['dfdc_360_track_fpr'])}"

    def name(r):
        return f"`{r['model']} × {r['rule']}`（{MODEL_LABELS[r['model']]}／{dict(RULE_SPECS)[r['rule']]}）"

    bd, b1, b01 = best["dfdc_fpr1"], best["asian_1"], best["asian_01"]
    base_med = lookup[("X", "frame_median", "asian_01")]
    base_c5 = lookup[("X", "consec5", "asian_01")]
    pp = lambda r, base: (r["B_crf35_360_vid_rate"] - base) * 100  # noqa: E731
    v4_med = V4_BXX_BASELINE["crf35_360"]["med"]
    v4_c5 = V4_BXX_BASELINE["crf35_360"]["consec5"]

    L = [
        "# 本人照片辨識基準（第五版）：AdaFace＋整段軌跡投票（草稿）",
        "",
        f"產出時間：{meta['timestamp']}。課堂、非商業研究用途。由 `scripts/self_eval/run_swap_eval_v5.py` 產生；"
        "報告與圖表只含統計數字，**不含臉部影像、裁切、特徵向量或本人照片原檔名**。",
        "",
        "## 結論",
        "",
    ]
    proxy = summary["asian_track_far_proxy"]

    def prox(r):
        return fmt_pct(proxy[f"{r['op']}|{r['model']}|{r['rule']}"])

    def n360(r):
        return f"{r['B_crf35_360_vid_hits']}/{r['B_crf35_360_n']}"

    z_x360 = (fr[("B", "crf35_360", "Z", "asian_01")], fr[("B", "crf35_360", "X", "asian_01")])
    z_x720 = (fr[("B", "clean_720", "Z", "asian_01")], fr[("B", "clean_720", "X", "asian_01")])
    z_best01 = max((r for r in rule_rows if r["op"] == "asian_01" and r["model"] == "Z"),
                   key=lambda r: (r["B_crf35_360_vid_hits"], r["B_crf28_480_vid_hits"], r["B_clean_720_vid_hits"]))
    fus = lookup[("XZ_max", "frac_k01", "asian_01")]
    never = [r["video"] for r in per_video_rows if max(r["B_360_best_dfdc"], r["B_360_best_asian1"], r["B_360_best_asian01"]) == 0]
    L += [
        f"1. **建議組合 `{b01['model']} × {b01['rule']}`（亞洲臉 0.1% 門檻 {b01['threshold']:.3f}，同 v4）**：B 換臉 720p／480p／360p 認出 **{rates(b01)}**，DFDC 軌跡誤報 {fprs(b01)}；360p 由 v4 的 {fmt_pct(v4_med)}（中位數）／{fmt_pct(v4_c5)}（連5幀）升到 {fmt_pct(b01['B_crf35_360_vid_rate'])}（**{pp(b01, v4_med):+.1f}／{pp(b01, v4_c5):+.1f}** 點），不用加模型。",
        f"2. 照任務指標只控 DFDC 軌跡誤報 ≤1%：最佳 `{bd['model']} × {bd['rule']}`，**{rates(bd)}**（軌跡誤報 {fprs(bd)}），但門檻 {bd['threshold']:.3f} 在亞洲臉單臉誤報 **{fmt_pct(bd['asian_single_face_far'])}**，**不可部署**。",
        f"3. **360p 卡在 {n360(bd)}**（{fmt_pct(bd['B_crf35_360_vid_rate'])}）：放寬到 D 或亞洲臉 1%（`{b1['model']} × {b1['rule']}`：{rates(b1)}）也一樣；{len(never)} 支目標（B 群雙人片與最小臉）全認不出，換臉後特徵與本人接近零相關，投票救不回。",
        f"4. **AdaFace 沒有改善耐壓縮**：亞洲臉 0.1% 逐幀認出率 Z／X 在 720p {fmt_pct(z_x720[0])}／{fmt_pct(z_x720[1])}、360p {fmt_pct(z_x360[0])}／{fmt_pct(z_x360[1])}；Z 最佳規則 360p 僅 {fmt_pct(z_best01['B_crf35_360_vid_rate'])}。提升主要來自整段投票。",
        f"5. 限制：誤報只來自 DFDC 2 位演員（偏樂觀）；亞洲臉軌跡誤報只有粗估（建議組合約 {prox(b01)}，非實測）；組合在同批 36 支換臉片上挑選（留一目標估計 360p {fmt_pct(loto['asian_01']['rates']['crf35_360'])}）。",
    ]
    L += [
        "",
        "## 一、辨識器 Z（AdaFace）來源、授權、雜湊與門檻",
        "",
        "| 項目 | 內容 |",
        "|---|---|",
        "| 模型 | AdaFace IR-101，WebFace12M（CVLface 轉出之 PyTorch 權重），112×112 五點對齊、**RGB**、`(x/255−0.5)/0.5`；輸出 512 維，特徵範數可當品質分數 |",
        f"| 下載網址 | `{ADAFACE_SOURCE_URL}`（HF revision `{ADAFACE_HF_REVISION}`） |",
        f"| 上游 | {ADAFACE_UPSTREAM_REPO} |",
        f"| 授權 | {ADAFACE_LICENSE} |",
        f"| sha256 | `{meta['rec_z_sha256']}`（與 Hugging Face LFS 記錄的 oid 一致） |",
        f"| 檔案大小／參數量 | {lat['rec_z_adaface_ir101']['size_mib']:.1f} MiB／{lat['rec_z_adaface_ir101']['params_m']:.1f}M |",
        "| 載入方式 | `torch.load(weights_only=True)`，網路結構寫在腳本內（`strict=True` 載入），不執行模型庫附帶的 Python |",
        f"| 推論 | 由上述 .pt 匯出 ONNX，{lat['rec_z_adaface_ir101']['runtime']}；與 PyTorch CPU 輸出最小 cosine {meta['rec_z_parity_min_cos']:.6f}（16 個隨機輸入） |",
        "",
        f"前處理健全性檢查（LFW 中央臉，同人 {san['n_genuine']:,} 對、異人 {san['n_impostor']:,} 對）：TAR@FAR=0.1% "
        f"X **{fmt_pct(san['X']['tar_at_far_0.1pct'])}**、Z **{fmt_pct(san['Z']['tar_at_far_0.1pct'])}**（這是自建配對，不是官方 LFW 協定）。",
        "",
        f"其他模型沿用 v4：換臉器 A `inswapper_128`（sha256 `{meta['inswapper_sha256']}`）、換臉器 B `blendswap_256`（`{meta['blendswap_sha256']}`，CC BY-NC-SA 4.0）、"
        f"辨識器 X `w600k_r50`（`{meta['rec_x_sha256']}`）、偵測器 `det_10g`（`{meta['det_sha256']}`）；X／偵測器／inswapper 為 InsightFace 非商業研究授權。",
        "",
        "### 1.1 Z 的校準（與 v1／v2／v4 相同的 20 次切分，已核對 `splits.csv`）",
        "",
        f"非本人樣本：LFW {cal['lfw_n_images']:,} 張／{cal['lfw_n_faces']:,} 臉；FairFace 亞洲臉 {cal['fairface_n_images']:,} 張／{cal['fairface_n_faces']:,} 臉；合併 {cal['combined_n_faces']:,} 臉。樣板＝6 張參考平均。",
        "",
        "| 20 次平均（最小–最大） | 只有 LFW | 亞洲臉（FairFace） | 合併 |",
        "|---|---|---|---|",
    ]
    keys = ("lfw_only", "asian_only", "combined")

    def trow(label, fn):
        L.append(f"| {label} | " + " | ".join(fn(ga[k]) for k in keys) + " |")

    trow("AUC", lambda g: fmt_rng(g["template"]["auc"], "{:.5f}"))
    trow("EER", lambda g: fmt_pct_rng(g["template"]["eer"]))
    for far, lbl in (("0.01", "1%"), ("0.001", "0.1%"), ("0.0001", "0.01%")):
        trow(f"TAR@FAR={lbl}", lambda g, far=far: fmt_pct_rng(g["template"][f"tar@{far}"]))
        trow("　門檻（cosine）", lambda g, far=far: "**" + fmt_rng(g["template"][f"thr@{far}"]) + "**")
    trow("本人最低分", lambda g: fmt_rng(g["template"]["min_genuine"], "{:.4f}"))
    trow("非本人最高分", lambda g: fmt_rng(g["template"]["max_impostor"], "{:.4f}"))
    trow("平均間距（最差）", lambda g: f"{g['gaps']['template']['mean_margin']:+.4f}（{g['gaps']['template']['min_margin']:+.4f}）")
    trow("完全無重疊切分數", lambda g: f"{g['separable_template']}/20")

    L += [
        "",
        f"- 把 Z 的 LFW FAR 0.1% 門檻（{tz['lfw_01']:.3f}）直接套到亞洲臉，實際 FAR 為 **{cal['cross_far_lfw01_on_asian_z']['mean'] * 100:.2f}%**"
        f"（目標的 {cal['cross_far_lfw01_on_asian_z']['mean'] / 0.001:.1f} 倍）。",
        f"- 單張參考（亞洲臉）：TAR@0.1% {fmt_pct(ga['asian_only']['single']['tar@0.001']['mean'])}（門檻 {ga['asian_only']['single']['thr@0.001']['mean']:.3f}）。",
        "",
        "### 1.2 單幀門檻對照（FairFace 亞洲臉）",
        "",
        f"融合前先用亞洲臉非本人分布標準化：X 平均 {cal['std_params_asian']['X']['mean']:.4f}／標準差 {cal['std_params_asian']['X']['std']:.4f}；"
        f"Z 平均 {cal['std_params_asian']['Z']['mean']:.4f}／標準差 {cal['std_params_asian']['Z']['std']:.4f}。`XZ_mean`＝兩個 z 分數平均，`XZ_max`＝取大。",
        "",
        "| 辨識器 | 分數 | FAR 1% | FAR 0.1% | FAR 0.01% | TAR@0.1% |",
        "|---|---|---|---|---|---|",
        f"| X | cosine | {tb['X']['asian_1']:.3f} | {tb['X']['asian_01']:.3f} | {cal['thresholds_x_recheck']['asian_001']:.3f} | 100.0%（v2） |",
        f"| Z | cosine | {tz['asian_1']:.3f} | {tz['asian_01']:.3f} | {tz['asian_001']:.3f} | {fmt_pct(ga['asian_only']['template']['tar@0.001']['mean'])} |",
        f"| XZ_mean | z | {tf['XZ_mean']['asian_1']:.3f} | {tf['XZ_mean']['asian_01']:.3f} | {tf['XZ_mean']['asian_001']:.3f} | {fmt_pct(cal['fusion_calibration']['XZ_mean']['asian_only']['tar@0.001']['mean'])} |",
        f"| XZ_max | z | {tf['XZ_max']['asian_1']:.3f} | {tf['XZ_max']['asian_01']:.3f} | {tf['XZ_max']['asian_001']:.3f} | {fmt_pct(cal['fusion_calibration']['XZ_max']['asian_only']['tar@0.001']['mean'])} |",
        "",
        f"本次重算 X 的亞洲臉門檻為 {cal['thresholds_x_recheck']['asian_1']:.3f}／{cal['thresholds_x_recheck']['asian_01']:.3f}／{cal['thresholds_x_recheck']['asian_001']:.3f}；"
        "表中 X 沿用 v2／v4 的取整值（0.199／0.260）以便直接對照。",
        "",
        "![Z 校準 ROC 與分數分布](fig_v5_z_calibration.png)",
        "",
        "## 二、方法：軌跡、規則、非主人誤報",
        "",
        f"- 軌跡：5 fps、SCRFD `det_10g`，只用框位置／IoU 串接（不看辨識特徵），保留長度 ≥ {MIN_TRACK_LEN} 幀者。影片層級「認出」＝主角臉任一軌跡過門檻。",
        "- 規則：逐幀中位數、連續 ≥5 幀（兩者為 v4 基準的軌跡版）、軌跡平均特徵、品質加權平均（品質＝AdaFace 範數或偵測分數×√臉寬，先丟最差 30%／50% 再按品質加權）、"
        "幀比例 ≥ k（等價於軌跡內第 ⌈k·L⌉ 高的逐幀分數）。每條規則都化成一個軌跡分數，各自定門檻。",
        f"- 非主人軌跡：720p 用 DFDC part_00 全部 {neg['n_real_videos']} 支 REAL＋{neg['n_fake_videos']} 支 FAKE（皆未換到主人），共 {neg['n_clean_tracks']} 條軌跡；"
        f"CRF28+480p／CRF35+360p 用其中 {neg['n_deg_videos']} 支（全部 REAL＋{neg['n_deg_fake_videos']} 支抽樣 FAKE），各 {neg['n_480_tracks']}／{neg['n_360_tracks']} 條。",
        "- 軌跡門檻：三個畫質桶各自求「軌跡誤報 ≤1%」門檻，**取最大值**，所以任一畫質的 DFDC 軌跡誤報都 ≤1%。",
        "- 三個操作點：**D**＝只用上述 DFDC 軌跡門檻（任務指定指標）；**A1**＝再要求不低於亞洲臉單幀 FAR 1% 門檻；**A01**＝不低於亞洲臉 FAR 0.1% 門檻（同 v4）。",
        "- **DFDC 偏樂觀**：part_00 的 86 支 REAL 依 v1 臉部評估分群只有 **2 位演員**（主角臉 81／5 支），FAKE 也多由這些片衍生，族裔與場景都很窄。"
        "軌跡數雖多，獨立身分極少，**軌跡層級誤報估計偏樂觀**；因此另用 FairFace 亞洲臉反查「同一門檻套在單張臉」的誤報。"
        "該反查是單張臉層級，不能直接當成亞洲臉的軌跡誤報（尤其幀比例小的規則，軌跡誤報可能高於單幀）。",
        "",
        "## 三、結果",
        "",
        "### 3.1 各操作點最佳組合（換臉器 B；認出率順序 720p／480p／360p）",
        "",
        "| 操作點 | 組合 | 門檻 | B 認出率 | B 認出支數 | DFDC 軌跡誤報（720／480／360） | DFDC 影片誤報 720 | 亞洲臉單臉誤報 | A 認出率 | 同 360p 支數的組合數 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for op in OPS:
        r = best[op]
        L.append(f"| {OP_LABELS[op]} | `{r['model']} × {r['rule']}` | {r['threshold']:.3f} | **{rates(r)}** | {counts(r)} | {fprs(r)} | "
                 f"{fmt_pct(r['dfdc_video_fpr'])} | {fmt_pct(r['asian_single_face_far'])} | {rates(r, 'A')} | {r['n_ties_360']} |")
    L += [
        f"| 對照：v4 基準（本次重跑）X 逐幀中位數 | `X × frame_median` | {base_med['threshold']:.3f} | {rates(base_med)} | {counts(base_med)} | {fprs(base_med)} | {fmt_pct(base_med['dfdc_video_fpr'])} | {fmt_pct(base_med['asian_single_face_far'])} | {rates(base_med, 'A')} | — |",
        f"| 對照：v4 基準（本次重跑）X 連 5 幀 | `X × consec5` | {base_c5['threshold']:.3f} | {rates(base_c5)} | {counts(base_c5)} | {fprs(base_c5)} | {fmt_pct(base_c5['dfdc_video_fpr'])} | {fmt_pct(base_c5['asian_single_face_far'])} | {rates(base_c5, 'A')} | — |",
        "",
        f"v4 原報告 `B×X`：720p 中位數 {fmt_pct(V4_BXX_BASELINE['clean_720']['med'])}／連5幀 {fmt_pct(V4_BXX_BASELINE['clean_720']['consec5'])}；360p 中位數 {fmt_pct(v4_med)}／連5幀 {fmt_pct(v4_c5)}。",
        "",
        "相對 v4 `B×X` 360p 的提升（百分點，對中位數規則／對連5幀規則）：",
        "",
    ]
    for op in OPS:
        r = best[op]
        L.append(f"- {OP_LABELS[op]}：**{pp(r, v4_med):+.1f}／{pp(r, v4_c5):+.1f}**")
    L += [
        "",
        "### 3.2 主要發現與取捨",
        "",
        "| 組合（皆為亞洲臉 0.1% 下限） | B 720／480／360 | DFDC 軌跡誤報 | 亞洲臉單臉誤報 | 亞洲臉軌跡誤報粗估 | 額外成本 |",
        "|---|---|---|---|---|---|",
        *[f"| `{r['model']} × {r['rule']}` | {rates(r)} | {fprs(r)} | {fmt_pct(r['asian_single_face_far'])} | {prox(r)} | {cost} |"
          for r, cost in ((base_med, "v4 基準"), (base_c5, "v4 基準"), (lookup[("X", "track_mean_emb", "asian_01")], "無"),
                          (lookup[("X", "frac_k01", "asian_01")], "無"), (lookup[("Z", "frac_k01", "asian_01")], "換成 Z"),
                          (fus, "多跑 Z"))],
        "",
        f"- 同一個 X、同一個門檻，只把規則從逐幀中位數換成幀比例 ≥0.1 或軌跡平均特徵，360p 就從 {fmt_pct(base_med['B_crf35_360_vid_rate'])} 升到 {fmt_pct(lookup[('X', 'frac_k01', 'asian_01')]['B_crf35_360_vid_rate'])}／{fmt_pct(lookup[('X', 'track_mean_emb', 'asian_01')]['B_crf35_360_vid_rate'])}。k 越大越差（見 k 掃描圖）。",
        f"- 若 720p 比 360p 重要：`XZ_max × frac_k01` 為 {rates(fus)}（720p 較高、360p 較低），代價是每張臉多跑一次 IR-101。",
        "- 幀比例 ≥0.1 接近「取軌跡內偏高的幀」，對相似的陌生人比軌跡平均特徵寬鬆；上表「軌跡誤報粗估」的假設是：亞洲臉軌跡的逐幀中位分數服從 FairFace 單臉分布，規則分數相對中位數的偏移與 DFDC 非主人軌跡相同。這不是實測。",
        "- 品質加權幾乎等同軌跡平均：軌跡內品質分數與相似度的相關接近 0（見 3.5），丟掉「最差幀」挑不到比較準的幀。",
        "- A 換臉器（inswapper）不是瓶頸，各最佳組合在三種畫質多半 ≥88%。",
        "",
        "### 3.3 挑組合的樂觀偏差（留一支目標影片）",
        "",
        f"上表是在 {len(MODELS_ALL)}×{len(RULE_SPECS)} 個組合裡，用同一批換臉影片挑最高者，會偏樂觀。下表每次拿掉 1 支目標影片、用其餘 8 支挑組合再評被拿掉那支：",
        "",
        "| 操作點 | 720p／480p／360p（留一估計） | 被挑中的組合（次數） |",
        "|---|---|---|",
    ]
    for op in OPS:
        lo = loto[op]
        L.append(f"| {OP_LABELS[op]} | " + "／".join(fmt_pct(lo["rates"][q]) for q in qs) + " | "
                 + "、".join(f"`{k}` ×{v}" for k, v in sorted(lo["picked"].items(), key=lambda kv: -kv[1])) + " |")
    L += [
        "",
        "36 支換臉影片只有 9 支目標影片（2 位主要演員），每支差 2.8 個百分點；數字不宜解讀到個位數。",
        "",
        "### 3.4 模型 × 規則完整對照（換臉器 B，CRF35＋360p 影片認出率）",
        "",
        "| 規則 | " + " | ".join(f"{m}（{OP_SHORT[op]}）" for op in OPS for m in MODELS_ALL) + " |",
        "|---|" + "---|" * (len(OPS) * len(MODELS_ALL)),
    ]
    for rid, rlabel in RULE_SPECS:
        L.append(f"| {rlabel} | " + " | ".join(
            f"{lookup[(m, rid, op)]['B_crf35_360_vid_rate'] * 100:.0f}%" for op in OPS for m in MODELS_ALL) + " |")
    L += [
        "",
        "三種畫質與 A 換臉器、各桶誤報的完整數字見 `swap_v5_rules.csv`。",
        "",
        "![模型與投票規則比較](fig_v5_voting_rules_bx.png)",
        "",
        "![幀比例 k 掃描與三畫質曲線](fig_v5_frac_k_sweep.png)",
        "",
        "### 3.5 逐幀認出率與品質分數（亞洲臉 FAR 0.1%，分母含漏檢）",
        "",
        "| 辨識器 | A 720／480／360 | B 720／480／360 |",
        "|---|---|---|",
    ]
    for m in MODELS_ALL:
        L.append(f"| {MODEL_LABELS[m]} | " + " | ".join(
            "／".join(fmt_pct(fr[(sw, q, m, 'asian_01')]) for q in qs) for sw in SWAPPERS) + " |")
    qc = summary["quality_correlations"]
    L += [
        "",
        "品質分數與 Z 相似度的軌跡內相關（換臉器 B，中位數，720／480／360）：AdaFace 範數 "
        + "／".join(fmt_num(qc[f'B_{q}']['norm_z_vs_cos_z_med'], 2) for q in qs)
        + "；偵測分數×√臉寬 " + "／".join(fmt_num(qc[f'B_{q}']['detw_vs_cos_z_med'], 2) for q in qs) + "。",
        "",
        "### 3.6 B 群配角（未換臉）軌跡誤報",
        "",
        "| 操作點最佳組合 | 配角軌跡過門檻數／總數（B 換臉器 720／480／360） |",
        "|---|---|",
    ]
    for op in OPS:
        r = best[op]
        L.append(f"| {OP_LABELS[op]} `{r['short_label']}` | " + "／".join(f"{r[f'B_{q}_sec_fp']}/{r[f'B_{q}_sec_n']}" for q in qs) + " |")
    L += [
        "",
        "## 四、按目標影片（換臉器 B，CRF35＋360p，每片 4 張來源照）",
        "",
        "| 影片 | 群組 | 720p 臉寬 | v4 基準 X 中位數 | D 最佳 | A1 最佳 | A01 最佳 | Z 軌跡平均 cosine 中位 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in per_video_rows:
        L.append(f"| `{r['video']}` | {r['group']}／{r['orientation']} | {r['face_w_720_med']:.0f} px | {fmt_pct(r['B_360_v4_X_med'])} | "
                 f"{fmt_pct(r['B_360_best_dfdc'])} | {fmt_pct(r['B_360_best_asian1'])} | {fmt_pct(r['B_360_best_asian01'])} | {fmt_num(r['B_360_Z_track_mean_p50'])} |")

    det = lat["det_10g"]
    x = lat["rec_x_w600k_r50"]
    z = lat["rec_z_adaface_ir101"]
    d_ms, x_ms, z_ms = det["mac_ms_640"], x["mac_ms_b1"], z["mac_ms_b1"]
    L += [
        "",
        "![各目標影片比較](fig_v5_per_video.png)",
        "",
        "## 五、代價：速度與 Jetson",
        "",
        "### 5.1 Mac 實測（合成輸入、單張臉；不含解碼、對齊與追蹤）",
        "",
        "| 元件 | 權重 | 計算量（G MACs） | 單張耗時 | 備註 |",
        "|---|---|---|---|---|",
        f"| `det_10g` 640 | {det['size_mib']:.1f} MiB | 約 10（官方 640×480 標示） | {d_ms:.1f} ms | ONNX Runtime CoreML |",
        f"| X `w600k_r50` | {x['size_mib']:.1f} MiB | 約 {x['gflops']:.1f}（文獻值） | {x_ms:.1f} ms | ONNX Runtime CoreML |",
        f"| Z AdaFace IR-101 | {z['size_mib']:.1f} MiB（FP16 約 {z['size_fp16_mib']:.1f}） | {z['gmacs']:.1f}（本次計數） | {z_ms:.1f} ms | {z['runtime']}（由 .pt 匯出）；PyTorch {z['mac_device']} FP32 單張 {z['mac_ms_fp32_b1']:.1f} ms、批次 16 攤提 {z['mac_ms_fp32_b16_per_face']:.1f} ms"
        + (f"，FP16 單張 {z['mac_ms_fp16_b1']:.1f} ms" if z.get("mac_ms_fp16_b1") else "") + " |",
        "",
        "| 每幀合計（1 張臉） | ms | 10 秒影片（5 fps＝50 幀） |",
        "|---|---|---|",
        f"| det＋X（v4） | {d_ms + x_ms:.1f} | {(d_ms + x_ms) * 50 / 1000:.2f} s |",
        f"| det＋Z | {d_ms + z_ms:.1f} | {(d_ms + z_ms) * 50 / 1000:.2f} s |",
        f"| det＋X＋Z | {d_ms + x_ms + z_ms:.1f} | {(d_ms + x_ms + z_ms) * 50 / 1000:.2f} s |",
        "",
        "投票規則本身只是對已算好的分數／特徵做平均或排序，耗時可忽略；代價主要來自多跑一個辨識器。",
        "",
        "### 5.2 Jetson 估算（**沒有實機量測**）",
        "",
        "假設 Orin Nano 8GB（原版 15 W 設定）GPU FP16 理論值約 1.28 TFLOPS、TensorRT 實際利用率 30–60%（兩個數字都是假設，部署前要查證並實測）；FLOPs≈2×MACs。",
        "",
        "| 組合（每幀 1 張臉） | G MACs | 推估每幀 | 每多一張臉 |",
        "|---|---|---|---|",
    ]
    det_g = 13.0  # 10 G @640x480 依面積換算到 640x640
    for label, per_face in (("det＋X", x["gflops"]), ("det＋Z", z["gmacs"]), ("det＋X＋Z", x["gflops"] + z["gmacs"])):
        tot = det_g + per_face
        est = lambda g: f"{2 * g / (1280 * 0.6) * 1000:.0f}–{2 * g / (1280 * 0.3) * 1000:.0f} ms"  # noqa: E731
        L.append(f"| {label} | {tot:.1f} | {est(tot)} | +{est(per_face)} |")
    L += [
        "",
        f"模型體積合計：X＋Z＋偵測 FP32 約 {det['size_mib'] + x['size_mib'] + z['size_mib']:.0f} MiB（FP16 約一半），放得進 8 GB。"
        "5 fps 單路每幀預算 200 ms；依此估算雙模型單路可行，多路或多人畫面需要實測，或改成「先用單模型篩、可疑軌跡再補第二模型」。",
        "",
        "## 六、清理紀錄與限制",
        "",
        f"- 已刪除暫存影片共 **{clean['deleted_mp4_count']}** 個（解出的 DFDC 原片／FAKE 片與重新壓縮的換臉、原片影片）；`{clean['tmp_videos_dir']}` 已移除。"
        f"結束時 `{meta['work_dir']}` 內 `.mp4`＝{clean['remaining_mp4_count']}、影像檔＝{clean['remaining_img_count']}。換臉影格只在記憶體，本次**未保留抽樣影格**。",
        "- 本人照片只讀，執行前後 sha256 一致；未上傳。換臉目標只有 v4 那 9 支 DFDC REAL。",
        f"- 暫存區留有（專案外；快取權限 0600）：LFW／FairFace 的 X＋Z 特徵快取（`{Path(cal['cache_files']['lfw']).name}`、`{Path(cal['cache_files']['fairface']).name}`）與 DFDC 非主人軌跡的純量分數快取。",
        "- 限制：①誤報只有 DFDC 少數身分＋亞洲臉單張反查，**沒有亞洲臉影片的軌跡層級負樣本**；②組合在同一批換臉影片上挑選（見 3.3）；"
        "③只測兩個 GAN 類換臉器，未測擴散式；④9 支目標影片都是室內 DFDC；⑤影片層級誤報會隨軌跡數累積，大量掃描時要看影片誤報率而非只看軌跡誤報率。",
        "",
        "## 待主人決定",
        "",
    ]
    L += [
        f"1. **正式規則**：建議 `X × frac_k01`（360p {fmt_pct(lookup[('X', 'frac_k01', 'asian_01')]['B_crf35_360_vid_rate'])}）；若寧可少誤報，改 `X × track_mean_emb`（360p {fmt_pct(lookup[('X', 'track_mean_emb', 'asian_01')]['B_crf35_360_vid_rate'])}；亞洲臉軌跡誤報粗估 {prox(lookup[('X', 'track_mean_emb', 'asian_01')])} 對 {prox(lookup[('X', 'frac_k01', 'asian_01')])}）；兩者都不需要第二個模型。",
        f"2. **要不要保留 AdaFace**：對 360p 沒有幫助；只有想提高 720p（`XZ_max × frac_k01`：{rates(fus)}）時才值得讓辨識計算量變成約 3 倍（每張臉 6.3 → 18.4 G MACs）。",
        "3. **是否補亞洲臉影片負樣本**：定案前建議用公開、授權允許研究的多身分亞洲臉影片直接量軌跡與影片層級誤報（需主人同意下載新資料）。",
        "4. **360p 剩下認不出的片**：投票與換辨識器都到頂；要再提升得另開題目（超解析／臉部復原前處理、對壓縮換臉微調的辨識器），或接受「低畫質雙人片需人工或其他線索」。",
        "5. **暫存清理**：`/private/tmp/self_eval_swap_v4/`（約 2.8 GB，含 9 張 v4 抽樣影格）與 `/private/tmp/self_eval_swap_v5/`（約 0.7 GB：AdaFace .pt／.onnx、非本人特徵快取）是否刪除？本次未刪模型與快取。",
    ]
    L += [
        "",
        "## 重跑方式與環境",
        "",
        "```bash",
        "cd <專案根目錄>",
        f'"{meta["python"]}" -I scripts/self_eval/run_swap_eval_v5.py \\',
        f'  --model-root "{meta["model_root"]}" \\',
        f'  --blendswap "{meta["blendswap_path"]}" \\',
        f'  --adaface-weights "{meta["adaface_weights_path"]}" \\',
        f'  --work-dir "{meta["work_dir"]}"',
        "# 只重建報告文字：加 --report-only",
        "```",
        "",
        f"套件：{meta['versions']}；PyTorch 對照量測裝置 {meta['torch_device']}；總耗時 {meta['elapsed_s'] / 60:.1f} 分鐘。",
        "完整數據：`swap_v5_metrics.json`、`swap_v5_rules.csv`、`swap_v5_per_video.csv`。",
    ]
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return md_path


# ---------------------------------------------------------------- 主流程

def main():
    t_start = time.perf_counter()
    args = parse_args()
    if args.report_only:
        summary = json.loads((args.out / "swap_v5_metrics.json").read_text(encoding="utf-8"))
        md = write_report_v5(args.out, summary, summary["rule_rows"], summary["per_video_rows"])
        log(f"僅重建報告：{md}")
        return
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.chmod(0o700)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. 核對所有本機離線模型與 sha256
    log("核對本機離線模型與雜湊...")
    det_path = args.model_root / "models" / "buffalo_l" / "det_10g.onnx"
    rec_x_path = args.model_root / "models" / "buffalo_l" / "w600k_r50.onnx"
    for label, p in (
        ("det_10g", det_path),
        ("w600k_r50", rec_x_path),
        ("inswapper_128", args.inswapper),
        ("blendswap_256", args.blendswap),
        ("adaface_ir101_webface12m", args.adaface_weights),
    ):
        if not p.exists():
            raise SystemExit(f"找不到本機模型 {label}：{p}")

    det_hash = sha256(det_path)
    rec_x_hash = sha256(rec_x_path)
    inswapper_hash = sha256(args.inswapper)
    blendswap_hash = sha256(args.blendswap)
    adaface_hash = sha256(args.adaface_weights)

    for name, got, exp in (
        ("inswapper_128.onnx", inswapper_hash, INSWAPPER_EXPECTED_SHA256),
        ("blendswap_256.onnx", blendswap_hash, BLENDSWAP_EXPECTED_SHA256),
        ("adaface_ir101_webface12m.pt", adaface_hash, ADAFACE_EXPECTED_SHA256),
    ):
        log(f"  {name} sha256 = {got}")
        if got != exp:
            raise SystemExit(f"{name} sha256 與預期 {exp} 不符，立即停止！")

    # 2. 載入偵測器 + 辨識器 X + 辨識器 Z
    log("載入 buffalo_l（det_10g + X: w600k_r50）與 Z（AdaFace IR-101 WebFace12M）...")
    app = load_app(args.model_root, args.provider, args.det_thresh, (args.det_size,))
    rec_z = RecognizerZ(args.adaface_weights, device_pref=args.torch_device,
                        onnx_path=args.work_dir / "models" / "adaface_ir101_webface12m.onnx",
                        providers=PROVIDERS[args.provider])
    log(f"辨識器 Z 推論：{rec_z.runtime}，與 PyTorch 最小 cos={rec_z.parity_min_cos:.6f}（參數 {rec_z.n_params / 1e6:.2f}M，檔案 {rec_z.size_bytes / (1024*1024):.1f} MiB）")

    # 3. 讀取 17 張本人照片（只讀 + sha256 核對）
    log("讀取本人照片（只讀）並建立 X & Z 雙模型樣板...")
    owner_photos = extract_owner_photos_xz(app, rec_z, args.photos, args.work_dir, args.det_size, args.det_thresh)

    # 4. 階段一：辨識器 Z 與 X+Z 融合門檻校準（LFW + FairFace 亞洲臉，20 次切分）
    log("=== 階段一：辨識器 Z 與 X+Z 融合門檻校準（LFW + FairFace 亞洲臉） ===")
    lfw_xz = extract_lfw_xz(app, rec_z, args, det_hash, rec_x_hash)
    ff_xz = extract_fairface_asian_xz(app, rec_z, args, det_hash, rec_x_hash)
    sanity = lfw_sanity_check(args, lfw_xz, args.seed)
    cal = calibrate_z_and_fusion(owner_photos, lfw_xz, ff_xz, args)
    del lfw_xz, ff_xz

    # 繪製 Z 校準圖表並釋放大型分數陣列（保留 _asian_audit_scores 供後續審計）
    plot_z_calibration(args.out / "fig_v5_z_calibration.png", cal)
    cal.pop("_kept_for_plot_z", None)
    cal.pop("_n_faces_for_plot_z", None)

    thresholds_base = {
        "X": {"asian_1": 0.199, "asian_01": 0.260, "asian_001": 0.310},
        "Z": {
            "asian_1": cal["thresholds_z"]["asian_1"],
            "asian_01": cal["thresholds_z"]["asian_01"],
            "asian_001": cal["thresholds_z"]["asian_001"],
        },
        "XZ_mean": {
            "asian_1": cal["thresholds_fusion"]["XZ_mean"]["asian_1"],
            "asian_01": cal["thresholds_fusion"]["XZ_mean"]["asian_01"],
            "asian_001": cal["thresholds_fusion"]["XZ_mean"]["asian_001"],
        },
        "XZ_max": {
            "asian_1": cal["thresholds_fusion"]["XZ_max"]["asian_1"],
            "asian_01": cal["thresholds_fusion"]["XZ_max"]["asian_01"],
            "asian_001": cal["thresholds_fusion"]["XZ_max"]["asian_001"],
        },
    }

    # 建立跨場合切半樣板（與 v3/v4 完全一致）
    split = split_owner_by_occasion(owner_photos)
    src_pool_ids = {p["id"] for p in split["source_photos"]}
    used_source_ids = [sid for sid in DEFAULT_SOURCE_IDS if sid in src_pool_ids]
    assert len(used_source_ids) == len(DEFAULT_SOURCE_IDS)
    assert set(used_source_ids).isdisjoint({p["id"] for p in split["template_photos"]})

    tmpl_emb = {
        "X": unit(np.mean([p["emb_x"] for p in split["template_photos"]], axis=0)),
        "Z": unit(np.mean([p["emb_z"] for p in split["template_photos"]], axis=0)),
    }

    # 5. 階段二：收集 DFDC 非主人負軌跡（全部 86 REAL + 321 FAKE + 86 REAL 480p/360p）
    log("=== 階段二：DFDC 非主人負軌跡收集 ===")
    meta = read_metadata(args.zip, args.zip_prefix)
    tmp_videos_dir = args.work_dir / "tmp_videos"
    tmp_videos_dir.mkdir(parents=True, exist_ok=True)
    atexit.register(shutil.rmtree, tmp_videos_dir, ignore_errors=True)  # 中途失敗也清掉暫存影片
    neg_data, neg_deleted_mp4 = collect_dfdc_negative_tracks(
        app, rec_z, meta, tmpl_emb, cal["std_params_asian"], args, det_hash, rec_x_hash, tmp_videos_dir
    )

    # 6. 載入換臉器 A 與 B，階段三：重跑換臉與三畫質軌跡評估
    import insightface

    swap_providers = PROVIDERS[args.provider]
    swapper_a = insightface.model_zoo.get_model(str(args.inswapper), providers=swap_providers)
    swapper_b = BlendSwapper256(args.blendswap, providers=swap_providers)
    swap_runs, video_face_w, swap_deleted_mp4 = run_swaps_and_track_eval(
        app, rec_z, swapper_a, swapper_b, owner_photos, split, used_source_ids,
        tmpl_emb, cal["std_params_asian"], meta, args, tmp_videos_dir
    )

    # 釋放換臉器並徹底清理 tmp_videos（核對 0 .mp4 與 0 .jpg/.png）
    del swapper_a, swapper_b
    shutil.rmtree(tmp_videos_dir, ignore_errors=True)
    remaining_mp4 = list(args.work_dir.rglob("*.mp4"))
    remaining_img = [p for p in args.work_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if remaining_mp4 or remaining_img:
        raise RuntimeError(f"清理失敗！殘留 mp4={remaining_mp4} img={remaining_img}")

    # 7. 階段四：全規則 × 模型 × 操作點評估與最佳組合挑選
    log("=== 階段四：彙整全規則矩陣與挑選最佳組合 ===")
    rule_rows, quality_corrs = evaluate_all_rules(swap_runs, neg_data, cal, thresholds_base)
    best_combos = pick_best_combos(rule_rows)
    far_proxy = asian_track_far_proxy(neg_data["clean_all"], cal["_asian_audit_scores"], rule_rows)
    loto = {op: leave_one_target_out(swap_runs, rule_rows, op) for op in OPS}
    # 逐幀認出率（分母＝原片主角幀 × 來源照數，漏檢視同未認出；與 v4 定義一致）
    frame_rates = []
    for sw in SWAPPERS:
        for qname in QUALITIES:
            runs = swap_runs[(sw, qname)]
            denom = sum(r["n_primary_expected"] for r in runs)
            for model in MODELS_ALL:
                for op_id in ("asian_1", "asian_01"):
                    thr = thresholds_base[model][op_id]
                    n = sum(int((tr["frame_scores"][model] >= thr).sum()) for r in runs for tr in r["primary_tracks"])
                    frame_rates.append({"swapper": sw, "quality": qname, "model": model, "op": op_id,
                                        "threshold": thr, "frame_rate": n / denom, "n_frames": denom})
    for op_id in OPS:
        b = best_combos[op_id]
        log(f"  最佳 [{op_id:9s}]: {b['model']:7s} × {b['rule']:15s} (thr={b['threshold']:.3f}) | "
            f"B 720/480/360 = {b['B_clean_720_vid_rate']*100:.1f}%/{b['B_crf28_480_vid_rate']*100:.1f}%/{b['B_crf35_360_vid_rate']*100:.1f}% | "
            f"DFDC FPR={b['dfdc_track_fpr']*100:.2f}% (360p={b['dfdc_360_track_fpr']*100:.2f}%) | Asian單臉FAR={b['asian_single_face_far']*100:.2f}%")

    # 各目標影片拆解（換臉器 B）
    lookup = {(r["model"], r["rule"], r["op"]): r for r in rule_rows}
    b01 = best_combos["asian_01"]
    b1 = best_combos["asian_1"]
    bd = best_combos["dfdc_fpr1"]
    thr_x_med_01 = lookup[("X", "frame_median", "asian_01")]["threshold"]

    def video_hits(rlist, vname, model, rule, thr):
        sub = [run for run in rlist if run["video"] == vname]
        hits = sum(_video_hit(run, rule, model, thr) for run in sub)
        return hits / len(sub) if sub else 0.0

    per_video_rows = []
    for vname, vgrp, vorient in DEFAULT_VIDEOS:
        z360_vals = [
            tr["scores"]["track_mean_emb"]["Z"]
            for run in swap_runs[("B", "crf35_360")] if run["video"] == vname
            for tr in run["primary_tracks"]
        ]
        per_video_rows.append({
            "video": vname,
            "group": vgrp,
            "orientation": vorient,
            "face_w_720_med": round(video_face_w[vname], 1),
            "B_360_v4_X_med": video_hits(swap_runs[("B", "crf35_360")], vname, "X", "frame_median", thr_x_med_01),
            "B_720_best_dfdc": video_hits(swap_runs[("B", "clean_720")], vname, bd["model"], bd["rule"], bd["threshold"]),
            "B_480_best_dfdc": video_hits(swap_runs[("B", "crf28_480")], vname, bd["model"], bd["rule"], bd["threshold"]),
            "B_360_best_dfdc": video_hits(swap_runs[("B", "crf35_360")], vname, bd["model"], bd["rule"], bd["threshold"]),
            "B_720_best_asian01": video_hits(swap_runs[("B", "clean_720")], vname, b01["model"], b01["rule"], b01["threshold"]),
            "B_480_best_asian01": video_hits(swap_runs[("B", "crf28_480")], vname, b01["model"], b01["rule"], b01["threshold"]),
            "B_360_best_asian01": video_hits(swap_runs[("B", "crf35_360")], vname, b01["model"], b01["rule"], b01["threshold"]),
            "B_720_best_asian1": video_hits(swap_runs[("B", "clean_720")], vname, b1["model"], b1["rule"], b1["threshold"]),
            "B_480_best_asian1": video_hits(swap_runs[("B", "crf28_480")], vname, b1["model"], b1["rule"], b1["threshold"]),
            "B_360_best_asian1": video_hits(swap_runs[("B", "crf35_360")], vname, b1["model"], b1["rule"], b1["threshold"]),
            "B_360_Z_track_mean_p50": float(np.median(z360_vals)) if z360_vals else None,
        })

    # 8. 階段五：速度與 Jetson 可行性實測
    latency = benchmark_latency(app, rec_z, det_path, rec_x_path)

    # 9. 寫出 CSV、JSON、圖表與報告（純統計數字）
    latency["rec_z_adaface_ir101"]["gmacs"] = round(count_macs_g(rec_z.model, rec_z.device), 2)
    rules_csv = args.out / "swap_v5_rules.csv"
    with open(rules_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rule_rows[0].keys()))
        w.writeheader()
        w.writerows(rule_rows)

    pv_csv = args.out / "swap_v5_per_video.csv"
    with open(pv_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_video_rows[0].keys()))
        w.writeheader()
        w.writerows(per_video_rows)

    cal_clean = {k: v for k, v in cal.items() if not k.startswith("_")}
    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "provider": args.provider,
            "torch_device": str(rec_z.device),
            "model_root": str(args.model_root),
            "inswapper_path": str(args.inswapper),
            "blendswap_path": str(args.blendswap),
            "adaface_weights_path": str(args.adaface_weights),
            "work_dir": str(args.work_dir),
            "det_sha256": det_hash,
            "rec_x_sha256": rec_x_hash,
            "rec_z_sha256": adaface_hash,
            "rec_z_parity_min_cos": rec_z.parity_min_cos,
            "inswapper_sha256": inswapper_hash,
            "blendswap_sha256": blendswap_hash,
            "fps": args.fps,
            "short": args.short,
            "det_size": args.det_size,
            "det_thresh": args.det_thresh,
            "min_track_len": MIN_TRACK_LEN,
            "fakes_per_orig": args.fakes_per_orig,
            "python": sys.executable,
            "versions": "、".join(f"{n} {pkg_meta.version(n)}" for n in
                                  ("torch", "onnxruntime", "insightface", "numpy", "opencv-python", "matplotlib")),
        },
        "models": {
            "recognizer_Z": {
                "name": "AdaFace IR-101 WebFace12M (CVLface RGB)",
                "source": ADAFACE_SOURCE_URL,
                "upstream": ADAFACE_UPSTREAM_REPO,
                "license": ADAFACE_LICENSE,
                "sha256": adaface_hash,
                "size_bytes": rec_z.size_bytes,
                "n_params": rec_z.n_params,
            },
        },
        "split": {
            "template_groups": split["template_groups"],
            "template_ids": [p["id"] for p in split["template_photos"]],
            "used_source_ids": used_source_ids,
        },
        "thresholds_base": thresholds_base,
        "calibration_Z": cal_clean,
        "dfdc_negative_summary": {
            "n_real_videos": neg_data["n_real_videos"],
            "n_fake_videos": neg_data["n_fake_videos"],
            "n_total_videos": neg_data["n_total_videos"],
            "n_deg_videos": neg_data["n_deg_videos"],
            "n_deg_fake_videos": neg_data["n_deg_fake_videos"],
            "n_clean_tracks": len(neg_data["clean_all"]),
            "n_480_tracks": len(neg_data["real_crf28_480"]),
            "n_360_tracks": len(neg_data["real_crf35_360"]),
            "short_dropped": neg_data["short_dropped"],
        },
        "quality_correlations": quality_corrs,
        "lfw_sanity_check": sanity,
        "frame_rates": frame_rates,
        "leave_one_target_out": loto,
        "asian_track_far_proxy": far_proxy,
        "rule_rows": rule_rows,
        "per_video_rows": per_video_rows,
        "best_combos": best_combos,
        "latency_benchmark": latency,
        "cleanup": {
            "tmp_videos_dir": str(tmp_videos_dir),
            "deleted_mp4_count": int(neg_deleted_mp4 + swap_deleted_mp4),
            "remaining_mp4_count": len(remaining_mp4),
            "remaining_img_count": len(remaining_img),
            "sample_frames_kept": 0,
        },
    }

    (args.out / "swap_v5_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_voting_rules_b(args.out / "fig_v5_voting_rules_bx.png", rule_rows)
    plot_frac_k_and_quality(args.out / "fig_v5_frac_k_sweep.png", rule_rows, best_combos)
    plot_per_video_v5(args.out / "fig_v5_per_video.png", per_video_rows, b01["short_label"], b1["short_label"])

    md_path = write_report_v5(args.out, summary, rule_rows, per_video_rows)
    log(f"全部完成！總耗時 {summary['meta']['elapsed_s']:.1f} 秒")
    log(f"報告：{md_path}")


if __name__ == "__main__":
    main()
