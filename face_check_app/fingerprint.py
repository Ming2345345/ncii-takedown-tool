"""本機影像指紋核心模組（PDQ 256-bit、vPDQ 逐幀影片指紋、pHash 64-bit 對照）。

演算法來源與授權：
- PDQ（256-bit 感知雜湊 + 0–100 品質分數）：
  使用 `pdqhash` Python 綁定（MIT License，https://github.com/faustomorales/pdqhash-python），
  底層直接編譯 Meta ThreatExchange 官方 C++ PDQ 原始碼（BSD-3-Clause License，
  https://github.com/facebook/ThreatExchange/tree/main/pdq）。
  Meta 官方 `python-threatexchange` 套件亦採用同一 `pdqhash` 套件。
- vPDQ（Video PDQ）：使用 Meta 發布的 `vpdq` Python 綁定呼叫官方 C++ 抽幀、
  計算 PDQ 與品質。PyPI 0.2.5 套件內附 BSD-2-Clause，ThreatExchange 儲存庫為 BSD-3-Clause。
  本工具的影片比對以雙方至少各兩個合格影格達距離門檻作為可能命中的條件。
- pHash（64-bit DCT 感知雜湊）：
  保留作為耐受度評估對照組。

官方門檻出處：
- 距離門檻 <= 31、最低品質 >= 50（捨棄 <= 49）：
  - Meta ThreatExchange `python-threatexchange/threatexchange/signal_type/pdq/pdq_utils.py`（`PDQ_CONFIDENT_MATCH_THRESHOLD = 31`）
  - Meta ThreatExchange `python-threatexchange/threatexchange/signal_type/pdq/signal.py`（`QUALITY_THRESHOLD = 50`）
  - Meta ThreatExchange `python-threatexchange/threatexchange/extensions/vpdq/vpdq_util.py`（vPDQ 品質與距離門檻）

隱私原則：
- 所有雜湊運算皆於本機完成，不向外傳送任何檔案或雜湊值。
- 產出結構僅包含不可還原的雜湊值、品質分數與影片時間點，不包含原始影像或縮圖。
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdqhash
from PIL import Image, ImageOps

import photo_orb_features
import video_crop_features


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
LOCAL_VIDEO_INPUT_OPTIONS = ("-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi")

PDQ_BITS = 256
META_DEFAULT_DISTANCE_THRESHOLD = 31
META_DEFAULT_QUALITY_THRESHOLD = 50
DEFAULT_SECONDS_PER_HASH = 0.25
LEGACY_SECONDS_PER_HASH = 1.0
VIDEO_SAMPLE_INTERVALS = (1.0, 0.5, 0.25)
DEFAULT_MIN_VIDEO_MATCH_FRAMES = 2

# 多尺度／多區塊預設參數（經 100 張公開圖 × 4,950 組異圖實測校正，詳見 results/hash_eval_draft/README.md）
DEFAULT_CENTER_SCALES: tuple[float, ...] = (0.95, 0.90, 0.85, 0.80, 0.75, 0.70)
DEFAULT_GRID2_FRAC = 0.70
DEFAULT_GRID3_FRAC = 0.55
DEFAULT_REGION_STRICT_THRESHOLD = 24
DEFAULT_REGION_CONSENSUS_MIN = 2
DEFAULT_REGION_MODE = "consensus_or_strict"

# 小角度歪斜補救參數（僅在原方向未命中時啟用；經多長寬比照片與無關負樣本實測校正，詳見 results/rotate_validation/README.md）
DEFAULT_ALLOW_SMALL_ROTATION = True
DEFAULT_MAX_ROTATION_ANGLE = 12
ROTATION_ANGLE_STEP = 2
ROTATION_MAX_ANGLE_OPTIONS: tuple[int, ...] = (6, 10, 12)
ROTATION_MAX_SIDE = 384
ROTATION_FULL_DISTANCE_MAX = 26
ROTATION_CONSENSUS_DISTANCE_MAX = 28
ROTATION_CENTER_STRICT_MAX = 22
ROTATION_MIN_CONSENSUS = 2
ROTATION_VIDEO_FULL_DISTANCE_MAX = 24
ROTATION_VIDEO_CROP_STRICT_MAX = 22
ROTATION_VIDEO_CROP_INSET_MAX = 26
MAX_ROTATION_VIDEO_FRAMES = 24

# 強化版 ORB 第二關（僅在第一關含小角度轉正仍未命中時，針對已知照片對可疑照片／截圖觸發）
DEFAULT_ENABLE_STAGE2_ORB = True
DEFAULT_STAGE2_ORB_MIN_INLIERS = photo_orb_features.MIN_INLIERS

# 70%–95% 供截圖初比，各用再縮小 10 個百分點的中心區域確認。
_VIDEO_CROP_PCTS = tuple(round(scale * 100) for scale in DEFAULT_CENTER_SCALES)
_VIDEO_CROP_INSET = 10
_VIDEO_CROP_HASH_PCTS = tuple(sorted({p for scale in _VIDEO_CROP_PCTS for p in (scale, scale - _VIDEO_CROP_INSET)}))
_VIDEO_CROP_HASH_KEYS = {f"{prefix}{pct}" for pct in _VIDEO_CROP_HASH_PCTS for prefix in ("", "deborder_")}
_VIDEO_CROP_MAX_SIDE = 448
_VIDEO_BORDER_SAMPLE_COUNT = 24

# 預先計算 0..255 每個位元組的 popcount 查表，加速批次漢明距離運算
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# 像素空間 8 方向對稱變換（查詢端使用，確保翻轉與 90° 倍數旋轉精準命中，距離趨近 0）
PIXEL_DIHEDRAL_SPECS: list[tuple[str, str]] = [
    ("original", "原方向"),
    ("rot90_cw", "順時針 90°"),
    ("rot180", "旋轉 180°"),
    ("rot90_ccw", "逆時針 90°"),
    ("flip_h", "水平翻轉"),
    ("flip_v", "垂直翻轉"),
    ("flip_diag_1", "對角翻轉 ↘"),
    ("flip_diag_2", "對角翻轉 ↙"),
]

# Meta pdqhash.compute_dihedral() 的 8 方向順序（由 bindings.pyx 與實測驗證）
DCT_DIHEDRAL_SPECS: list[tuple[str, str]] = [
    ("original", "原方向"),
    ("rot90_ccw", "逆時針 90°"),
    ("rot180", "旋轉 180°"),
    ("rot90_cw", "順時針 90°"),
    ("flip_v", "垂直翻轉"),
    ("flip_h", "水平翻轉"),
    ("flip_diag_1", "對角翻轉 ↘"),
    ("flip_diag_2", "對角翻轉 ↙"),
]

ORIENTATION_LABELS: dict[str, str] = {k: v for k, v in PIXEL_DIHEDRAL_SPECS}


def is_valid_pdq_hex(s: str) -> bool:
    return isinstance(s, str) and re.fullmatch(r"[0-9a-fA-F]{64}", s) is not None


def bits_to_hex(bits: np.ndarray) -> str:
    """將 pdqhash 回傳的 256 位元陣列轉為 ThreatExchange 標準 64 字元小寫十六進位字串。"""
    packed = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="big")
    return packed.tobytes().hex()


def hex_to_bytes(pdq_hex: str) -> np.ndarray:
    """將 64 字元十六進位 PDQ 轉為長度 32 的 uint8 陣列。"""
    return np.frombuffer(bytes.fromhex(pdq_hex), dtype=np.uint8)


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """計算兩條十六進位感知雜湊（PDQ 或 pHash）的漢明距離。"""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def hamming_distance_matrix(query_hexes: list[str], target_hexes: list[str]) -> np.ndarray:
    """向量化計算 (N_q, N_t) 漢明距離矩陣。"""
    if not query_hexes or not target_hexes:
        return np.zeros((len(query_hexes), len(target_hexes)), dtype=np.int32)
    q_arr = np.stack([hex_to_bytes(h) for h in query_hexes], axis=0)  # (N_q, 32)
    t_arr = np.stack([hex_to_bytes(h) for h in target_hexes], axis=0)  # (N_t, 32)
    return _hamming_distance_bytes(q_arr, t_arr)


def _hamming_distance_bytes(q_arr: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
    distances = np.empty((len(q_arr), len(t_arr)), dtype=np.uint16)
    step = max(1, 262_144 // len(t_arr))
    for start in range(0, len(q_arr), step):
        xor = np.bitwise_xor(q_arr[start:start + step, None, :], t_arr[None, :, :])
        distances[start:start + step] = _POPCOUNT_LUT[xor].sum(axis=-1, dtype=np.uint16)
    return distances


_HEIF_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs", b"mif1", b"msf1", b"heif"}


def _looks_like_heif(path: Path) -> bool:
    """看檔案開頭的 ftyp 標頭判斷是否為 HEIC/HEIF（不看副檔名）。"""
    with open(path, "rb") as fh:
        head = fh.read(64)
    if len(head) < 12 or head[4:8] != b"ftyp" or head[8:12] in (b"avif", b"avis"):
        return False
    box_end = min(int.from_bytes(head[:4], "big"), len(head))
    brands = [head[8:12], *(head[i:i + 4] for i in range(16, box_end - 3, 4))]
    return any(brand in _HEIF_BRANDS for brand in brands)


VPDQ_AVAILABLE = importlib.util.find_spec("vpdq") is not None
VPDQ_MISSING_MESSAGE = "這台電腦沒有安裝影片指紋元件（vpdq），所以不能做影片指紋；照片指紋和人臉比對可以照常使用。"


class VpdqUnavailableError(ValueError):
    """缺少選用的 vpdq 套件。"""


def convert_heif_to_jpeg(path: Path, out: Path) -> None:
    """HEIC/HEIF 轉 JPEG：macOS 用內建 sips，其他系統用 pillow-heif。"""
    if sys.platform == "darwin":
        proc = subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "95", str(path), "--out", str(out)],
            check=True,
            capture_output=True,
        )
        if not out.is_file() or not out.stat().st_size:
            # sips 有時回報成功卻沒有輸出檔
            raise subprocess.CalledProcessError(1, proc.args, proc.stdout, proc.stderr)
        return
    try:
        import pillow_heif
    except ImportError as exc:
        raise ValueError("這台電腦無法讀取 HEIC 照片，請先轉成 JPG 再試。") from exc
    image = pillow_heif.open_heif(str(path), convert_hdr_to_8bit=True).to_pillow()
    image.convert("RGB").save(out, "JPEG", quality=95)


def load_image_rgb(path: Path, tmp_dir: Path | None = None) -> np.ndarray:
    """讀取本機圖片（支援 jpg/png/webp/bmp/tiff/heic），依 EXIF 轉正後回傳連續 RGB uint8 陣列。"""
    src = path
    converted: Path | None = None
    try:
        if path.suffix.lower() == ".heic" or _looks_like_heif(path):
            base_dir = tmp_dir or Path(tempfile.gettempdir())
            converted = base_dir / f"fp_heic_{time.time_ns()}.jpg"
            convert_heif_to_jpeg(path, converted)
            src = converted
        with Image.open(src) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    finally:
        if converted is not None:
            converted.unlink(missing_ok=True)


def compute_pdq_from_rgb(rgb: np.ndarray) -> tuple[str, int]:
    """對 RGB uint8 影像計算 Meta 官方 C++ PDQ（64 字元 hex, 品質 0–100）。"""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = np.ascontiguousarray(arr[:, :, :3])
    bits, quality = pdqhash.compute(arr)
    return bits_to_hex(bits), int(quality)


def compute_pdq_dihedral_dct(rgb: np.ndarray) -> tuple[list[tuple[str, str]], int]:
    """使用 Meta pdqhash.compute_dihedral() 在 DCT 空間一次計算 8 方向 PDQ。"""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = np.ascontiguousarray(arr[:, :, :3])
    vecs, quality = pdqhash.compute_dihedral(arr)
    out = [(DCT_DIHEDRAL_SPECS[i][0], bits_to_hex(vecs[i])) for i in range(8)]
    return out, int(quality)


def _pixel_dihedral_variants(rgb: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """產生像素空間 8 方向對稱影像（供查詢端比對使用）。"""
    flip_h = np.ascontiguousarray(rgb[:, ::-1, :])
    return [
        ("original", rgb),
        ("rot90_cw", np.ascontiguousarray(np.rot90(rgb, k=-1))),
        ("rot180", np.ascontiguousarray(np.rot90(rgb, k=2))),
        ("rot90_ccw", np.ascontiguousarray(np.rot90(rgb, k=1))),
        ("flip_h", flip_h),
        ("flip_v", np.ascontiguousarray(rgb[::-1, :, :])),
        ("flip_diag_1", np.ascontiguousarray(np.rot90(flip_h, k=-1))),
        ("flip_diag_2", np.ascontiguousarray(np.rot90(flip_h, k=1))),
    ]


def compute_pdq_dihedral_pixel(rgb: np.ndarray) -> tuple[list[tuple[str, str]], int]:
    """在像素空間計算 8 方向 PDQ（查詢端使用），避免非 2 的冪次解析度下 DCT 對稱誤差。"""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = np.ascontiguousarray(arr[:, :, :3])
    out: list[tuple[str, str]] = []
    base_quality = 0
    for idx, (orient, variant) in enumerate(_pixel_dihedral_variants(arr)):
        hx, q = compute_pdq_from_rgb(variant)
        if idx == 0:
            base_quality = q
        out.append((orient, hx))
    return out, base_quality


def compute_phash64_from_rgb(rgb: np.ndarray) -> str:
    """計算標準 64-bit DCT pHash（32x32 灰階 → 2D DCT → 左上 8x8 以 AC 中位數二值化），作對照用。"""
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))
    low = dct[:8, :8]
    # 標準 imagehash pHash：取左上 8x8，以去除 DC [0,0] 後的 63 個係數中位數為門檻
    ac_flat = low.flatten()[1:]
    med = float(np.median(ac_flat))
    bits = (low.flatten() > med).astype(np.uint8)
    return np.packbits(bits, bitorder="big").tobytes().hex()


def detect_border_box(
    rgb: np.ndarray,
    color_tol: int = 12,
    pure_ratio_thr: float = 0.88,
    ui_ratio_thr: float = 0.60,
    max_crop_frac: float = 0.35,
    min_dim: int = 64,
    min_trim_px: int = 3,
    min_trim_frac: float = 0.015,
) -> tuple[int, int, int, int] | None:
    """自動偵測上下左右的近單色／低變異邊條（手機狀態列、黑邊、白邊、聊天介面框）。

    回傳內框 (top, bottom, left, right) 切片範圍；若未偵測到顯著邊框或剩餘區域過小則回傳 None。
    """
    h, w = rgb.shape[:2]
    if h < min_dim or w < min_dim:
        return None

    arr = rgb.astype(np.int16)

    def _scan_side(lines: np.ndarray, max_lines: int) -> int:
        if max_lines < 2:
            return 0
        bg = np.median(lines[:2].reshape(-1, 3), axis=0)
        diff = np.max(np.abs(lines - bg[None, None, :]), axis=2)
        ratio = np.mean(diff <= color_tol, axis=1)
        if ratio[0] < pure_ratio_thr:
            return 0
        inliers0 = lines[0][diff[0] <= color_tol]
        if inliers0.size == 0 or float(np.std(inliers0)) > 5.5:
            return 0

        max_gap = max(12, int(round(max_lines * 0.40)))
        cut = 0
        i = 0
        while i < max_lines:
            if ratio[i] >= pure_ratio_thr:
                cut = i + 1
                i += 1
                continue
            # 允許跨過狀態列文字、底部操作條或 1–2px 分隔線，但須被同色高純度邊框列包夾
            if (
                ratio[i] >= ui_ratio_thr
                or (i + 1 < max_lines and ratio[i + 1] >= pure_ratio_thr)
                or (i + 2 < max_lines and ratio[i + 2] >= pure_ratio_thr)
            ):
                found = -1
                limit = min(max_lines, i + max_gap)
                for j in range(i + 1, limit):
                    if ratio[j] >= pure_ratio_thr:
                        found = j
                        break
                    if ratio[j] < ui_ratio_thr and not (
                        j - i <= 2 and j + 1 < limit and ratio[j + 1] >= pure_ratio_thr
                    ):
                        break
                if found != -1:
                    cut = found + 1
                    i = found + 1
                    continue
            break
        return cut

    max_y = int(h * max_crop_frac)
    max_x = int(w * max_crop_frac)
    top = _scan_side(arr[:max_y], max_y)
    bot_trim = _scan_side(arr[::-1][:max_y], max_y)
    left = _scan_side(np.transpose(arr[:, :max_x], (1, 0, 2)), max_x)
    right_trim = _scan_side(np.transpose(arr[:, ::-1][:, :max_x], (1, 0, 2)), max_x)

    bottom = h - bot_trim
    right = w - right_trim
    if (bottom - top) < max(min_dim, int(h * 0.45)) or (right - left) < max(min_dim, int(w * 0.45)):
        return None
    sig_y = (top + bot_trim) >= max(min_trim_px, int(round(h * min_trim_frac)))
    sig_x = (left + right_trim) >= max(min_trim_px, int(round(w * min_trim_frac)))
    if not (sig_y or sig_x):
        return None
    return (top, bottom, left, right)


def crop_border_box(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    top, bottom, left, right = box
    return np.ascontiguousarray(rgb[top:bottom, left:right])


def _center_crop_scale(rgb: np.ndarray, scale: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    nh = min(h, max(32, int(round(h * scale))))
    nw = min(w, max(32, int(round(w * scale))))
    y0 = (h - nh) // 2
    x0 = (w - nw) // 2
    return np.ascontiguousarray(rgb[y0 : y0 + nh, x0 : x0 + nw])


def _overlapping_grid_crops(rgb: np.ndarray, grid_n: int, tile_frac: float) -> list[tuple[str, np.ndarray]]:
    h, w = rgb.shape[:2]
    th = max(32, int(round(h * tile_frac)))
    tw = max(32, int(round(w * tile_frac)))
    ys = [int(round(i * (h - th) / (grid_n - 1))) for i in range(grid_n)]
    xs = [int(round(j * (w - tw) / (grid_n - 1))) for j in range(grid_n)]
    out: list[tuple[str, np.ndarray]] = []
    for i, y0 in enumerate(ys):
        for j, x0 in enumerate(xs):
            out.append((f"g{grid_n}_{i}{j}", np.ascontiguousarray(rgb[y0 : y0 + th, x0 : x0 + tw])))
    return out


def _format_angle_deg(angle: float) -> str:
    val = round(abs(float(angle)), 1)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:g}"


def clamp_max_rotation_angle(max_angle: int | float | None) -> int:
    """將使用者輸入的小角度歪斜上限限制在 0°–15° 的合理整數範圍。"""
    if max_angle is None:
        return DEFAULT_MAX_ROTATION_ANGLE
    try:
        val = float(max_angle)
    except (TypeError, ValueError):
        return DEFAULT_MAX_ROTATION_ANGLE
    if not math.isfinite(val):
        return DEFAULT_MAX_ROTATION_ANGLE
    return max(0, min(15, int(round(val))))


def rotation_candidate_angles(
    max_angle: int = DEFAULT_MAX_ROTATION_ANGLE,
    step: int = ROTATION_ANGLE_STEP,
) -> list[int]:
    """依角度由小到大回傳要嘗試的轉正角度清單（例如 -2, +2, -4, +4, ..., ±12）。"""
    limit = clamp_max_rotation_angle(max_angle)
    if limit <= 0 or step <= 0:
        return []
    angles: list[int] = []
    mag = step
    while mag <= limit:
        angles.append(-mag)
        angles.append(mag)
        mag += step
    if angles and abs(angles[-1]) < limit and (limit - abs(angles[-1])) >= 1:
        angles.append(-limit)
        angles.append(limit)
    return angles


def largest_inscribed_rect_same_aspect(width: int, height: int, angle_deg: float) -> tuple[int, int]:
    """計算旋轉後維持原長寬比的最大內接矩形尺寸，確保無空白角且與已知指紋的多尺度區塊比例對齊。"""
    if width <= 0 or height <= 0:
        return 0, 0
    rad = math.radians(abs(float(angle_deg)))
    if rad <= 1e-9:
        return width, height
    c, s = math.cos(rad), math.sin(rad)
    ratio = max(width / height, height / width)
    scale = 1.0 / (c + ratio * s)
    nw = max(32, min(width, int(math.floor(width * scale))))
    nh = max(32, min(height, int(math.floor(height * scale))))
    return nw, nh


def rotate_and_crop_inscribed(
    rgb: np.ndarray,
    angle_deg: float,
    *,
    max_side: int = ROTATION_MAX_SIDE,
) -> np.ndarray:
    """旋轉影像並裁切出維持原比例的最大內接矩形，去除旋轉產生的空白三角。"""
    h, w = rgb.shape[:2]
    src = rgb
    if max_side and max(h, w) > max_side:
        sc = max_side / max(h, w)
        src = cv2.resize(
            rgb,
            (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = src.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
    rotated = cv2.warpAffine(
        src,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    nw, nh = largest_inscribed_rect_same_aspect(w, h, angle_deg)
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    return np.ascontiguousarray(rotated[y0 : y0 + nh, x0 : x0 + nw])


def build_image_region_hashes(
    rgb: np.ndarray,
    *,
    check_dihedral: bool = False,
    include_deborder: bool = True,
    center_scales: tuple[float, ...] = DEFAULT_CENTER_SCALES,
    include_grid2: bool = True,
    include_grid3: bool = True,
    grid2_frac: float = DEFAULT_GRID2_FRAC,
    grid3_frac: float = DEFAULT_GRID3_FRAC,
    use_dct_dihedral: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """建立圖片的多尺度／多區塊 PDQ 指紋（保留原圖全圖並可並列去邊框、中心裁切與重疊網格）。"""
    specs: list[tuple[str, str, np.ndarray]] = [("full", "full_orig", rgb)]
    debordered = False
    if include_deborder:
        box = detect_border_box(rgb)
        if box is not None:
            specs.append(("full", "full_deborder", crop_border_box(rgb, box)))
            debordered = True

    for sc in center_scales:
        pct = int(round(sc * 100))
        specs.append(("center", f"center_{pct}", _center_crop_scale(rgb, sc)))

    if include_grid2:
        for name, patch in _overlapping_grid_crops(rgb, 2, grid2_frac):
            specs.append(("grid2", name, patch))

    if include_grid3:
        for name, patch in _overlapping_grid_crops(rgb, 3, grid3_frac):
            specs.append(("grid3", name, patch))

    regions: list[dict[str, Any]] = []
    dihedral_fn = compute_pdq_dihedral_dct if use_dct_dihedral else compute_pdq_dihedral_pixel
    for kind, name, patch in specs:
        if check_dihedral:
            dihedrals, quality = dihedral_fn(patch)
            pdq_hex = dihedrals[0][1]
            regions.append(
                {
                    "kind": kind,
                    "name": name,
                    "quality": quality,
                    "pdq_hex": pdq_hex,
                    "dihedrals": dihedrals,
                }
            )
        else:
            pdq_hex, quality = compute_pdq_from_rgb(patch)
            regions.append(
                {
                    "kind": kind,
                    "name": name,
                    "quality": quality,
                    "pdq_hex": pdq_hex,
                }
            )
    return regions, debordered


def _estimate_video_border_box(
    frame_boxes: list[tuple[int, int, int, int] | None],
    shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """綜合影片多影格的邊框偵測結果，估計穩健的全片共同邊框（避免單一暗幀過度裁切或誤切原片）。"""
    if not frame_boxes:
        return None
    h, w = shape
    n = len(frame_boxes)
    tops = [b[0] for b in frame_boxes if b is not None and b[0] > 0]
    bots = [h - b[1] for b in frame_boxes if b is not None and (h - b[1]) > 0]
    lefts = [b[2] for b in frame_boxes if b is not None and b[2] > 0]
    rights = [w - b[3] for b in frame_boxes if b is not None and (w - b[3]) > 0]

    min_frames_needed = 1 if n == 1 else max(2, int(math.ceil(n * 0.50)))

    def _side_trim(vals: list[int]) -> int:
        if len(vals) < min_frames_needed:
            return 0
        # 固定邊框在各影格中的真實厚度落在下分位數，可排除單幀暗場景造成的過度裁切
        return int(round(float(np.percentile(vals, 15))))

    t = _side_trim(tops)
    b = _side_trim(bots)
    l = _side_trim(lefts)
    r = _side_trim(rights)
    if (h - b - t) < max(64, int(h * 0.45)) or (w - r - l) < max(64, int(w * 0.45)):
        return None
    if (t + b) < max(3, int(round(h * 0.015))) and (l + r) < max(3, int(round(w * 0.015))):
        return None
    return (t, h - b, l, w - r)


def _probe_local_video(path: Path) -> tuple[float, float | None]:
    """確認檔案是實際影片容器，排除可能引用遠端媒體的播放清單。"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", *LOCAL_VIDEO_INPUT_OPTIONS, "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate,r_frame_rate,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, check=True,
    )
    metadata = json.loads(result.stdout)
    streams = metadata.get("streams", [])
    if not streams:
        raise ValueError("找不到影片影格。")
    stream = streams[0]
    rate = stream.get("avg_frame_rate")
    if rate in (None, "0/0", "0/1"):
        rate = stream.get("r_frame_rate")
    fps = float(Fraction(rate)) if rate and rate != "0/0" else 0.0
    raw_duration = stream.get("duration") or metadata.get("format", {}).get("duration")
    duration = float(raw_duration) if raw_duration and raw_duration != "N/A" else None
    return fps, duration


def _decode_sampled_frames(
    path: Path, frames: list[dict[str, Any]],
) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """循序解碼 vPDQ 指定的影格，每次只取出當前影格。"""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    frame_index = -1
    try:
        for frame in frames:
            while frame_index < frame["frame_number"]:
                if not cap.grab():
                    raise ValueError("無法讀取取樣影格。")
                frame_index += 1
            ok, bgr = cap.retrieve()
            if not ok or bgr is None:
                raise ValueError("無法解碼取樣影格。")
            yield frame, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _frame_crop_hashes(rgb: np.ndarray, prefix: str = "") -> dict[str, tuple[str, int]]:
    """用低頻指紋索引中心區域，先縮小影格以節省計算時間。"""
    height, width = rgb.shape[:2]
    if max(height, width) > _VIDEO_CROP_MAX_SIDE:
        scale = _VIDEO_CROP_MAX_SIDE / max(height, width)
        rgb = cv2.resize(
            rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    crops = {}
    for pct in _VIDEO_CROP_HASH_PCTS:
        hx, quality = compute_pdq_from_rgb(_center_crop_scale(rgb, pct / 100))
        if quality >= META_DEFAULT_QUALITY_THRESHOLD:
            crops[f"{prefix}{pct}"] = (hx, quality)
    return crops


def _add_frame_comparisons(
    path: Path,
    frames: list[dict[str, Any]],
    include_phash: bool,
    include_dihedral: bool,
    include_deborder: bool = True,
    include_crop_hashes: bool = False,
) -> bool:
    """先用均勻分布的少數影格估計固定邊框，再逐格建立需要的指紋。"""
    stable_box = None
    if include_deborder:
        indexes = np.linspace(0, len(frames) - 1, min(len(frames), _VIDEO_BORDER_SAMPLE_COUNT), dtype=int)
        boxes = []
        for _, rgb in _decode_sampled_frames(path, [frames[i] for i in indexes]):
            boxes.append(detect_border_box(rgb))
        stable_box = _estimate_video_border_box(boxes, rgb.shape[:2])

    detector = video_crop_features.create_detector() if include_crop_hashes else None
    if stable_box or include_phash or include_dihedral or include_crop_hashes:
        for frame, rgb in _decode_sampled_frames(path, frames):
            if include_phash:
                frame["phash_hex"] = compute_phash64_from_rgb(rgb)
            if include_dihedral:
                frame["dihedrals"] = [("original", frame["pdq_hex"])]
                frame["dihedrals"].extend(
                    (name, compute_pdq_from_rgb(variant)[0])
                    for name, variant in _pixel_dihedral_variants(rgb)[1:]
                )
            content = rgb
            if stable_box:
                content = crop_border_box(rgb, stable_box)
                if include_dihedral:
                    dihedrals, quality = compute_pdq_dihedral_pixel(content)
                    frame["deborder_pdq_hex"] = dihedrals[0][1]
                    frame["deborder_dihedrals"] = dihedrals
                else:
                    frame["deborder_pdq_hex"], quality = compute_pdq_from_rgb(content)
                frame["deborder_quality"] = quality

            if include_crop_hashes:
                crops = _frame_crop_hashes(rgb)
                if stable_box:
                    # 保留原畫面與去邊框的兩種裁切基準，兩者各自做內框確認。
                    crops.update(_frame_crop_hashes(content, "deborder_"))
                if crops:
                    frame["crop_hashes"] = crops
                features = video_crop_features.pack_frame(rgb, detector)
                if features:
                    frame["local_features"] = features
    return stable_box is not None


def _native_video_frames(path: Path, seconds_per_hash: float) -> list[dict[str, Any]]:
    # 分開載入 OpenCV 與 vPDQ 各自連結的 FFmpeg，避免兩份原生函式庫互相干擾。
    hash_code = """
import json
import sys
import vpdq

features = vpdq.computeHash(sys.argv[1], seconds_per_hash=float(sys.argv[2]), thread_count=2)
frames = [
    {"frame_number": f.frame_number, "timestamp_s": round(f.timestamp, 3),
     "quality": f.quality, "pdq_hex": f.hex}
    for f in features
]
print(json.dumps(frames))
"""
    command = [sys.executable, "-c", hash_code, str(path), str(seconds_per_hash)]
    if sys.platform == "darwin":
        command = ["/usr/bin/sandbox-exec", "-p", "(version 1) (allow default) (deny network*)", *command]
    output = subprocess.run(command, capture_output=True, check=True)
    return json.loads(output.stdout)


def extract_video_vpdq(
    video_path: Path,
    seconds_per_hash: float = DEFAULT_SECONDS_PER_HASH,
    prune_distance: int = 0,
    include_phash: bool = False,
    include_dihedral: bool = False,
    include_deborder: bool = True,
    quality_threshold: int = META_DEFAULT_QUALITY_THRESHOLD,
    include_crop_hashes: bool = False,
) -> dict[str, Any]:
    """以 Meta 官方 C++ vPDQ 抽取影格指紋、品質與時間點（支援並列自動去邊框）。"""
    if not VPDQ_AVAILABLE:
        raise VpdqUnavailableError(VPDQ_MISSING_MESSAGE)
    video_path = video_path.resolve()
    src_fps, duration_s = _probe_local_video(video_path)
    features = _native_video_frames(video_path, seconds_per_hash)
    if not features:
        raise ValueError("影片內沒有可用影格。")

    features.sort(key=lambda feature: feature["frame_number"])
    frames: list[dict[str, Any]] = []
    for feature in features:
        if (prune_distance > 0 and frames
                and hamming_distance_hex(feature["pdq_hex"], frames[-1]["pdq_hex"]) <= prune_distance):
            continue
        frames.append(feature)
    debordered = False
    if include_phash or include_dihedral or include_deborder or include_crop_hashes:
        debordered = _add_frame_comparisons(
            video_path, frames, include_phash, include_dihedral, include_deborder=include_deborder,
            include_crop_hashes=include_crop_hashes,
        )

    qualities = [max(f["quality"], int(f.get("deborder_quality", 0))) for f in frames]
    return {
        "duration_s": round(max(duration_s or 0.0, features[-1]["timestamp_s"]), 3),
        "source_fps": round(src_fps, 3),
        "seconds_per_hash": float(seconds_per_hash),
        "prune_distance": int(prune_distance),
        "total_sampled": len(features),
        "pruned_count": len(features) - len(frames),
        "fingerprint_count": len(frames),
        "high_quality_count": sum(q >= quality_threshold for q in qualities),
        "quality_min": min(qualities),
        "quality_max": max(qualities),
        "quality_avg": round(sum(qualities) / len(qualities), 1),
        "debordered": debordered,
        "frames": frames,
    }


def build_fingerprint_entry(
    file_path: Path,
    orig_filename: str,
    seconds_per_hash: float = DEFAULT_SECONDS_PER_HASH,
    prune_distance: int = 0,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """對單一照片或影片計算不可還原指紋項目（不保留原始檔與縮圖）。"""
    ext = file_path.suffix.lower()
    entry_id = f"fp_{uuid.uuid4().hex[:10]}"
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if ext in IMAGE_EXTS:
        rgb = load_image_rgb(file_path, tmp_dir=tmp_dir)
        regions, debordered = build_image_region_hashes(rgb, check_dihedral=False)
        primary = regions[0]
        pdq_hex = primary["pdq_hex"]
        quality = primary["quality"]
        best_q = max(r["quality"] for r in regions)
        orb_raw = photo_orb_features.pack_features(photo_orb_features.extract_features(rgb))
        orb_count = photo_orb_features.feature_count(orb_raw)
        return {
            "id": entry_id,
            "orig_filename": orig_filename,
            "media_type": "image",
            "algorithm": "PDQ",
            "signal_type": "HASH_PDQ",
            "created_at": created_at,
            "fingerprint_count": 1,
            "region_count": len(regions),
            "debordered": debordered,
            "high_quality_count": 1 if best_q >= META_DEFAULT_QUALITY_THRESHOLD else 0,
            "quality": quality,
            "pdq_hex": pdq_hex,
            "regions": regions,
            "has_orb2_features": bool(orb_raw),
            "orb2_point_count": orb_count,
            **({"local_features": orb_raw} if orb_raw else {}),
            "duration_s": None,
            "seconds_per_hash": None,
            "frames": [
                {
                    "frame_number": 0,
                    "timestamp_s": 0.0,
                    "quality": quality,
                    "pdq_hex": pdq_hex,
                    "regions": regions,
                }
            ],
        }

    if ext in VIDEO_EXTS:
        vpdq = extract_video_vpdq(
            file_path,
            seconds_per_hash=seconds_per_hash,
            prune_distance=prune_distance,
            include_deborder=True,
            include_crop_hashes=True,
        )
        return {
            "id": entry_id,
            "orig_filename": orig_filename,
            "media_type": "video",
            "algorithm": "vPDQ",
            "signal_type": "HASH_VPDQ",
            "created_at": created_at,
            "fingerprint_count": vpdq["fingerprint_count"],
            "crop_region_count": sum(len(frame.get("crop_hashes", {})) for frame in vpdq["frames"]),
            "local_point_count": sum(len(frame.get("local_features", b"")) // video_crop_features.POINT_BYTES
                                     for frame in vpdq["frames"]),
            "high_quality_count": vpdq["high_quality_count"],
            "quality": int(round(vpdq["quality_avg"])),
            "quality_min": vpdq["quality_min"],
            "quality_max": vpdq["quality_max"],
            "debordered": vpdq["debordered"],
            "pdq_hex": vpdq["frames"][0]["pdq_hex"] if vpdq["frames"] else None,
            "duration_s": vpdq["duration_s"],
            "source_fps": vpdq["source_fps"],
            "seconds_per_hash": vpdq["seconds_per_hash"],
            "prune_distance": vpdq["prune_distance"],
            "frames": vpdq["frames"],
        }

    raise ValueError(f"不支援的檔案格式：{ext}")


def _merge_video_matches(
    matched_frames: list[dict[str, Any]],
    gap_s: float = 2.6,
    use_target_time: bool = False,
) -> list[dict[str, Any]]:
    """將相近時間點的影片命中幀合併為易讀的時間區段。"""
    if not matched_frames:
        return []
    time_key = "target_timestamp_s" if use_target_time else "query_timestamp_s"
    ordered = sorted(matched_frames, key=lambda x: (x[time_key], x["target_timestamp_s"]))
    segments: list[dict[str, Any]] = []
    cur = [ordered[0]]
    for item in ordered[1:]:
        prev = cur[-1]
        if (item[time_key] - prev[time_key]) <= gap_s:
            cur.append(item)
        else:
            segments.append(_summarize_segment(cur))
            cur = [item]
    segments.append(_summarize_segment(cur))
    return segments


def _summarize_segment(items: list[dict[str, Any]]) -> dict[str, Any]:
    q_ts = [x["query_timestamp_s"] for x in items]
    t_ts = [x["target_timestamp_s"] for x in items]
    dists = [x["distance"] for x in items]
    best = min(items, key=lambda x: x["distance"])
    return {
        "query_start_s": round(min(q_ts), 2),
        "query_end_s": round(max(q_ts), 2),
        "target_start_s": round(min(t_ts), 2),
        "target_end_s": round(max(t_ts), 2),
        "frame_count": len(items),
        "min_distance": int(min(dists)),
        "avg_distance": round(sum(dists) / len(dists), 1),
        "best_orientation": best["orientation"],
        "best_orientation_label": ORIENTATION_LABELS.get(best["orientation"], best["orientation"]),
    }


def _frame_full_variants(
    frame: dict[str, Any],
    quality_threshold: int,
    check_dihedral: bool,
    include_deborder: bool = True,
) -> list[dict[str, Any]]:
    """取出單一影格或圖片中符合品質門檻的全圖變體（原圖與去邊框版）。"""
    variants: list[dict[str, Any]] = []
    if frame.get("quality", 0) >= quality_threshold and frame.get("pdq_hex"):
        dih = frame.get("dihedrals") if (check_dihedral and frame.get("dihedrals")) else [("original", frame["pdq_hex"])]
        variants.append({"source": "full", "quality": frame["quality"], "pdq_hex": frame["pdq_hex"], "dihedrals": dih})
    if include_deborder:
        # 影片影格使用 deborder_pdq_hex；照片則可從 regions 中取 full_deborder
        deb_hex = frame.get("deborder_pdq_hex")
        deb_q = int(frame.get("deborder_quality", 0))
        if deb_hex and deb_q >= quality_threshold:
            deb_dih = (
                frame.get("deborder_dihedrals")
                if (check_dihedral and frame.get("deborder_dihedrals"))
                else [("original", deb_hex)]
            )
            variants.append({"source": "deborder", "quality": deb_q, "pdq_hex": deb_hex, "dihedrals": deb_dih})
        elif frame.get("regions"):
            for reg in frame["regions"]:
                if reg.get("name") == "full_deborder" and reg.get("quality", 0) >= quality_threshold:
                    r_dih = (
                        reg.get("dihedrals")
                        if (check_dihedral and reg.get("dihedrals"))
                        else [("original", reg["pdq_hex"])]
                    )
                    variants.append({"source": "deborder", "quality": reg["quality"], "pdq_hex": reg["pdq_hex"], "dihedrals": r_dih})
                    break
    return variants


def _regions_from_frame(frame: dict[str, Any], check_dihedral: bool) -> list[dict[str, Any]]:
    regions = frame.get("regions")
    if isinstance(regions, list) and regions:
        return regions
    dih = frame.get("dihedrals") if (check_dihedral and frame.get("dihedrals")) else [("original", frame["pdq_hex"])]
    return [
        {
            "kind": "full",
            "name": "full_orig",
            "quality": int(frame.get("quality", 0)),
            "pdq_hex": frame["pdq_hex"],
            "dihedrals": dih,
        }
    ]


def match_image_regions(
    query_frame: dict[str, Any],
    target_frame: dict[str, Any],
    entry: dict[str, Any],
    *,
    distance_threshold: int = META_DEFAULT_DISTANCE_THRESHOLD,
    quality_threshold: int = META_DEFAULT_QUALITY_THRESHOLD,
    check_dihedral: bool = True,
    region_mode: str = DEFAULT_REGION_MODE,
    region_strict_threshold: int = DEFAULT_REGION_STRICT_THRESHOLD,
    min_region_consensus: int = DEFAULT_REGION_CONSENSUS_MIN,
) -> dict[str, Any]:
    """圖片對圖片的多尺度／多區塊與去邊框比對。"""
    q_regs_all = _regions_from_frame(query_frame, check_dihedral)
    t_regs_all = _regions_from_frame(target_frame, False)

    if region_mode == "full_only":
        q_regs_all = [r for r in q_regs_all if r.get("name") == "full_orig"]
        t_regs_all = [r for r in t_regs_all if r.get("name") == "full_orig"]
    elif region_mode == "deborder_only":
        q_regs_all = [r for r in q_regs_all if r.get("kind") == "full"]
        t_regs_all = [r for r in t_regs_all if r.get("kind") == "full"]

    q_valid = [r for r in q_regs_all if int(r.get("quality", 0)) >= quality_threshold]
    t_valid = [r for r in t_regs_all if int(r.get("quality", 0)) >= quality_threshold]

    if not q_valid or not t_valid:
        return {
            "entry_id": entry["id"],
            "entry_media_type": entry["media_type"],
            "matched": False,
            "min_distance": None,
            "full_distance": None,
            "best_orientation": "original",
            "best_orientation_label": ORIENTATION_LABELS["original"],
            "match_source": "none",
            "match_detail": "品質不足，無法判定",
            "consensus_blocks": 0,
            "matched_frame_count": 0,
            "query_valid_frames": 0,
            "target_valid_frames": 0,
            "query_match_percent": 0.0,
            "target_match_percent": 0.0,
            "matched_frames": [],
            "matched_segments": [],
            "low_quality_warning": True,
        }

    use_dih = check_dihedral and all("dihedrals" in r and r["dihedrals"] for r in q_valid)
    orient_names = [pair[0] for pair in q_valid[0]["dihedrals"]] if use_dih else ["original"]
    n_o = len(orient_names)
    n_q = len(q_valid)
    n_t = len(t_valid)
    t_hexes = [r["pdq_hex"] for r in t_valid]

    d_all = np.empty((n_o, n_q, n_t), dtype=np.uint16)
    if use_dih:
        for o_idx in range(n_o):
            qh = [r["dihedrals"][o_idx][1] for r in q_valid]
            d_all[o_idx] = hamming_distance_matrix(qh, t_hexes)
    else:
        qh = [r["pdq_hex"] for r in q_valid]
        d_all[0] = hamming_distance_matrix(qh, t_hexes)

    q_is_full = np.array([r.get("kind") == "full" for r in q_valid], dtype=bool)
    t_is_full = np.array([r.get("kind") == "full" for r in t_valid], dtype=bool)
    q_names = [r.get("name", "") for r in q_valid]
    t_names = [r.get("name", "") for r in t_valid]

    # 1) 全圖（原圖與去邊框全圖）最小距離
    full_min = PDQ_BITS + 1
    full_best = (0, 0, 0)
    if q_is_full.any() and t_is_full.any():
        full_mask = q_is_full[:, None] & t_is_full[None, :]
        masked_full = np.where(full_mask[None, :, :], d_all, PDQ_BITS + 1)
        flat_idx = int(np.argmin(masked_full))
        fo, fq, ft = np.unravel_index(flat_idx, masked_full.shape)
        full_min = int(masked_full[fo, fq, ft])
        full_best = (int(fo), int(fq), int(ft))

    # 2) 所有區塊與中心裁切區塊最小距離
    flat_any = int(np.argmin(d_all))
    ao, aq, at = np.unravel_index(flat_any, d_all.shape)
    any_min = int(d_all[ao, aq, at])
    any_best = (int(ao), int(aq), int(at))

    # 僅限中心區塊或全圖對中心區塊之最小距離（避免單一 3×3 角落網格因共用固定房間背景而誤配）
    q_is_fc = np.array([r.get("kind") in ("full", "center") for r in q_valid], dtype=bool)
    t_is_fc = np.array([r.get("kind") in ("full", "center") for r in t_valid], dtype=bool)
    center_min = PDQ_BITS + 1
    center_best = any_best
    if q_is_fc.any() and t_is_fc.any():
        fc_mask = q_is_fc[:, None] & t_is_fc[None, :]
        masked_fc = np.where(fc_mask[None, :, :], d_all, PDQ_BITS + 1)
        flat_fc = int(np.argmin(masked_fc))
        co, cq, ct = np.unravel_index(flat_fc, masked_fc.shape)
        center_min = int(masked_fc[co, cq, ct])
        center_best = (int(co), int(cq), int(ct))

    # 3) 同方向多區塊共識：單一方向下 min(命中的獨立查詢區塊數, 命中的獨立目標區塊數)
    best_consensus = 0
    best_consensus_o = int(ao)
    best_consensus_dist = any_min
    for o_idx in range(n_o):
        hits = d_all[o_idx] <= distance_threshold
        if hits.any():
            c = min(int(hits.any(axis=1).sum()), int(hits.any(axis=0).sum()))
            o_min = int(d_all[o_idx][hits].min())
            if c > best_consensus or (c == best_consensus and o_min < best_consensus_dist):
                best_consensus = c
                best_consensus_o = o_idx
                best_consensus_dist = o_min

    # 依指定模式判定
    matched = False
    match_source = "none"
    match_detail = "未達命中條件"
    chosen_dist = any_min if region_mode not in ("full_only", "deborder_only") else full_min
    chosen_o, chosen_q, chosen_t = any_best if region_mode not in ("full_only", "deborder_only") else full_best

    if full_min <= distance_threshold:
        matched = True
        chosen_dist = full_min
        chosen_o, chosen_q, chosen_t = full_best
        if q_names[chosen_q] == "full_deborder" or t_names[chosen_t] == "full_deborder":
            match_source = "deborder"
            match_detail = f"自動去邊框全圖命中（距離 {full_min}）"
        else:
            match_source = "full"
            match_detail = f"原圖全圖命中（距離 {full_min}）"
    elif region_mode == "any_region" and any_min <= distance_threshold:
        matched = True
        match_source = "region_any"
        match_detail = f"區塊命中（{q_names[aq]} ↔ {t_names[at]}，距離 {any_min}）"
    elif region_mode == "region_strict" and any_min <= region_strict_threshold:
        matched = True
        match_source = "region_strict"
        match_detail = f"嚴格區塊門檻命中（≤{region_strict_threshold}，{q_names[aq]} ↔ {t_names[at]}，距離 {any_min}）"
    elif region_mode == "consensus_only" and best_consensus >= min_region_consensus:
        matched = True
        chosen_dist = best_consensus_dist
        chosen_o = best_consensus_o
        match_source = "region_consensus"
        match_detail = f"同方向 {best_consensus} 區塊共識命中（距離 {best_consensus_dist}）"
    elif region_mode == "consensus_or_strict":
        if best_consensus >= min_region_consensus:
            matched = True
            chosen_dist = best_consensus_dist
            chosen_o = best_consensus_o
            match_source = "region_consensus"
            match_detail = f"同方向 {best_consensus} 區塊共識命中（距離 {best_consensus_dist}）"
        elif center_min <= region_strict_threshold:
            matched = True
            chosen_dist = center_min
            chosen_o, chosen_q, chosen_t = center_best
            match_source = "region_strict"
            match_detail = f"高信心中心區塊命中（≤{region_strict_threshold}，{q_names[chosen_q]} ↔ {t_names[chosen_t]}，距離 {center_min}）"

    best_orient = orient_names[chosen_o]
    orig_full_dist = None
    if q_valid[0].get("name") == "full_orig" and t_valid[0].get("name") == "full_orig":
        orig_full_dist = int(d_all[0, 0, 0])

    return {
        "entry_id": entry["id"],
        "entry_media_type": entry["media_type"],
        "matched": matched,
        "min_distance": int(chosen_dist) if chosen_dist <= PDQ_BITS else None,
        "full_distance": int(full_min) if full_min <= PDQ_BITS else None,
        "original_distance": orig_full_dist,
        "best_orientation": best_orient,
        "best_orientation_label": ORIENTATION_LABELS.get(best_orient, best_orient),
        "match_source": match_source,
        "match_detail": match_detail,
        "consensus_blocks": best_consensus,
        "matched_region_pair": (q_names[chosen_q], t_names[chosen_t]),
        "matched_frame_count": 1 if matched else 0,
        "query_valid_frames": 1,
        "target_valid_frames": 1,
        "query_match_percent": 100.0 if matched else 0.0,
        "target_match_percent": 100.0 if matched else 0.0,
        "matched_frames": [],
        "matched_segments": [],
        "low_quality_warning": False,
    }


def _match_video_crops(
    query_frame: dict[str, Any],
    target_frames: list[dict[str, Any]],
    distance_threshold: int,
    quality_threshold: int,
    strict_threshold: int,
    include_deborder: bool,
    check_dihedral: bool,
) -> list[dict[str, Any]]:
    """截圖的全圖和對應內框須在同一影格、同一方向下各自通過門檻。"""
    queries = query_frame.get("video_crop_queries", [])
    if not queries:
        return []
    hits: dict[int, dict[str, Any]] = {}
    prefixes = ("", "deborder_") if include_deborder else ("",)
    for pct in _VIDEO_CROP_PCTS:
        targets = []
        for frame in target_frames:
            hashes = frame.get("crop_hashes", {})
            for prefix in prefixes:
                anchor = hashes.get(f"{prefix}{pct}")
                inset = hashes.get(f"{prefix}{pct - _VIDEO_CROP_INSET}")
                if (anchor and inset and anchor[0] != inset[0]
                        and min(anchor[1], inset[1]) >= quality_threshold):
                    targets.append((frame, anchor, inset, bool(prefix)))
        if not targets:
            continue
        anchor_hashes = [anchor[0] for _, anchor, _, _ in targets]
        for is_debordered, full, insets in queries:
            if is_debordered and not include_deborder:
                continue
            full_variants, full_quality = full
            inset_variants, inset_quality = insets[pct]
            if min(full_quality, inset_quality) < quality_threshold:
                continue
            if not check_dihedral:
                full_variants = full_variants[:1]
            distances = hamming_distance_matrix([hx for _, hx in full_variants], anchor_hashes)
            for orient_idx, target_idx in zip(*np.nonzero(distances <= min(distance_threshold, strict_threshold))):
                orientation, query_hash = full_variants[orient_idx]
                _, inset_query_hash = inset_variants[orient_idx]
                frame, anchor, inset, target_debordered = targets[target_idx]
                inset_distance = hamming_distance_hex(inset_query_hash, inset[0])
                if query_hash == inset_query_hash or inset_distance > distance_threshold:
                    continue
                distance = int(distances[orient_idx, target_idx])
                frame_number = frame["frame_number"]
                previous = hits.get(frame_number)
                if previous and (previous["distance"], previous["confirmation_distance"]) <= (distance, inset_distance):
                    continue
                hits[frame_number] = {
                    "query_frame": query_frame["frame_number"],
                    "query_timestamp_s": query_frame["timestamp_s"],
                    "query_quality": full_quality,
                    "target_frame": frame_number,
                    "target_timestamp_s": frame["timestamp_s"],
                    "target_quality": anchor[1],
                    "distance": distance,
                    "confirmation_distance": inset_distance,
                    "crop_percent": pct,
                    "orientation": orientation,
                    "orientation_label": ORIENTATION_LABELS[orientation],
                    "debordered": is_debordered or target_debordered,
                }
    return sorted(hits.values(), key=lambda hit: hit["target_timestamp_s"])


def _match_video_offset(
    query_frame: dict[str, Any],
    target_frames: list[dict[str, Any]],
    quality_threshold: int,
    include_deborder: bool,
) -> list[dict[str, Any]]:
    queries = query_frame.get("video_offset_queries", [])
    if not queries:
        return []
    frames = [frame for frame in target_frames if frame.get("local_features") and
              max(frame["quality"], frame.get("deborder_quality", 0) if include_deborder else 0) >= quality_threshold]
    payloads = [frame["local_features"] for frame in frames]
    hits: dict[int, dict[str, Any]] = {}
    for debordered, query_quality, points in queries:
        if query_quality < quality_threshold or (debordered and not include_deborder):
            continue
        for index, inliers, distance in video_crop_features.match_frames(points, payloads):
            frame = frames[index]
            previous = hits.get(index)
            if previous and (previous["local_inliers"], -previous["distance"]) >= (inliers, -distance):
                continue
            hits[index] = {
                "query_frame": query_frame["frame_number"],
                "query_timestamp_s": query_frame["timestamp_s"],
                "query_quality": query_quality,
                "target_frame": frame["frame_number"],
                "target_timestamp_s": frame["timestamp_s"],
                "target_quality": frame["quality"],
                "distance": distance,
                "local_inliers": inliers,
                "orientation": "original",
                "orientation_label": ORIENTATION_LABELS["original"],
                "debordered": debordered,
            }
    return sorted(hits.values(), key=lambda hit: hit["target_timestamp_s"])


def match_fingerprint_frames(
    query_media_type: str,
    query_frames: list[dict[str, Any]],
    entry: dict[str, Any],
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    min_video_match_frames: int,
    region_mode: str = DEFAULT_REGION_MODE,
    region_strict_threshold: int = DEFAULT_REGION_STRICT_THRESHOLD,
    min_region_consensus: int = DEFAULT_REGION_CONSENSUS_MIN,
    include_video_deborder: bool = True,
) -> dict[str, Any]:
    """比對可疑檔案（照片或影片）與指紋清單中的單一項目。"""
    target_frames_all = entry.get("frames") or []
    if not target_frames_all and entry.get("pdq_hex"):
        target_frames_all = [
            {
                "frame_number": 0,
                "timestamp_s": 0.0,
                "quality": int(entry.get("quality", 100)),
                "pdq_hex": entry["pdq_hex"],
                **({"regions": entry["regions"]} if entry.get("regions") else {}),
            }
        ]

    # 照片 vs 照片：走多尺度／多區塊與自動去邊框比對
    if query_media_type == "image" and entry["media_type"] == "image" and query_frames and target_frames_all:
        return match_image_regions(
            query_frames[0],
            target_frames_all[0],
            entry,
            distance_threshold=distance_threshold,
            quality_threshold=quality_threshold,
            check_dihedral=check_dihedral,
            region_mode=region_mode,
            region_strict_threshold=region_strict_threshold,
            min_region_consensus=min_region_consensus,
        )

    result = _match_full_frames(
        query_media_type, query_frames, entry, target_frames_all,
        distance_threshold, quality_threshold, check_dihedral, min_video_match_frames, include_video_deborder,
    )
    if (result["matched"] or query_media_type != "image" or entry["media_type"] != "video"
            or not query_frames or region_mode in ("full_only", "deborder_only")):
        return result
    hits = _match_video_crops(
        query_frames[0], target_frames_all, distance_threshold, quality_threshold,
        region_strict_threshold, include_video_deborder, check_dihedral,
    )
    if hits:
        best = min(hits, key=lambda hit: (hit["distance"], hit["confirmation_distance"]))
        details = {
            "match_source": "region_consensus",
            "match_detail": f"截圖與 {best['crop_percent']}% 中心區域及內框皆命中"
                            f"（距離 {best['distance']}／{best['confirmation_distance']}）",
            "consensus_blocks": 2,
        }
    else:
        hits = _match_video_offset(query_frames[0], target_frames_all, quality_threshold, include_video_deborder)
        if not hits:
            return result
        best = max(hits, key=lambda hit: (hit["local_inliers"], -hit["distance"]))
        details = {
            "match_source": "local_geometry",
            "match_detail": f"偏移裁切命中（{best['local_inliers']} 組局部特徵空間對齊）",
            "local_inliers": best["local_inliers"],
            "distance_bits": video_crop_features.DESCRIPTOR_BITS,
        }

    gap_s = max(2.6, float(entry.get("seconds_per_hash") or LEGACY_SECONDS_PER_HASH) * 2.6)
    # 截圖的查詢時間皆相同，依已知影片時間分段。
    result.update(
        matched=True,
        full_distance=result["min_distance"],
        min_distance=best["distance"],
        best_orientation=best["orientation"],
        best_orientation_label=best["orientation_label"],
        matched_frame_count=len(hits),
        query_valid_frames=1,
        target_valid_frames=max(result["target_valid_frames"], len(hits)),
        query_match_percent=100.0,
        target_match_percent=round(100.0 * len(hits) / max(result["target_valid_frames"], len(hits)), 1),
        matched_frames=hits[:60],
        matched_segments=_merge_video_matches(hits, gap_s=gap_s, use_target_time=True),
        low_quality_warning=False,
        **details,
    )
    return result


def _match_full_frames(
    query_media_type: str,
    query_frames: list[dict[str, Any]],
    entry: dict[str, Any],
    target_frames_all: list[dict[str, Any]],
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    min_video_match_frames: int,
    include_video_deborder: bool,
) -> dict[str, Any]:
    """比對影片相關的全畫面，並列原圖及去邊框版本。"""
    q_valid_pairs: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for f in query_frames:
        vs = _frame_full_variants(f, quality_threshold, check_dihedral, include_deborder=include_video_deborder)
        if vs:
            q_valid_pairs.append((f, vs))

    t_valid_pairs: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for f in target_frames_all:
        vs = _frame_full_variants(f, quality_threshold, False, include_deborder=include_video_deborder)
        if vs:
            t_valid_pairs.append((f, vs))

    if not q_valid_pairs or not t_valid_pairs:
        return {
            "entry_id": entry["id"],
            "entry_media_type": entry["media_type"],
            "matched": False,
            "min_distance": None,
            "best_orientation": "original",
            "best_orientation_label": ORIENTATION_LABELS["original"],
            "match_source": "none",
            "match_detail": "品質不足，無法判定",
            "matched_frame_count": 0,
            "query_valid_frames": len(q_valid_pairs),
            "target_valid_frames": len(t_valid_pairs),
            "query_match_percent": 0.0,
            "target_match_percent": 0.0,
            "matched_frames": [],
            "matched_segments": [],
            "low_quality_warning": True,
        }

    q_valid = [pair[0] for pair in q_valid_pairs]
    t_valid = [pair[0] for pair in t_valid_pairs]
    n_q = len(q_valid)
    n_t = len(t_valid)

    # 展開所有有效全圖變體，保留每個目標影格在陣列中的起點。
    t_flat_hexes: list[str] = []
    t_flat_frame_idx: list[int] = []
    t_flat_is_deb: list[bool] = []
    t_offsets: list[int] = []
    for ti, (_, vs) in enumerate(t_valid_pairs):
        t_offsets.append(len(t_flat_hexes))
        for v in vs:
            t_flat_hexes.append(v["pdq_hex"])
            t_flat_frame_idx.append(ti)
            t_flat_is_deb.append(v["source"] == "deborder")

    orient_names = [pair[0] for pair in PIXEL_DIHEDRAL_SPECS] if check_dihedral else ["original"]
    orient_to_idx = {name: idx for idx, name in enumerate(orient_names)}

    q_flat_by_orient: dict[int, list[tuple[int, str, bool]]] = {idx: [] for idx in range(len(orient_names))}
    for qi, (_, vs) in enumerate(q_valid_pairs):
        for v in vs:
            is_deb = v["source"] == "deborder"
            for o_name, hx in v["dihedrals"]:
                o_idx = orient_to_idx.get(o_name, 0)
                q_flat_by_orient[o_idx].append((qi, hx, is_deb))

    # 分批計算，僅保留每個影格的最近距離，避免四倍取樣時累積整張配對矩陣。
    min_per_q = np.full(n_q, PDQ_BITS + 1, dtype=np.uint16)
    argmin_per_q = np.zeros(n_q, dtype=np.int32)
    orient_per_q = np.zeros(n_q, dtype=np.uint8)
    deborder_per_q = np.zeros(n_q, dtype=bool)
    min_per_t = np.full(n_t, PDQ_BITS + 1, dtype=np.uint16)
    photo_to_video = query_media_type == "image" and entry["media_type"] == "video"
    if photo_to_video:
        photo_distances = np.full(n_t, PDQ_BITS + 1, dtype=np.uint16)
        photo_orientations = np.zeros(n_t, dtype=np.uint8)
        photo_debordered = np.zeros(n_t, dtype=bool)
    t_idx_arr = np.asarray(t_flat_frame_idx, dtype=np.int32)
    t_deb_arr = np.asarray(t_flat_is_deb, dtype=bool)
    t_arr = np.stack([hex_to_bytes(hx) for hx in t_flat_hexes])
    batch_size = max(1, 262_144 // len(t_arr))

    for o_idx, items in q_flat_by_orient.items():
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            q_arr = np.stack([hex_to_bytes(hx) for _, hx, _ in batch])
            distances = _hamming_distance_bytes(q_arr, t_arr)
            column_min = np.minimum.reduceat(distances.min(axis=0), t_offsets)
            np.minimum(min_per_t, column_min, out=min_per_t)
            for row, best_col, (qi, _, q_is_deb) in zip(distances, distances.argmin(axis=1), batch):
                ti = t_idx_arr[best_col]
                distance = row[best_col]
                if (distance, ti) < (min_per_q[qi], argmin_per_q[qi]):
                    min_per_q[qi] = distance
                    argmin_per_q[qi] = ti
                    orient_per_q[qi] = o_idx
                    deborder_per_q[qi] = q_is_deb or t_deb_arr[best_col]
                if photo_to_video and qi == 0:
                    per_target = np.minimum.reduceat(row, t_offsets)
                    improved = per_target < photo_distances
                    photo_distances[improved] = per_target[improved]
                    photo_orientations[improved] = o_idx
                    # 每個目標最多兩個全圖變體，原圖同距時優先。
                    used_deborder = q_is_deb | t_deb_arr[t_offsets] | (per_target < row[t_offsets])
                    photo_debordered[improved] = used_deborder[improved]

    overall_min_dist = int(min_per_q.min())
    best_q_idx = int(min_per_q.argmin())
    best_orient = orient_names[int(orient_per_q[best_q_idx])]
    any_deborder_hit = False

    matched_frames: list[dict[str, Any]] = []
    for qi in range(len(q_valid)):
        d = int(min_per_q[qi])
        if d <= distance_threshold:
            ti = int(argmin_per_q[qi])
            orient = orient_names[int(orient_per_q[qi])]
            used_deb = bool(deborder_per_q[qi])
            if used_deb:
                any_deborder_hit = True
            matched_frames.append(
                {
                    "query_frame": q_valid[qi]["frame_number"],
                    "query_timestamp_s": q_valid[qi]["timestamp_s"],
                    "query_quality": max(q_valid[qi]["quality"], int(q_valid[qi].get("deborder_quality", 0))),
                    "target_frame": t_valid[ti]["frame_number"],
                    "target_timestamp_s": t_valid[ti]["timestamp_s"],
                    "target_quality": max(t_valid[ti]["quality"], int(t_valid[ti].get("deborder_quality", 0))),
                    "distance": d,
                    "orientation": orient,
                    "orientation_label": ORIENTATION_LABELS.get(orient, orient),
                    "debordered": used_deb,
                }
            )

    q_matched_cnt = len(matched_frames)
    t_matched_cnt = int(np.count_nonzero(min_per_t <= distance_threshold))
    q_match_pct = round(100.0 * q_matched_cnt / len(q_valid), 1)
    t_match_pct = round(100.0 * t_matched_cnt / len(t_valid), 1)

    if query_media_type == "video" and entry["media_type"] == "video":
        is_matched = min(q_matched_cnt, t_matched_cnt) >= min_video_match_frames
    else:
        is_matched = q_matched_cnt >= 1

    if photo_to_video:
        photo_video_hits: list[dict[str, Any]] = []
        for ti in range(len(t_valid)):
            d = int(photo_distances[ti])
            if d <= distance_threshold:
                orient = orient_names[int(photo_orientations[ti])]
                used_deb = bool(photo_debordered[ti])
                if used_deb:
                    any_deborder_hit = True
                photo_video_hits.append(
                    {
                        "query_frame": 0,
                        "query_timestamp_s": 0.0,
                        "query_quality": q_valid[0]["quality"],
                        "target_frame": t_valid[ti]["frame_number"],
                        "target_timestamp_s": t_valid[ti]["timestamp_s"],
                        "target_quality": max(t_valid[ti]["quality"], int(t_valid[ti].get("deborder_quality", 0))),
                        "distance": d,
                        "orientation": orient,
                        "orientation_label": ORIENTATION_LABELS.get(orient, orient),
                        "debordered": used_deb,
                    }
                )
        matched_frames = photo_video_hits
        q_matched_cnt = 1 if photo_video_hits else 0
        q_match_pct = 100.0 if photo_video_hits else 0.0

    gap_s = max(2.6, float(entry.get("seconds_per_hash") or LEGACY_SECONDS_PER_HASH) * 2.6)
    matched_segments = _merge_video_matches(
        matched_frames, gap_s=gap_s, use_target_time=query_media_type == "image",
    ) if (
        query_media_type == "video" or entry["media_type"] == "video"
    ) else []

    match_source = "none"
    match_detail = "未達命中條件"
    if is_matched:
        match_source = "deborder" if any_deborder_hit else "full"
        match_detail = (
            f"含去邊框影格命中（最近距離 {overall_min_dist}）"
            if any_deborder_hit
            else f"影格命中（最近距離 {overall_min_dist}）"
        )

    return {
        "entry_id": entry["id"],
        "entry_media_type": entry["media_type"],
        "matched": is_matched,
        "min_distance": overall_min_dist,
        "best_orientation": best_orient,
        "best_orientation_label": ORIENTATION_LABELS.get(best_orient, best_orient),
        "match_source": match_source,
        "match_detail": match_detail,
        "matched_frame_count": len(matched_frames),
        "query_valid_frames": len(q_valid),
        "target_valid_frames": len(t_valid),
        "query_match_percent": q_match_pct,
        "target_match_percent": t_match_pct,
        "matched_frames": matched_frames[:60],  # 避免前端 payload 過大
        "matched_segments": matched_segments,
        "low_quality_warning": False,
    }


def image_query_frame(
    rgb: np.ndarray,
    check_dihedral: bool,
    *,
    include_regions: bool = True,
    include_deborder: bool = True,
    center_scales: tuple[float, ...] = DEFAULT_CENTER_SCALES,
    include_grid2: bool = True,
    include_grid3: bool = True,
    include_video_crops: bool = False,
    include_video_offset: bool = False,
    use_dct_dihedral: bool = False,
) -> dict[str, Any]:
    dihedral_fn = compute_pdq_dihedral_dct if use_dct_dihedral else compute_pdq_dihedral_pixel
    if include_regions:
        regions, debordered = build_image_region_hashes(
            rgb,
            check_dihedral=check_dihedral,
            include_deborder=include_deborder,
            center_scales=center_scales,
            include_grid2=include_grid2,
            include_grid3=include_grid3,
            use_dct_dihedral=use_dct_dihedral,
        )
        primary = regions[0]
        frame = {
            "frame_number": 0,
            "timestamp_s": 0.0,
            "quality": primary["quality"],
            "pdq_hex": primary["pdq_hex"],
            "dihedrals": primary.get("dihedrals", [("original", primary["pdq_hex"])]),
            "regions": regions,
            "debordered": debordered,
        }
        if include_video_crops or include_video_offset:
            sources = [(False, rgb, primary)]
            if debordered:
                box = detect_border_box(rgb)
                if box is not None:
                    border_region = next(region for region in regions if region["name"] == "full_deborder")
                    sources.append((True, crop_border_box(rgb, box), border_region))
            if include_video_crops:
                frame["video_crop_queries"] = _video_crop_queries(
                    sources, check_dihedral, use_dct_dihedral=use_dct_dihedral,
                )
            if include_video_offset:
                detector = video_crop_features.create_detector(query=True)
                frame["video_offset_queries"] = [
                    (trimmed, region["quality"], points)
                    for trimmed, content, region in sources
                    if (points := video_crop_features.extract_points(content, detector)) is not None
                ]
        return frame
    if check_dihedral:
        dihedrals, quality = dihedral_fn(rgb)
        pdq_hex = dihedrals[0][1]
    else:
        pdq_hex, quality = compute_pdq_from_rgb(rgb)
        dihedrals = [("original", pdq_hex)]
    return {
        "frame_number": 0,
        "timestamp_s": 0.0,
        "quality": quality,
        "pdq_hex": pdq_hex,
        "dihedrals": dihedrals,
        "debordered": False,
    }


def _video_crop_queries(
    sources: list[tuple[bool, np.ndarray, dict[str, Any]]],
    check_dihedral: bool,
    *,
    use_dct_dihedral: bool = False,
) -> list[tuple]:
    """建立截圖的大小對照區域，去邊框版本也建立自己的內框。"""
    dihedral_fn = compute_pdq_dihedral_dct if use_dct_dihedral else compute_pdq_dihedral_pixel
    queries = []
    for is_debordered, content, region in sources:
        variants = region.get("dihedrals") or [("original", region["pdq_hex"])]
        insets = {}
        for pct in _VIDEO_CROP_PCTS:
            patch = _center_crop_scale(content, (pct - _VIDEO_CROP_INSET) / pct)
            if check_dihedral:
                insets[pct] = dihedral_fn(patch)
            else:
                hx, quality = compute_pdq_from_rgb(patch)
                insets[pct] = ([("original", hx)], quality)
        queries.append((is_debordered, (variants, region["quality"]), insets))
    return queries


def format_rotation_match_plain(
    tilt_deg: float | None,
    distance: int,
    applied_threshold: int,
    base_threshold: int = META_DEFAULT_DISTANCE_THRESHOLD,
    *,
    is_video_query: bool = False,
    target_is_image: bool = True,
) -> str:
    """產生小角度轉正命中的白話說明，明確標示該次實際套用的較嚴格門檻。"""
    subject = "這段畫面" if is_video_query else "這張圖"
    unit = "同一張" if (not is_video_query and target_is_image) else "同一份"
    angle_phrase = f"大約歪了 {_format_angle_deg(tilt_deg)}°" if tilt_deg is not None else "有小角度歪斜"
    if applied_threshold < base_threshold:
        thr_note = f"轉正時 {applied_threshold} 點以內才算{unit}，比一般 {base_threshold} 點更嚴格"
    else:
        thr_note = f"轉正時 {applied_threshold} 點以內才算{unit}"
    return f"{subject}{angle_phrase}，轉正後差 {distance} 點（{thr_note}）"


def _match_image_regions_rotated(
    query_frame: dict[str, Any],
    target_frame: dict[str, Any],
    entry: dict[str, Any],
    *,
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    region_mode: str,
    region_strict_threshold: int,
    min_region_consensus: int,
) -> dict[str, Any]:
    """小角度旋轉後的照片比對，採用比原方向更嚴格的門檻以防多試角度造成誤判。"""
    rot_full_thr = min(distance_threshold, ROTATION_FULL_DISTANCE_MAX)
    rot_cons_thr = min(distance_threshold, ROTATION_CONSENSUS_DISTANCE_MAX)
    rot_center_thr = min(distance_threshold, region_strict_threshold, ROTATION_CENTER_STRICT_MAX)
    rot_min_cons = max(min_region_consensus, ROTATION_MIN_CONSENSUS)

    res = match_image_regions(
        query_frame,
        target_frame,
        entry,
        distance_threshold=rot_cons_thr,
        quality_threshold=quality_threshold,
        check_dihedral=check_dihedral,
        region_mode=region_mode,
        region_strict_threshold=rot_center_thr,
        min_region_consensus=rot_min_cons,
    )
    if res["matched"] and res["match_source"] in ("full", "deborder"):
        dist = res["min_distance"]
        if dist is None or dist > rot_full_thr:
            if (
                region_mode not in ("full_only", "deborder_only")
                and int(res.get("consensus_blocks", 0)) >= rot_min_cons
            ):
                res["match_source"] = "region_consensus"
            else:
                res["matched"] = False
                res["match_source"] = "none"
                res["match_detail"] = "旋轉補救未達嚴格門檻"
                res["matched_frame_count"] = 0
                res["query_match_percent"] = 0.0
                res["target_match_percent"] = 0.0
    if res["matched"]:
        src = res.get("match_source")
        if src in ("full", "deborder"):
            res["rotation_threshold"] = rot_full_thr
        elif src == "region_strict":
            res["rotation_threshold"] = rot_center_thr
        else:
            res["rotation_threshold"] = rot_cons_thr
    return res


def _match_image_to_video_rotated(
    query_frame: dict[str, Any],
    entry: dict[str, Any],
    *,
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    min_video_match_frames: int,
    region_mode: str,
    region_strict_threshold: int,
    include_video_deborder: bool,
) -> tuple[dict[str, Any], bool]:
    """小角度旋轉後的截圖對已知影片比對，回傳 (comparison, is_near_miss)。"""
    target_frames = entry.get("frames") or []
    rot_full_thr = min(distance_threshold, ROTATION_VIDEO_FULL_DISTANCE_MAX)
    res = _match_full_frames(
        "image",
        [query_frame],
        entry,
        target_frames,
        rot_full_thr,
        quality_threshold,
        check_dihedral,
        min_video_match_frames,
        include_video_deborder,
    )
    if res["matched"] or region_mode in ("full_only", "deborder_only"):
        if res["matched"]:
            res["rotation_threshold"] = rot_full_thr
        near = (not res["matched"]) and res["min_distance"] is not None and res["min_distance"] <= 36
        return res, near

    rot_crop_strict = min(distance_threshold, region_strict_threshold, ROTATION_VIDEO_CROP_STRICT_MAX)
    rot_crop_inset = min(distance_threshold, ROTATION_VIDEO_CROP_INSET_MAX)
    # 一次查詢寬鬆門檻 (<=34 / <=36)，區分嚴格命中與「差 1° 的接近候選（觸發 ±1° 精細轉正）」
    loose_hits = _match_video_crops(
        query_frame,
        target_frames,
        max(rot_crop_inset, 36),
        quality_threshold,
        max(rot_crop_strict, 34),
        include_video_deborder,
        check_dihedral,
    )
    hits = [
        h for h in loose_hits
        if min(h["distance"], h["confirmation_distance"]) <= rot_crop_strict
        and max(h["distance"], h["confirmation_distance"]) <= rot_crop_inset
    ]
    if not hits:
        near = bool(loose_hits) or (res["min_distance"] is not None and res["min_distance"] <= 36)
        return res, near

    best = min(hits, key=lambda hit: (hit["distance"], hit["confirmation_distance"]))
    gap_s = max(2.6, float(entry.get("seconds_per_hash") or LEGACY_SECONDS_PER_HASH) * 2.6)
    applied_crop_thr = rot_crop_strict if best["distance"] <= rot_crop_strict else rot_crop_inset
    res.update(
        matched=True,
        full_distance=res["min_distance"],
        min_distance=best["distance"],
        best_orientation=best["orientation"],
        best_orientation_label=best["orientation_label"],
        match_source="region_consensus",
        match_detail=f"截圖與 {best['crop_percent']}% 中心區域及內框皆命中"
                     f"（距離 {best['distance']}／{best['confirmation_distance']}）",
        consensus_blocks=2,
        matched_frame_count=len(hits),
        query_valid_frames=1,
        target_valid_frames=max(res["target_valid_frames"], len(hits)),
        query_match_percent=100.0,
        target_match_percent=round(100.0 * len(hits) / max(res["target_valid_frames"], len(hits)), 1),
        matched_frames=hits[:60],
        matched_segments=_merge_video_matches(hits, gap_s=gap_s, use_target_time=True),
        low_quality_warning=False,
        rotation_threshold=applied_crop_thr,
    )
    return res, False


def _finalize_rotation_match(
    rotated_result: dict[str, Any],
    base_comparison: dict[str, Any],
    angle_deg: float,
    distance_threshold: int,
    *,
    is_video_query: bool = False,
) -> dict[str, Any]:
    """將旋轉補救命中的結果補齊白話說明、估算歪斜角度、實際套用門檻與原方向距離。"""
    tilt = round(abs(float(angle_deg)), 1)
    dist = rotated_result["min_distance"]
    base_source = rotated_result.get("match_source", "full")
    orig_dist = base_comparison.get("original_distance")
    if orig_dist is None:
        orig_dist = base_comparison.get("min_distance")
    target_is_image = (rotated_result.get("entry_media_type") or base_comparison.get("entry_media_type")) == "image"
    applied_thr = rotated_result.get("rotation_threshold")
    if applied_thr is None:
        fallback_cap = ROTATION_FULL_DISTANCE_MAX if target_is_image else ROTATION_VIDEO_FULL_DISTANCE_MAX
        applied_thr = min(distance_threshold, fallback_cap)
    applied_thr = int(applied_thr)
    rotated_result["original_distance"] = orig_dist
    rotated_result["rotation_base_source"] = base_source
    rotated_result["match_source"] = "rotation"
    rotated_result["rotation_matched"] = True
    rotated_result["rotation_angle"] = float(angle_deg)
    rotated_result["estimated_tilt_deg"] = tilt
    rotated_result["rotation_threshold"] = applied_thr
    rotated_result["match_detail"] = format_rotation_match_plain(
        tilt,
        dist,
        applied_thr,
        distance_threshold,
        is_video_query=is_video_query,
        target_is_image=target_is_image,
    )
    if "query_seconds_per_hash" in base_comparison:
        rotated_result["query_seconds_per_hash"] = base_comparison["query_seconds_per_hash"]
    return rotated_result


def _entry_target_frame(entry: dict[str, Any]) -> dict[str, Any] | None:
    target_frames = entry.get("frames") or []
    if target_frames:
        return target_frames[0]
    if entry.get("pdq_hex"):
        return {
            "frame_number": 0,
            "timestamp_s": 0.0,
            "quality": int(entry.get("quality", 100)),
            "pdq_hex": entry["pdq_hex"],
            **({"regions": entry["regions"]} if entry.get("regions") else {}),
        }
    return None


def _match_image_with_small_rotation(
    rgb: np.ndarray,
    unmatched_pairs: list[tuple[int, dict[str, Any], dict[str, Any]]],
    *,
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    min_video_match_frames: int,
    region_mode: str,
    region_strict_threshold: int,
    min_region_consensus: int,
    include_video_deborder: bool,
    max_rotation_angle: int,
) -> dict[int, dict[str, Any]]:
    """對原方向未命中的已知項目，依序嘗試小角度轉正（切最大內接矩形），粗命中後再 ±1° 微調。"""
    angles = rotation_candidate_angles(max_rotation_angle)
    if not angles or not unmatched_pairs:
        return {}
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        return {}

    limit = clamp_max_rotation_angle(max_rotation_angle)
    pending: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {
        idx: (entry, comp) for idx, entry, comp in unmatched_pairs
    }
    has_video_crops = any(
        entry["media_type"] == "video" and (
            entry.get("crop_region_count") or any(fr.get("crop_hashes") for fr in entry.get("frames", []))
        )
        for _, entry, _ in unmatched_pairs
    )
    query_cache: dict[int, dict[str, Any]] = {}

    def get_rotated_query(angle: int) -> dict[str, Any]:
        cached = query_cache.get(angle)
        if cached is not None:
            return cached
        fixed = rotate_and_crop_inscribed(rgb, angle, max_side=ROTATION_MAX_SIDE)
        qf = image_query_frame(
            fixed,
            check_dihedral,
            include_regions=True,
            include_deborder=True,
            include_video_crops=has_video_crops,
            include_video_offset=False,
            use_dct_dihedral=True,
        )
        if has_video_crops and qf.get("regions"):
            c95 = next((r for r in qf["regions"] if r.get("name") == "center_95"), None)
            if c95 is not None:
                qf.setdefault("video_crop_queries", []).extend(
                    _video_crop_queries(
                        [(False, _center_crop_scale(fixed, 0.95), c95)],
                        check_dihedral,
                        use_dct_dihedral=True,
                    )
                )
        query_cache[angle] = qf
        return qf

    def eval_entry(angle: int, entry: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
        qf = get_rotated_query(angle)
        if entry["media_type"] == "image":
            t_frame = _entry_target_frame(entry)
            if t_frame is None:
                return None, False
            res = _match_image_regions_rotated(
                qf,
                t_frame,
                entry,
                distance_threshold=distance_threshold,
                quality_threshold=quality_threshold,
                check_dihedral=check_dihedral,
                region_mode=region_mode,
                region_strict_threshold=region_strict_threshold,
                min_region_consensus=min_region_consensus,
            )
            near = (not res["matched"]) and res["min_distance"] is not None and res["min_distance"] <= 34
            return res, near
        return _match_image_to_video_rotated(
            qf,
            entry,
            distance_threshold=distance_threshold,
            quality_threshold=quality_threshold,
            check_dihedral=check_dihedral,
            min_video_match_frames=min_video_match_frames,
            region_mode=region_mode,
            region_strict_threshold=region_strict_threshold,
            include_video_deborder=include_video_deborder,
        )

    found: dict[int, dict[str, Any]] = {}
    coarse_hits: list[tuple[int, int, dict[str, Any]]] = []
    near_miss_angles: dict[int, list[int]] = {}
    for angle in angles:
        if not pending:
            break
        hit_indices: list[int] = []
        for idx, (entry, _comp) in list(pending.items()):
            res, is_near = eval_entry(angle, entry)
            if res is not None and res["matched"]:
                coarse_hits.append((idx, angle, res))
                hit_indices.append(idx)
            elif is_near:
                near_miss_angles.setdefault(idx, []).append(angle)
        for idx in hit_indices:
            pending.pop(idx, None)
            near_miss_angles.pop(idx, None)

    # 若粗網格出現接近門檻的候選（例如實際歪 5° 但粗網格只試 4°/6°），針對其 ±1° 鄰近角做嚴格確認
    for idx, cand_bases in list(near_miss_angles.items()):
        if idx not in pending:
            continue
        entry, _comp = pending[idx]
        checked_fine: set[int] = set(angles)
        best_fine: tuple[int, int, dict[str, Any]] | None = None
        for base_ang in cand_bases:
            for delta in (-1, 1):
                cand = base_ang + delta
                if cand == 0 or abs(cand) > limit or cand in checked_fine:
                    continue
                checked_fine.add(cand)
                res, _ = eval_entry(cand, entry)
                if res is not None and res["matched"]:
                    r_dist = res["min_distance"] if res["min_distance"] is not None else PDQ_BITS + 1
                    if best_fine is None or (r_dist, abs(cand)) < (best_fine[0], abs(best_fine[1])):
                        best_fine = (r_dist, cand, res)
        if best_fine is not None:
            coarse_hits.append((idx, best_fine[1], best_fine[2]))
            pending.pop(idx, None)

    # 對已通過嚴格命中的項目做 ±1° 微調，降低殘餘角度誤差並取得更準確的歪斜度數
    orig_map = {idx: (entry, comp) for idx, entry, comp in unmatched_pairs}
    for idx, best_angle, best_res in coarse_hits:
        entry, base_comp = orig_map[idx]
        best_dist = best_res["min_distance"] if best_res["min_distance"] is not None else PDQ_BITS + 1
        for delta in (-1, 1):
            cand = best_angle + delta
            if cand == 0 or abs(cand) > limit:
                continue
            refined, _ = eval_entry(cand, entry)
            if refined is not None and refined["matched"]:
                r_dist = refined["min_distance"] if refined["min_distance"] is not None else PDQ_BITS + 1
                if (r_dist, abs(cand)) < (best_dist, abs(best_angle)):
                    best_angle = cand
                    best_res = refined
                    best_dist = r_dist
        found[idx] = _finalize_rotation_match(
            best_res, base_comp, best_angle, distance_threshold, is_video_query=False,
        )
    return found


def _match_rotated_video_frames_to_video(
    rot_frames: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    min_video_match_frames: int,
    region_mode: str,
    region_strict_threshold: int,
    include_video_deborder: bool,
) -> dict[str, Any] | None:
    """比對同一旋轉角度下的可疑影片取樣幀與已知影片（先全圖、再以延遲計算內框確認裁切區域）。"""
    target_frames = entry.get("frames") or []
    if not rot_frames or not target_frames:
        return None
    rot_full_thr = min(distance_threshold, ROTATION_VIDEO_FULL_DISTANCE_MAX)
    res = _match_full_frames(
        "video",
        rot_frames,
        entry,
        target_frames,
        rot_full_thr,
        quality_threshold,
        check_dihedral,
        min_video_match_frames,
        include_video_deborder,
    )
    if res["matched"] or region_mode in ("full_only", "deborder_only"):
        if res["matched"]:
            res["rotation_threshold"] = rot_full_thr
        return res

    # 延遲內框確認：先用單一主雜湊對所有目標 crop_hashes 做批次距離篩選，通過嚴格門檻才計算該幀內框
    rot_crop_strict = min(distance_threshold, region_strict_threshold, ROTATION_VIDEO_CROP_STRICT_MAX)
    rot_crop_inset = min(distance_threshold, ROTATION_VIDEO_CROP_INSET_MAX)
    prefixes = ("", "deborder_") if include_video_deborder else ("",)

    q_valid = [f for f in rot_frames if int(f.get("quality", 0)) >= quality_threshold]
    if not q_valid:
        return res

    dihedral_fn = compute_pdq_dihedral_dct
    inset_cache: dict[tuple[int, int], tuple[list[tuple[str, str]], int]] = {}

    def get_query_inset(q_idx: int, pct: int) -> tuple[list[tuple[str, str]], int]:
        key = (q_idx, pct)
        cached = inset_cache.get(key)
        if cached is not None:
            return cached
        patch = _center_crop_scale(q_valid[q_idx]["_rgb"], (pct - _VIDEO_CROP_INSET) / pct)
        if check_dihedral:
            val = dihedral_fn(patch)
        else:
            hx, q = compute_pdq_from_rgb(patch)
            val = ([("original", hx)], q)
        inset_cache[key] = val
        return val

    orient_count = len(q_valid[0]["dihedrals"]) if check_dihedral else 1
    q_bytes_by_orient = [
        np.stack([hex_to_bytes(f["dihedrals"][o][1]) for f in q_valid])
        for o in range(orient_count)
    ]

    hits_by_q: dict[int, dict[str, Any]] = {}
    matched_targets: set[int] = set()

    for pct in _VIDEO_CROP_PCTS:
        targets = []
        for frame in target_frames:
            hashes = frame.get("crop_hashes", {})
            for prefix in prefixes:
                anchor = hashes.get(f"{prefix}{pct}")
                inset = hashes.get(f"{prefix}{pct - _VIDEO_CROP_INSET}")
                if (
                    anchor
                    and inset
                    and anchor[0] != inset[0]
                    and min(anchor[1], inset[1]) >= quality_threshold
                ):
                    targets.append((frame, anchor, inset, bool(prefix)))
        if not targets:
            continue
        t_arr = np.stack([hex_to_bytes(anchor[0]) for _, anchor, _, _ in targets])
        for o_idx in range(orient_count):
            dists = _hamming_distance_bytes(q_bytes_by_orient[o_idx], t_arr)
            cand_q, cand_t = np.nonzero(dists <= rot_crop_strict)
            for qi_np, ti_np in zip(cand_q, cand_t):
                qi = int(qi_np)
                ti = int(ti_np)
                qf = q_valid[qi]
                orientation, q_hash = qf["dihedrals"][o_idx]
                inset_variants, inset_q = get_query_inset(qi, pct)
                if inset_q < quality_threshold:
                    continue
                _, inset_q_hash = inset_variants[o_idx]
                if q_hash == inset_q_hash:
                    continue
                t_frame, anchor, inset, t_deb = targets[ti]
                inset_dist = hamming_distance_hex(inset_q_hash, inset[0])
                if inset_dist > rot_crop_inset:
                    continue
                dist = int(dists[qi, ti])
                matched_targets.add(t_frame["frame_number"])
                prev = hits_by_q.get(qi)
                if prev and (prev["distance"], prev["confirmation_distance"]) <= (dist, inset_dist):
                    continue
                hits_by_q[qi] = {
                    "query_frame": qf["frame_number"],
                    "query_timestamp_s": qf["timestamp_s"],
                    "query_quality": qf["quality"],
                    "target_frame": t_frame["frame_number"],
                    "target_timestamp_s": t_frame["timestamp_s"],
                    "target_quality": anchor[1],
                    "distance": dist,
                    "confirmation_distance": inset_dist,
                    "crop_percent": pct,
                    "orientation": orientation,
                    "orientation_label": ORIENTATION_LABELS.get(orientation, orientation),
                    "debordered": t_deb,
                }

    matched_frames = sorted(hits_by_q.values(), key=lambda h: h["query_timestamp_s"])
    if min(len(matched_frames), len(matched_targets)) < min_video_match_frames:
        return res

    best = min(matched_frames, key=lambda h: (h["distance"], h["confirmation_distance"]))
    gap_s = max(2.6, float(entry.get("seconds_per_hash") or LEGACY_SECONDS_PER_HASH) * 2.6)
    t_total = max(res["target_valid_frames"], len(matched_targets))
    res.update(
        matched=True,
        full_distance=res["min_distance"],
        min_distance=best["distance"],
        best_orientation=best["orientation"],
        best_orientation_label=best["orientation_label"],
        match_source="region_consensus",
        match_detail=f"影格中心區域及內框皆命中（距離 {best['distance']}／{best['confirmation_distance']}）",
        matched_frame_count=len(matched_frames),
        query_valid_frames=len(q_valid),
        target_valid_frames=t_total,
        query_match_percent=round(100.0 * len(matched_frames) / len(q_valid), 1),
        target_match_percent=round(100.0 * len(matched_targets) / t_total, 1),
        matched_frames=matched_frames[:60],
        matched_segments=_merge_video_matches(matched_frames, gap_s=gap_s, use_target_time=False),
        low_quality_warning=False,
        rotation_threshold=rot_crop_strict,
    )
    return res


def _match_rotated_video_frames_to_image(
    rot_frames: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    region_mode: str,
    region_strict_threshold: int,
    min_region_consensus: int,
) -> dict[str, Any] | None:
    """比對同一旋轉角度下的可疑影片取樣幀與已知照片（先以全圖快速篩選，再對候選幀執行嚴格多區塊比對）。"""
    t_frame = _entry_target_frame(entry)
    if not rot_frames or t_frame is None:
        return None
    t_regs = [
        r for r in _regions_from_frame(t_frame, False)
        if int(r.get("quality", 0)) >= quality_threshold
        and (region_mode not in ("full_only", "deborder_only") or r.get("kind") == "full")
    ]
    if not t_regs:
        return None
    q_valid = [f for f in rot_frames if int(f.get("quality", 0)) >= quality_threshold]
    if not q_valid:
        return None

    rot_center_thr = min(distance_threshold, region_strict_threshold, ROTATION_CENTER_STRICT_MAX)
    rot_cons_thr = min(distance_threshold, ROTATION_CONSENSUS_DISTANCE_MAX)
    t_arr = np.stack([hex_to_bytes(r["pdq_hex"]) for r in t_regs])
    orient_count = len(q_valid[0]["dihedrals"]) if check_dihedral else 1

    # 先找出主雜湊接近任何已知區域的候選影格，再做嚴格多區塊驗證
    cand_indices: set[int] = set()
    for o_idx in range(orient_count):
        q_arr = np.stack([hex_to_bytes(f["dihedrals"][o_idx][1]) for f in q_valid])
        dists = _hamming_distance_bytes(q_arr, t_arr)
        row_min = dists.min(axis=1)
        for qi in np.nonzero(row_min <= rot_cons_thr)[0]:
            cand_indices.add(int(qi))

    if not cand_indices:
        return None

    matched_frames: list[dict[str, Any]] = []
    best_res: dict[str, Any] | None = None
    for qi in sorted(cand_indices):
        qf_raw = q_valid[qi]
        full_q = image_query_frame(
            qf_raw["_rgb"],
            check_dihedral,
            include_regions=True,
            include_deborder=True,
            use_dct_dihedral=True,
        )
        res = _match_image_regions_rotated(
            full_q,
            t_frame,
            entry,
            distance_threshold=distance_threshold,
            quality_threshold=quality_threshold,
            check_dihedral=check_dihedral,
            region_mode=region_mode,
            region_strict_threshold=rot_center_thr,
            min_region_consensus=min_region_consensus,
        )
        if res["matched"]:
            matched_frames.append(
                {
                    "query_frame": qf_raw["frame_number"],
                    "query_timestamp_s": qf_raw["timestamp_s"],
                    "query_quality": qf_raw["quality"],
                    "target_frame": 0,
                    "target_timestamp_s": 0.0,
                    "target_quality": int(t_frame.get("quality", 100)),
                    "distance": int(res["min_distance"]),
                    "orientation": res["best_orientation"],
                    "orientation_label": res["best_orientation_label"],
                    "debordered": res.get("match_source") == "deborder",
                }
            )
            if best_res is None or (res["min_distance"] or 256) < (best_res["min_distance"] or 256):
                best_res = res

    if not matched_frames or best_res is None:
        return None

    best_res.update(
        matched_frame_count=len(matched_frames),
        query_valid_frames=len(q_valid),
        target_valid_frames=1,
        query_match_percent=round(100.0 * len(matched_frames) / len(q_valid), 1),
        target_match_percent=100.0,
        matched_frames=matched_frames[:60],
        matched_segments=_merge_video_matches(matched_frames, gap_s=2.6, use_target_time=False),
    )
    return best_res


def _match_video_with_small_rotation(
    video_path: Path,
    sampled_frames: list[dict[str, Any]],
    unmatched_pairs: list[tuple[int, dict[str, Any], dict[str, Any]]],
    *,
    distance_threshold: int,
    quality_threshold: int,
    check_dihedral: bool,
    min_video_match_frames: int,
    region_mode: str,
    region_strict_threshold: int,
    min_region_consensus: int,
    include_video_deborder: bool,
    max_rotation_angle: int,
) -> dict[int, dict[str, Any]]:
    """對原方向未命中的可疑影片，均勻抽取最多 24 個影格嘗試小角度轉正，控制額外耗時。"""
    angles = rotation_candidate_angles(max_rotation_angle)
    if not angles or not unmatched_pairs or not sampled_frames:
        return {}

    hq_frames = [f for f in sampled_frames if int(f.get("quality", 0)) >= quality_threshold]
    pool = hq_frames if len(hq_frames) >= min_video_match_frames else sampled_frames
    if not pool:
        return {}

    pick_count = min(len(pool), MAX_ROTATION_VIDEO_FRAMES)
    pick_idxs = np.linspace(0, len(pool) - 1, pick_count, dtype=int)
    seen: set[int] = set()
    picked_meta: list[dict[str, Any]] = []
    for idx in pick_idxs:
        f = pool[int(idx)]
        fn = f["frame_number"]
        if fn not in seen:
            seen.add(fn)
            picked_meta.append(f)
    picked_meta.sort(key=lambda f: f["frame_number"])

    decoded: list[tuple[dict[str, Any], np.ndarray]] = []
    for f_meta, rgb in _decode_sampled_frames(video_path, picked_meta):
        h, w = rgb.shape[:2]
        if max(h, w) > ROTATION_MAX_SIDE:
            sc = ROTATION_MAX_SIDE / max(h, w)
            rgb = cv2.resize(
                rgb,
                (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
                interpolation=cv2.INTER_AREA,
            )
        decoded.append((f_meta, rgb))
    if not decoded:
        return {}

    limit = clamp_max_rotation_angle(max_rotation_angle)
    frame_cache: dict[int, list[dict[str, Any]]] = {}

    def get_rotated_frames(angle: int) -> list[dict[str, Any]]:
        cached = frame_cache.get(angle)
        if cached is not None:
            return cached
        out: list[dict[str, Any]] = []
        for f_meta, rgb in decoded:
            fixed = rotate_and_crop_inscribed(rgb, angle, max_side=0)
            if check_dihedral:
                dihedrals, quality = compute_pdq_dihedral_dct(fixed)
                pdq_hex = dihedrals[0][1]
            else:
                pdq_hex, quality = compute_pdq_from_rgb(fixed)
                dihedrals = [("original", pdq_hex)]
            out.append(
                {
                    "frame_number": f_meta["frame_number"],
                    "timestamp_s": f_meta["timestamp_s"],
                    "quality": quality,
                    "pdq_hex": pdq_hex,
                    "dihedrals": dihedrals,
                    "_rgb": fixed,
                }
            )
        frame_cache[angle] = out
        return out

    def eval_entry(angle: int, entry: dict[str, Any]) -> dict[str, Any] | None:
        r_frames = get_rotated_frames(angle)
        if entry["media_type"] == "video":
            return _match_rotated_video_frames_to_video(
                r_frames,
                entry,
                distance_threshold=distance_threshold,
                quality_threshold=quality_threshold,
                check_dihedral=check_dihedral,
                min_video_match_frames=min_video_match_frames,
                region_mode=region_mode,
                region_strict_threshold=region_strict_threshold,
                include_video_deborder=include_video_deborder,
            )
        return _match_rotated_video_frames_to_image(
            r_frames,
            entry,
            distance_threshold=distance_threshold,
            quality_threshold=quality_threshold,
            check_dihedral=check_dihedral,
            region_mode=region_mode,
            region_strict_threshold=region_strict_threshold,
            min_region_consensus=min_region_consensus,
        )

    pending: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {
        idx: (entry, comp) for idx, entry, comp in unmatched_pairs
    }
    coarse_hits: list[tuple[int, int, dict[str, Any]]] = []
    for angle in angles:
        if not pending:
            break
        hit_indices: list[int] = []
        for idx, (entry, _comp) in list(pending.items()):
            res = eval_entry(angle, entry)
            if res is not None and res["matched"]:
                coarse_hits.append((idx, angle, res))
                hit_indices.append(idx)
        for idx in hit_indices:
            pending.pop(idx, None)

    orig_map = {idx: (entry, comp) for idx, entry, comp in unmatched_pairs}
    found: dict[int, dict[str, Any]] = {}
    for idx, best_angle, best_res in coarse_hits:
        entry, base_comp = orig_map[idx]
        best_dist = best_res["min_distance"] if best_res["min_distance"] is not None else PDQ_BITS + 1
        for delta in (-1, 1):
            cand = best_angle + delta
            if cand == 0 or abs(cand) > limit:
                continue
            refined = eval_entry(cand, entry)
            if refined is not None and refined["matched"]:
                r_dist = refined["min_distance"] if refined["min_distance"] is not None else PDQ_BITS + 1
                if (r_dist, abs(cand)) < (best_dist, abs(best_angle)):
                    best_angle = cand
                    best_res = refined
                    best_dist = r_dist
        found[idx] = _finalize_rotation_match(
            best_res, base_comp, best_angle, distance_threshold, is_video_query=True,
        )
    return found


def _match_images_with_stage2_orb(
    rgb: np.ndarray,
    unmatched_pairs: list[tuple[int, dict[str, Any], dict[str, Any]]],
    *,
    min_inliers: int = DEFAULT_STAGE2_ORB_MIN_INLIERS,
) -> dict[int, dict[str, Any]]:
    """第一關認不出來時，對已知照片執行第二關強化版 ORB 局部幾何比對（僅照片對照片／截圖）。"""
    photo_pairs = [
        (idx, entry, comp)
        for idx, entry, comp in unmatched_pairs
        if entry.get("media_type") == "image"
    ]
    if not photo_pairs:
        return {}

    threshold = max(photo_orb_features.MIN_HOMOGRAPHY_INLIERS, int(min_inliers))
    with_feat: list[tuple[int, dict[str, Any], dict[str, Any], bytes]] = []
    for idx, entry, comp in photo_pairs:
        raw = entry.get("local_features")
        if raw:
            with_feat.append((idx, entry, comp, raw))
        else:
            comp["orb2_missing_features"] = True
            comp["orb2_hint"] = photo_orb_features.format_stage2_missing_hint()

    if not with_feat:
        return {}

    query_orb = photo_orb_features.extract_features(rgb)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    found: dict[int, dict[str, Any]] = {}
    for idx, _entry, base_comp, raw in with_feat:
        try:
            target_orb = photo_orb_features.unpack_features(raw)
        except ValueError:
            base_comp["orb2_missing_features"] = True
            base_comp["orb2_hint"] = photo_orb_features.format_stage2_missing_hint()
            continue
        res = photo_orb_features.match_pair(
            query_orb,
            target_orb,
            min_inliers=threshold,
            matcher=matcher,
        )
        base_comp["orb2_checked"] = True
        base_comp["orb2_score"] = res["inliers"]
        base_comp["orb2_threshold"] = res["min_inliers"]
        base_comp["orb2_median_distance"] = res["median_distance"]
        if res["matched"]:
            updated = dict(base_comp)
            updated.update(
                matched=True,
                match_source="stage2_orb",
                match_detail=photo_orb_features.format_stage2_match_plain(
                    res["inliers"], res["min_inliers"]
                ),
                stage2_orb_matched=True,
                orb2_inliers=res["inliers"],
                orb2_threshold=res["min_inliers"],
                orb2_median_distance=res["median_distance"],
                orb2_missing_features=False,
                orb2_hint="",
                rotation_matched=False,
                matched_frame_count=1,
                query_valid_frames=1,
                target_valid_frames=1,
                query_match_percent=100.0,
                target_match_percent=100.0,
                low_quality_warning=False,
            )
            found[idx] = updated
    return found


def match_image_rgb(
    rgb: np.ndarray,
    entry: dict[str, Any],
    *,
    distance_threshold: int = META_DEFAULT_DISTANCE_THRESHOLD,
    quality_threshold: int = META_DEFAULT_QUALITY_THRESHOLD,
    check_dihedral: bool = True,
    min_video_match_frames: int = DEFAULT_MIN_VIDEO_MATCH_FRAMES,
    region_mode: str = DEFAULT_REGION_MODE,
    region_strict_threshold: int = DEFAULT_REGION_STRICT_THRESHOLD,
    min_region_consensus: int = DEFAULT_REGION_CONSENSUS_MIN,
    include_video_deborder: bool = True,
    allow_small_rotation: bool = DEFAULT_ALLOW_SMALL_ROTATION,
    max_rotation_angle: int = DEFAULT_MAX_ROTATION_ANGLE,
    enable_stage2_orb: bool = DEFAULT_ENABLE_STAGE2_ORB,
    stage2_orb_min_inliers: int = DEFAULT_STAGE2_ORB_MIN_INLIERS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """對記憶體中的 RGB 影像與單一已知指紋項目比對（含小角度轉正與第二關 ORB），回傳 (query_frame, comparison)。"""
    has_video_crops = (
        entry["media_type"] == "video"
        and bool(entry.get("crop_region_count") or any(fr.get("crop_hashes") for fr in entry.get("frames", [])))
    )
    has_video_offset = (
        entry["media_type"] == "video"
        and bool(entry.get("local_point_count") or any(fr.get("local_features") for fr in entry.get("frames", [])))
    )
    query = image_query_frame(
        rgb,
        check_dihedral,
        include_regions=True,
        include_deborder=True,
        include_video_crops=has_video_crops,
        include_video_offset=has_video_offset,
    )
    comp = match_fingerprint_frames(
        query_media_type="image",
        query_frames=[query],
        entry=entry,
        distance_threshold=distance_threshold,
        quality_threshold=quality_threshold,
        check_dihedral=check_dihedral,
        min_video_match_frames=min_video_match_frames,
        region_mode=region_mode,
        region_strict_threshold=region_strict_threshold,
        min_region_consensus=min_region_consensus,
        include_video_deborder=include_video_deborder,
    )
    effective_max_angle = clamp_max_rotation_angle(max_rotation_angle)
    if not comp["matched"] and allow_small_rotation and effective_max_angle > 0:
        rotated = _match_image_with_small_rotation(
            rgb,
            [(0, entry, comp)],
            distance_threshold=distance_threshold,
            quality_threshold=quality_threshold,
            check_dihedral=check_dihedral,
            min_video_match_frames=min_video_match_frames,
            region_mode=region_mode,
            region_strict_threshold=region_strict_threshold,
            min_region_consensus=min_region_consensus,
            include_video_deborder=include_video_deborder,
            max_rotation_angle=effective_max_angle,
        )
        if 0 in rotated:
            comp = rotated[0]
    if not comp["matched"] and enable_stage2_orb and entry.get("media_type") == "image":
        stage2 = _match_images_with_stage2_orb(
            rgb,
            [(0, entry, comp)],
            min_inliers=stage2_orb_min_inliers,
        )
        if 0 in stage2:
            comp = stage2[0]
    comp.setdefault("rotation_matched", False)
    comp.setdefault("rotation_angle", None)
    comp.setdefault("estimated_tilt_deg", None)
    comp.setdefault("rotation_threshold", None)
    comp.setdefault("stage2_orb_matched", False)
    comp.setdefault("orb2_checked", False)
    comp.setdefault("orb2_inliers", None)
    comp.setdefault("orb2_score", None)
    comp.setdefault("orb2_threshold", None)
    comp.setdefault("orb2_median_distance", None)
    comp.setdefault("orb2_missing_features", False)
    comp.setdefault("orb2_hint", "")
    return query, comp


def match_suspicious_file(
    file_path: Path,
    orig_filename: str,
    bank_entries: list[dict[str, Any]],
    distance_threshold: int = META_DEFAULT_DISTANCE_THRESHOLD,
    quality_threshold: int = META_DEFAULT_QUALITY_THRESHOLD,
    check_dihedral: bool = True,
    seconds_per_hash: float | None = None,
    min_video_match_frames: int = DEFAULT_MIN_VIDEO_MATCH_FRAMES,
    region_mode: str = DEFAULT_REGION_MODE,
    region_strict_threshold: int = DEFAULT_REGION_STRICT_THRESHOLD,
    min_region_consensus: int = DEFAULT_REGION_CONSENSUS_MIN,
    allow_small_rotation: bool = DEFAULT_ALLOW_SMALL_ROTATION,
    max_rotation_angle: int = DEFAULT_MAX_ROTATION_ANGLE,
    enable_stage2_orb: bool = DEFAULT_ENABLE_STAGE2_ORB,
    stage2_orb_min_inliers: int = DEFAULT_STAGE2_ORB_MIN_INLIERS,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """計算可疑檔案（照片或影片）的本機指紋並與指紋清單比對，不保存任何影像。"""
    t0 = time.perf_counter()
    ext = file_path.suffix.lower()
    effective_max_angle = clamp_max_rotation_angle(max_rotation_angle) if allow_small_rotation else 0
    effective_orb2_thr = max(photo_orb_features.MIN_HOMOGRAPHY_INLIERS, int(stage2_orb_min_inliers))
    comparisons: list[dict[str, Any]] = []
    comp_entries: list[dict[str, Any]] = []

    def compare(
        media_type: str, frames: list[dict[str, Any]], entries: list[dict[str, Any]], interval: float | None = None,
    ) -> None:
        for entry in entries:
            comparison = match_fingerprint_frames(
                query_media_type=media_type,
                query_frames=frames,
                entry=entry,
                distance_threshold=distance_threshold,
                quality_threshold=quality_threshold,
                check_dihedral=check_dihedral,
                min_video_match_frames=min_video_match_frames,
                region_mode=region_mode,
                region_strict_threshold=region_strict_threshold,
                min_region_consensus=min_region_consensus,
            )
            if interval is not None:
                comparison["query_seconds_per_hash"] = interval
            comparison.setdefault("rotation_matched", False)
            comparison.setdefault("rotation_angle", None)
            comparison.setdefault("estimated_tilt_deg", None)
            comparison.setdefault("rotation_threshold", None)
            comparison.setdefault("stage2_orb_matched", False)
            comparison.setdefault("orb2_checked", False)
            comparison.setdefault("orb2_inliers", None)
            comparison.setdefault("orb2_score", None)
            comparison.setdefault("orb2_threshold", None)
            comparison.setdefault("orb2_median_distance", None)
            comparison.setdefault("orb2_missing_features", False)
            comparison.setdefault("orb2_hint", "")
            comparisons.append(comparison)
            comp_entries.append(entry)

    sample_intervals: list[float] = []

    if ext in IMAGE_EXTS:
        rgb = load_image_rgb(file_path, tmp_dir=tmp_dir)
        has_video_crops = any(
            entry["media_type"] == "video" and (
                entry.get("crop_region_count") or any(frame.get("crop_hashes") for frame in entry.get("frames", []))
            )
            for entry in bank_entries
        )
        has_video_offset = any(
            entry["media_type"] == "video" and (
                entry.get("local_point_count") or any(frame.get("local_features") for frame in entry.get("frames", []))
            )
            for entry in bank_entries
        )
        query = image_query_frame(rgb, check_dihedral, include_video_crops=has_video_crops,
                                  include_video_offset=has_video_offset)
        compare("image", [query], bank_entries)
        if effective_max_angle > 0:
            unmatched = [
                (idx, entry, comp)
                for idx, (entry, comp) in enumerate(zip(comp_entries, comparisons))
                if not comp["matched"]
            ]
            if unmatched:
                rot_hits = _match_image_with_small_rotation(
                    rgb,
                    unmatched,
                    distance_threshold=distance_threshold,
                    quality_threshold=quality_threshold,
                    check_dihedral=check_dihedral,
                    min_video_match_frames=min_video_match_frames,
                    region_mode=region_mode,
                    region_strict_threshold=region_strict_threshold,
                    min_region_consensus=min_region_consensus,
                    include_video_deborder=True,
                    max_rotation_angle=effective_max_angle,
                )
                for idx, new_comp in rot_hits.items():
                    new_comp.setdefault("stage2_orb_matched", False)
                    new_comp.setdefault("orb2_checked", False)
                    new_comp.setdefault("orb2_inliers", None)
                    new_comp.setdefault("orb2_score", None)
                    new_comp.setdefault("orb2_threshold", None)
                    new_comp.setdefault("orb2_median_distance", None)
                    new_comp.setdefault("orb2_missing_features", False)
                    new_comp.setdefault("orb2_hint", "")
                    comparisons[idx] = new_comp
        if enable_stage2_orb:
            unmatched_photos = [
                (idx, entry, comp)
                for idx, (entry, comp) in enumerate(zip(comp_entries, comparisons))
                if not comp["matched"] and entry["media_type"] == "image"
            ]
            if unmatched_photos:
                orb2_hits = _match_images_with_stage2_orb(
                    rgb,
                    unmatched_photos,
                    min_inliers=effective_orb2_thr,
                )
                for idx, new_comp in orb2_hits.items():
                    comparisons[idx] = new_comp
        query_summary = {
            "filename": orig_filename,
            "media_type": "image",
            "algorithm": "PDQ",
            "pdq_hex": query["pdq_hex"],
            "quality": query["quality"],
            "fingerprint_count": 1,
            "region_count": len(query.get("regions") or []),
            "debordered": bool(query.get("debordered")),
            "duration_s": None,
        }
    elif ext in VIDEO_EXTS:
        groups: dict[float, list[dict[str, Any]]] = {}
        for entry in bank_entries:
            interval = seconds_per_hash
            if interval is None:
                if entry["media_type"] == "video":
                    interval = entry.get("seconds_per_hash") or LEGACY_SECONDS_PER_HASH
                else:
                    interval = DEFAULT_SECONDS_PER_HASH
            groups.setdefault(clamp_video_interval(interval), []).append(entry)
        if not groups:
            groups[clamp_video_interval(seconds_per_hash)] = []
        samples = []
        rotation_frame_meta: list[dict[str, Any]] = []
        for interval, entries in sorted(groups.items()):
            vpdq = extract_video_vpdq(
                file_path,
                seconds_per_hash=interval,
                include_dihedral=check_dihedral,
                quality_threshold=quality_threshold,
            )
            samples.append({
                "pdq_hex": vpdq["frames"][0]["pdq_hex"],
                "quality": int(round(vpdq["quality_avg"])),
                "fingerprint_count": vpdq["fingerprint_count"],
                "high_quality_count": vpdq["high_quality_count"],
                "debordered": vpdq["debordered"],
                "duration_s": vpdq["duration_s"],
                "seconds_per_hash": interval,
            })
            compare("video", vpdq["frames"], entries, interval)
            if len(vpdq["frames"]) > len(rotation_frame_meta):
                rotation_frame_meta = [
                    {
                        "frame_number": f["frame_number"],
                        "timestamp_s": f["timestamp_s"],
                        "quality": max(f["quality"], int(f.get("deborder_quality", 0))),
                    }
                    for f in vpdq["frames"]
                ]
            del vpdq
        if effective_max_angle > 0 and rotation_frame_meta:
            unmatched = [
                (idx, entry, comp)
                for idx, (entry, comp) in enumerate(zip(comp_entries, comparisons))
                if not comp["matched"]
            ]
            if unmatched:
                rot_hits = _match_video_with_small_rotation(
                    file_path,
                    rotation_frame_meta,
                    unmatched,
                    distance_threshold=distance_threshold,
                    quality_threshold=quality_threshold,
                    check_dihedral=check_dihedral,
                    min_video_match_frames=min_video_match_frames,
                    region_mode=region_mode,
                    region_strict_threshold=region_strict_threshold,
                    min_region_consensus=min_region_consensus,
                    include_video_deborder=True,
                    max_rotation_angle=effective_max_angle,
                )
                for idx, new_comp in rot_hits.items():
                    comparisons[idx] = new_comp
        sample_intervals = [sample["seconds_per_hash"] for sample in samples]
        query_summary = {"filename": orig_filename, "media_type": "video", "algorithm": "vPDQ",
                         **samples[0], "sample_intervals": sample_intervals}
    else:
        raise ValueError(f"不支援的可疑檔案格式：{ext}")

    comparisons.sort(key=lambda c: (
        not c["matched"],
        c.get("match_source") == "stage2_orb",
        "distance_bits" in c,
        -(c.get("orb2_inliers") or 0) if c.get("match_source") == "stage2_orb" else (
            c["min_distance"] if c["min_distance"] is not None else PDQ_BITS + 1
        ),
    ))
    hits = [c for c in comparisons if c["matched"]]
    best_distance = min(
        (c["min_distance"] for c in comparisons if c["min_distance"] is not None and "distance_bits" not in c),
        default=None,
    )
    local_best = hits[0] if hits and "distance_bits" in hits[0] else None
    orb2_missing_count = sum(1 for c in comparisons if c.get("orb2_missing_features"))
    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "query": query_summary,
        "params": {
            "distance_threshold": distance_threshold,
            "quality_threshold": quality_threshold,
            "check_dihedral": check_dihedral,
            "seconds_per_hash": sample_intervals[0] if len(sample_intervals) == 1 else seconds_per_hash,
            "sample_intervals": sample_intervals,
            "min_video_match_frames": min_video_match_frames,
            "region_mode": region_mode,
            "region_strict_threshold": region_strict_threshold,
            "min_region_consensus": min_region_consensus,
            "allow_small_rotation": bool(allow_small_rotation),
            "max_rotation_angle": effective_max_angle,
            "enable_stage2_orb": bool(enable_stage2_orb),
            "stage2_orb_min_inliers": effective_orb2_thr,
        },
        "any_match": len(hits) > 0,
        "hit_count": len(hits),
        "checked_entries": len(bank_entries),
        "orb2_missing_count": orb2_missing_count,
        "best_distance": local_best["min_distance"] if local_best else best_distance,
        **({"best_distance_bits": local_best["distance_bits"]} if local_best else {}),
        "elapsed_s": elapsed_s,
        "comparisons": comparisons,
    }


def clamp_video_interval(seconds_per_hash: float | None) -> float:
    """將使用者輸入限制在本機影片解碼可用的取樣範圍。"""
    if seconds_per_hash is None or not math.isfinite(seconds_per_hash):
        return DEFAULT_SECONDS_PER_HASH
    return max(0.25, min(5.0, seconds_per_hash))


def sanitize_entry_for_export(
    entry: dict[str, Any],
    index: int,
    hide_filenames: bool = True,
    *,
    include_local_features: bool = False,
) -> dict[str, Any]:
    """輸出指紋欄位，局部特徵僅在本機用途明確要求時納入。"""
    display_label = f"匿名項目 #{index + 1}" if hide_filenames else entry["orig_filename"]
    out: dict[str, Any] = {
        "id": entry["id"],
        "label": display_label,
        "media_type": entry["media_type"],
        "algorithm": entry["algorithm"],
        "signal_type": entry["signal_type"],
        "fingerprint_count": entry["fingerprint_count"],
        "high_quality_count": entry["high_quality_count"],
        "quality": entry["quality"],
        "debordered": bool(entry.get("debordered", False)),
    }
    if entry["media_type"] == "image":
        out["pdq_hex"] = entry["pdq_hex"]
        if entry.get("regions"):
            out["regions"] = [
                {
                    "kind": r["kind"],
                    "name": r["name"],
                    "quality": int(r["quality"]),
                    "pdq_hex": r["pdq_hex"],
                }
                for r in entry["regions"]
            ]
        if include_local_features and entry.get("local_features"):
            out["local_features"] = photo_orb_features.encode_features(entry["local_features"])
    else:
        out["duration_s"] = entry.get("duration_s")
        out["seconds_per_hash"] = entry.get("seconds_per_hash")
        out["frames"] = [
            {
                "frame_number": f["frame_number"],
                "timestamp_s": f["timestamp_s"],
                "quality": f["quality"],
                "pdq_hex": f["pdq_hex"],
                **({"crop_hashes": {key: list(value) for key, value in f["crop_hashes"].items()}}
                   if f.get("crop_hashes") else {}),
                **({"local_features": video_crop_features.encode_frame(f["local_features"])}
                   if include_local_features and f.get("local_features") else {}),
                **(
                    {
                        "deborder_pdq_hex": f["deborder_pdq_hex"],
                        "deborder_quality": int(f.get("deborder_quality", 0)),
                    }
                    if f.get("deborder_pdq_hex")
                    else {}
                ),
            }
            for f in entry.get("frames", [])
        ]
    return out


def export_fingerprints_json(
    entries: list[dict[str, Any]],
    hide_filenames: bool = True,
    *,
    include_local_features: bool = False,
) -> dict[str, Any]:
    """產生本工具的 JSON 指紋檔。"""
    total_hashes = sum(int(e["fingerprint_count"]) for e in entries)
    items = [
        sanitize_entry_for_export(e, idx, hide_filenames=hide_filenames, include_local_features=include_local_features)
        for idx, e in enumerate(entries)
    ]
    has_image_local = include_local_features and any(
        "local_features" in item for item in items if item.get("media_type") == "image"
    )
    has_video_local = include_local_features and any(
        "local_features" in frame for item in items for frame in item.get("frames", [])
    )
    has_local_features = has_image_local or has_video_local
    privacy_notice = "指紋資料包含 PDQ／vPDQ 雜湊、品質及取樣時間。"
    image_algorithm = "Meta ThreatExchange PDQ + 自動去邊框並列 + 多尺度中心裁切（95%–70%）與 2×2／3×3 重疊網格"
    video_algorithm = "Meta vPDQ（官方 C++ 取樣影格、固定邊框處理與中心區域 PDQ）"
    if has_local_features:
        privacy_notice += "含本機局部特徵（ORB 描述值與座標），可反推出大致畫面，請勿傳給他人。"
    if has_image_local:
        image_algorithm += "及本機第二關強化版 ORB 局部特徵（僅限個人備份）"
    if has_video_local:
        video_algorithm += "及偏移裁切的局部 ORB 特徵"
    return {
        "schema_version": "local-pdq-vpdq/1.3",
        "privacy_notice": privacy_notice,
        "filenames_hidden": bool(hide_filenames),
        "algorithms": {
            "image": image_algorithm,
            "video": video_algorithm,
        },
        "recommended_thresholds": {
            "pdq_distance_max": META_DEFAULT_DISTANCE_THRESHOLD,
            "quality_min": META_DEFAULT_QUALITY_THRESHOLD,
            "region_mode": DEFAULT_REGION_MODE,
            "region_strict_threshold": DEFAULT_REGION_STRICT_THRESHOLD,
            "min_region_consensus": DEFAULT_REGION_CONSENSUS_MIN,
            "stage2_orb_min_inliers": DEFAULT_STAGE2_ORB_MIN_INLIERS,
        },
        "summary": {
            "entry_count": len(entries),
            "total_fingerprints": total_hashes,
        },
        "items": items,
    }


def export_fingerprints_csv(
    entries: list[dict[str, Any]],
    hide_filenames: bool = True,
) -> str:
    """產生平展的 CSV 指紋表（每列一組 PDQ 雜湊與品質，不含影像與縮圖）。"""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "item_id",
            "label",
            "media_type",
            "signal_type",
            "frame_number",
            "timestamp_s",
            "quality",
            "pdq_hex",
        ]
    )
    for idx, entry in enumerate(entries):
        label = f"匿名項目 #{idx + 1}" if hide_filenames else entry["orig_filename"]
        if label.lstrip().startswith(("=", "+", "-", "@")) or label.startswith(("\t", "\r", "\n")):
            label = "'" + label
        frames = entry.get("frames") or []
        if not frames and entry.get("pdq_hex"):
            frames = [
                {
                    "frame_number": 0,
                    "timestamp_s": 0.0,
                    "quality": entry.get("quality", 0),
                    "pdq_hex": entry["pdq_hex"],
                }
            ]
        for f in frames:
            writer.writerow(
                [
                    entry["id"],
                    label,
                    entry["media_type"],
                    entry["signal_type"],
                    f["frame_number"],
                    f["timestamp_s"],
                    f["quality"],
                    f["pdq_hex"],
                ]
            )
    return buf.getvalue()


def parse_imported_fingerprints_json(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """驗證並匯入本工具的指紋 JSON，相容 1.0 至 1.3。"""
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValueError("JSON 缺少 items 陣列，請確認這是本工具匯出的指紋檔。")

    allowed_region_kinds = {"full", "center", "grid2", "grid3"}
    parsed: list[dict[str, Any]] = []
    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            continue
        media_type = str(raw.get("media_type", "image")).lower()
        label = str(raw.get("label") or f"匯入項目 #{idx + 1}")
        entry_id = f"imp_{uuid.uuid4().hex[:8]}"
        created_at = str(raw.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"))

        if media_type == "image":
            hx = str(raw.get("pdq_hex") or "").strip().lower()
            if not is_valid_pdq_hex(hx):
                raise ValueError(f"第 {idx + 1} 筆圖片指紋格式無效（需為 64 位十六進位 PDQ）。")
            q = max(0, min(100, int(raw.get("quality", 100))))
            regions: list[dict[str, Any]] = []
            raw_regions = raw.get("regions")
            if isinstance(raw_regions, list) and raw_regions:
                for r in raw_regions:
                    if not isinstance(r, dict):
                        continue
                    rhx = str(r.get("pdq_hex") or "").strip().lower()
                    if not is_valid_pdq_hex(rhx):
                        raise ValueError(f"第 {idx + 1} 筆圖片區塊指紋格式無效。")
                    rkind = str(r.get("kind") or "full")
                    if rkind not in allowed_region_kinds:
                        rkind = "center"
                    rname = str(r.get("name") or rkind)[:32]
                    rq = max(0, min(100, int(r.get("quality", q))))
                    regions.append({"kind": rkind, "name": rname, "quality": rq, "pdq_hex": rhx})
            if not regions:
                regions = [{"kind": "full", "name": "full_orig", "quality": q, "pdq_hex": hx}]
            best_q = max(r["quality"] for r in regions)
            orb_raw = b""
            if "local_features" in raw and raw["local_features"] is not None:
                orb_raw = photo_orb_features.decode_features(raw["local_features"])
            orb_count = photo_orb_features.feature_count(orb_raw)
            parsed.append(
                {
                    "id": entry_id,
                    "orig_filename": label,
                    "media_type": "image",
                    "algorithm": "PDQ",
                    "signal_type": "HASH_PDQ",
                    "created_at": created_at,
                    "fingerprint_count": 1,
                    "region_count": len(regions),
                    "debordered": any(r["name"] == "full_deborder" for r in regions),
                    "high_quality_count": 1 if best_q >= META_DEFAULT_QUALITY_THRESHOLD else 0,
                    "quality": q,
                    "pdq_hex": hx,
                    "regions": regions,
                    "has_orb2_features": bool(orb_raw),
                    "orb2_point_count": orb_count,
                    **({"local_features": orb_raw} if orb_raw else {}),
                    "duration_s": None,
                    "seconds_per_hash": None,
                    "frames": [
                        {
                            "frame_number": 0,
                            "timestamp_s": 0.0,
                            "quality": q,
                            "pdq_hex": hx,
                            "regions": regions,
                        }
                    ],
                }
            )
        elif media_type == "video":
            raw_frames = raw.get("frames")
            if not isinstance(raw_frames, list) or not raw_frames:
                raise ValueError(f"第 {idx + 1} 筆影片指紋缺少 frames 陣列。")
            frames: list[dict[str, Any]] = []
            has_deborder = False
            for f in raw_frames:
                hx = str(f.get("pdq_hex") or "").strip().lower()
                if not is_valid_pdq_hex(hx):
                    raise ValueError(f"第 {idx + 1} 筆影片內含無效 PDQ 雜湊。")
                timestamp = float(f.get("timestamp_s", 0.0))
                if not math.isfinite(timestamp) or timestamp < 0:
                    raise ValueError(f"第 {idx + 1} 筆影片內含無效時間點。")
                frame_rec: dict[str, Any] = {
                    "frame_number": int(f.get("frame_number", len(frames))),
                    "timestamp_s": round(timestamp, 3),
                    "quality": max(0, min(100, int(f.get("quality", 100)))),
                    "pdq_hex": hx,
                }
                deb_hx = str(f.get("deborder_pdq_hex") or "").strip().lower()
                if deb_hx:
                    if not is_valid_pdq_hex(deb_hx):
                        raise ValueError(f"第 {idx + 1} 筆影片內含無效去邊框 PDQ 雜湊。")
                    frame_rec["deborder_pdq_hex"] = deb_hx
                    frame_rec["deborder_quality"] = max(0, min(100, int(f.get("deborder_quality", 100))))
                    has_deborder = True
                raw_crops = f.get("crop_hashes")
                if raw_crops is not None:
                    if not isinstance(raw_crops, dict) or raw_crops.keys() - _VIDEO_CROP_HASH_KEYS:
                        raise ValueError(f"第 {idx + 1} 筆影片內含無效裁切比例。")
                    crops = {}
                    for pct, pair in raw_crops.items():
                        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                                or not is_valid_pdq_hex(pair[0])
                                or type(pair[1]) is not int or not 0 <= pair[1] <= 100):
                            raise ValueError(f"第 {idx + 1} 筆影片內含無效裁切指紋。")
                        crops[pct] = (pair[0].lower(), pair[1])
                    if crops:
                        frame_rec["crop_hashes"] = crops
                if "local_features" in f:
                    frame_rec["local_features"] = video_crop_features.decode_frame(f["local_features"])
                frames.append(frame_rec)
            qualities = [max(f["quality"], int(f.get("deborder_quality", 0))) for f in frames]
            duration = float(raw.get("duration_s") or max(f["timestamp_s"] for f in frames))
            raw_interval = raw.get("seconds_per_hash")
            interval = float(LEGACY_SECONDS_PER_HASH if raw_interval is None else raw_interval)
            if not math.isfinite(duration) or duration < 0 or not math.isfinite(interval) or interval <= 0:
                raise ValueError(f"第 {idx + 1} 筆影片的時長或取樣間隔無效。")
            parsed.append(
                {
                    "id": entry_id,
                    "orig_filename": label,
                    "media_type": "video",
                    "algorithm": "vPDQ",
                    "signal_type": "HASH_VPDQ",
                    "created_at": created_at,
                    "fingerprint_count": len(frames),
                    "crop_region_count": sum(len(frame.get("crop_hashes", {})) for frame in frames),
                    "local_point_count": sum(len(frame.get("local_features", b"")) // video_crop_features.POINT_BYTES
                                             for frame in frames),
                    "high_quality_count": sum(1 for q in qualities if q >= META_DEFAULT_QUALITY_THRESHOLD),
                    "quality": int(round(sum(qualities) / len(qualities))),
                    "quality_min": min(qualities),
                    "quality_max": max(qualities),
                    "debordered": has_deborder,
                    "pdq_hex": frames[0]["pdq_hex"],
                    "duration_s": duration,
                    "seconds_per_hash": interval,
                    "frames": frames,
                }
            )
    if not parsed:
        raise ValueError("指紋檔中沒有任何有效的 PDQ 或 vPDQ 項目。")
    return parsed
