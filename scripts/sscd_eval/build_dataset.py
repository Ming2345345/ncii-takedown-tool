"""建立第二關評估用的無害測試資料集（正樣本原圖、17 種困難變形、620 張高相似無關負樣本）。

資料來源限制（嚴格遵守）：
- FairFace：~/Datasets/fairface/fairface-img-margin125-trainval.zip（記憶體讀取，不整包解壓）
- DFDC：~/Downloads/dfdc_train_part_00.zip（僅取 metadata.json 標記為 REAL 的不同原始影片，單檔暫存抽幀後即刪）
- 公開 MV：環境變數 PUBLIC_MV_PATH 指定的檔案（預設 ~/Downloads/public_mv.mp4）
- 合成圖：程式隨機生成的複雜紋理場景與同構圖／同背景負樣本
- 絕不使用 ~/Desktop/本人照片/ 或任何私人照片、私人資料夾。

輸出目錄：results/sscd_eval/samples/<run_id>/（每次執行獨立資料夾，不自動刪除）
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import local_config
FAIRFACE_DIR = Path.home() / "Datasets" / "fairface"
FAIRFACE_ZIP = FAIRFACE_DIR / "fairface-img-margin125-trainval.zip"
FAIRFACE_VAL_CSV = FAIRFACE_DIR / "fairface_label_val.csv"
FAIRFACE_TRAIN_CSV = FAIRFACE_DIR / "fairface_label_train.csv"
DFDC_ZIP = Path.home() / "Downloads" / "dfdc_train_part_00.zip"
MV_PATH = local_config.get_path("PUBLIC_MV_PATH", "~/Downloads/public_mv.mp4")
SAMPLES_ROOT = ROOT / "results" / "sscd_eval" / "samples"

SEED = 20261203

TRANSFORM_SPECS: list[tuple[str, str, str]] = [
    ("crop_center_50", "大幅裁切", "中心裁切剩 50% 邊長（面積 25%）"),
    ("crop_center_35", "大幅裁切", "中心裁切剩 35% 邊長（面積 12.3%）"),
    ("crop_asym_55_tl", "不對稱裁切", "左上偏移裁切 55%×60%（面積 33%）"),
    ("crop_asym_45_br", "不對稱裁切", "右下偏移裁切 45%×50%（面積 22.5%）"),
    ("occlude_sticker_30", "遮擋", "不透明彩色貼圖遮擋約 30%"),
    ("occlude_mosaic_35", "遮擋", "中央粗馬賽克遮擋約 35%"),
    ("occlude_watermark_30", "遮擋", "斜向文字浮水印＋底部條蓋住約 30%"),
    ("filter_extreme_overexpose", "濾鏡", "強烈過曝美顏濾鏡（高曝光＋低 Gamma）"),
    ("filter_solarize_art", "濾鏡", "強烈反色／藝術色調濾鏡（Solarize）"),
    ("filter_color_tone", "濾鏡", "強烈色調偏移＋高飽和＋暗角"),
    ("filter_grayscale", "濾鏡", "灰階化＋輕微雜訊壓縮"),
    ("filter_blur_heavy", "濾鏡", "重度高斯模糊（失焦）"),
    ("recapture_perspective", "翻拍透視", "16% 梯形透視＋螢幕反光＋摩爾紋"),
    ("rotate_18deg", "大角度旋轉", "旋轉 18°（超過第一關 ±12°）"),
    ("rotate_30deg", "大角度旋轉", "旋轉 30°（大幅傾斜）"),
    ("combo_crop60_wm_color", "組合變形", "偏移裁切 60%＋浮水印＋調色＋JPEG 60"),
    ("combo_crop55_rot18_blur", "組合變形", "裁切 55%＋18° 旋轉＋模糊＋JPEG 55"),
    ("combo_occlude25_persp", "組合變形", "貼圖遮擋 25%＋梯形翻拍透視＋亮度變化"),
]


def _save_jpeg(img: Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="JPEG", quality=quality)


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def _resize_max_side(img: Image.Image, max_side: int = 720) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    sc = max_side / max(w, h)
    return img.resize((max(32, int(round(w * sc))), max(32, int(round(h * sc)))), Image.Resampling.LANCZOS)


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


# --------------------------- 變形函式 ---------------------------

def _crop_box(img: Image.Image, x0_frac: float, y0_frac: float, wf: float, hf: float) -> Image.Image:
    w, h = img.size
    x0 = int(round(w * x0_frac))
    y0 = int(round(h * y0_frac))
    cw = max(48, int(round(w * wf)))
    ch = max(48, int(round(h * hf)))
    x1 = min(w, x0 + cw)
    y1 = min(h, y0 + ch)
    x0 = max(0, x1 - cw)
    y0 = max(0, y1 - ch)
    return img.crop((x0, y0, x1, y1))


def _apply_sticker_occlusion(img: Image.Image, frac: float, rng: random.Random) -> Image.Image:
    out = img.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    # 主貼圖：佔約 frac 的 75%，放在中央偏上；副貼圖佔 25%，放在隨機側邊
    side1 = math.sqrt(w * h * frac * 0.72)
    rw1, rh1 = int(side1 * 1.15), int(side1 * 0.87)
    cx1 = int(w * rng.uniform(0.42, 0.58))
    cy1 = int(h * rng.uniform(0.36, 0.52))
    box1 = (cx1 - rw1 // 2, cy1 - rh1 // 2, cx1 + rw1 // 2, cy1 + rh1 // 2)
    c1 = rng.choice([(255, 82, 118), (255, 206, 48), (64, 196, 255), (140, 224, 92)])
    draw.rounded_rectangle(box1, radius=max(10, min(rw1, rh1) // 5), fill=c1, outline=(255, 255, 255), width=max(3, w // 120))
    # 內畫笑臉/星形圖案模擬貼圖
    eye_r = max(4, rw1 // 14)
    draw.ellipse((cx1 - rw1 // 4 - eye_r, cy1 - rh1 // 6 - eye_r, cx1 - rw1 // 4 + eye_r, cy1 - rh1 // 6 + eye_r), fill=(35, 35, 35))
    draw.ellipse((cx1 + rw1 // 4 - eye_r, cy1 - rh1 // 6 - eye_r, cx1 + rw1 // 4 + eye_r, cy1 - rh1 // 6 + eye_r), fill=(35, 35, 35))
    draw.arc((cx1 - rw1 // 4, cy1 - rh1 // 10, cx1 + rw1 // 4, cy1 + rh1 // 4), start=15, end=165, fill=(35, 35, 35), width=max(3, w // 110))

    # 副貼圖
    side2 = math.sqrt(w * h * frac * 0.28)
    rw2, rh2 = int(side2), int(side2)
    cx2 = int(w * rng.uniform(0.18, 0.30) if cx1 > w * 0.5 else w * rng.uniform(0.70, 0.82))
    cy2 = int(h * rng.uniform(0.68, 0.82))
    c2 = rng.choice([(178, 96, 255), (255, 138, 64), (48, 214, 178)])
    draw.ellipse((cx2 - rw2 // 2, cy2 - rh2 // 2, cx2 + rw2 // 2, cy2 + rh2 // 2), fill=c2, outline=(255, 255, 255), width=max(2, w // 150))
    return out


def _apply_mosaic_occlusion(img: Image.Image, area_frac: float, rng: random.Random) -> Image.Image:
    out = img.copy()
    w, h = out.size
    scale = math.sqrt(area_frac)
    mw = max(32, int(round(w * scale * 1.05)))
    mh = max(32, int(round(h * scale * 0.95)))
    x0 = int(round((w - mw) * rng.uniform(0.38, 0.62)))
    y0 = int(round((h - mh) * rng.uniform(0.32, 0.56)))
    region = out.crop((x0, y0, x0 + mw, y0 + mh))
    blocks_x = max(6, mw // max(12, w // 28))
    blocks_y = max(6, mh // max(12, h // 28))
    mosaic = region.resize((blocks_x, blocks_y), Image.Resampling.BILINEAR).resize((mw, mh), Image.Resampling.NEAREST)
    out.paste(mosaic, (x0, y0))
    return out


def _apply_watermark_occlusion(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    # 底部半透明深色字幕條（佔高約 14%）
    bar_h = max(24, int(round(h * 0.14)))
    draw.rectangle((0, h - bar_h, w, h), fill=(15, 15, 18, 210))
    font_bar = _load_font(max(14, bar_h // 2))
    draw.text((int(w * 0.05), h - int(bar_h * 0.78)), "REPOST @CHANNEL_2026  #DAILY", fill=(255, 245, 210, 245), font=font_bar)

    # 斜向重複浮水印（覆蓋畫面多處）
    wm_layer = Image.new("RGBA", (int(w * 1.6), int(h * 1.6)), (0, 0, 0, 0))
    wm_draw = ImageDraw.Draw(wm_layer)
    font_wm = _load_font(max(18, min(w, h) // 13))
    step_y = max(46, int(h * 0.22))
    step_x = max(140, int(w * 0.58))
    text = rng.choice(["@SAMPLE_MEDIA", "PREVIEW ONLY", "WATERMARK 2026"])
    for y in range(0, wm_layer.height, step_y):
        for x in range(0, wm_layer.width, step_x):
            wm_draw.rectangle((x - 6, y - 4, x + int(step_x * 0.72), y + int(step_y * 0.42)), fill=(0, 0, 0, 88))
            wm_draw.text((x, y), text, fill=(255, 255, 255, 195), font=font_wm)
    wm_rot = wm_layer.rotate(rng.choice([-24, 24]), resample=Image.Resampling.BICUBIC)
    ox = (wm_rot.width - w) // 2
    oy = (wm_rot.height - h) // 2
    wm_crop = wm_rot.crop((ox, oy, ox + w, oy + h))
    combined = Image.alpha_composite(Image.alpha_composite(base, wm_crop), overlay)
    return combined.convert("RGB")


def _apply_color_tone_filter(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    # 強烈暖橘或青藍 IG 色調 + 暗角
    if rng.random() < 0.5:
        gains = np.array([1.22, 0.98, 0.72], dtype=np.float32)
        bias = np.array([18.0, 6.0, -14.0], dtype=np.float32)
    else:
        gains = np.array([0.74, 1.05, 1.26], dtype=np.float32)
        bias = np.array([-12.0, 8.0, 20.0], dtype=np.float32)
    arr = np.clip(arr * gains + bias, 0, 255)
    # 暗角
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    dist2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    vig = np.clip(1.0 - 0.42 * dist2, 0.42, 1.0)[:, :, None]
    arr = np.clip(arr * vig, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)
    out = ImageEnhance.Color(out).enhance(1.65)
    return _jpeg_roundtrip(out, 78)


def _apply_extreme_overexpose(img: Image.Image) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.clip(np.power(np.clip(arr, 1e-4, 1.0), 0.35) * 1.35, 0.0, 1.0) * 255.0
    return _jpeg_roundtrip(Image.fromarray(arr.astype(np.uint8)), 76)


def _apply_solarize_art(img: Image.Image) -> Image.Image:
    out = ImageOps.solarize(img, threshold=140)
    return _jpeg_roundtrip(out, 78)


def _apply_grayscale_filter(img: Image.Image, rng: random.Random) -> Image.Image:
    gray = img.convert("L").convert("RGB")
    arr = np.asarray(gray, dtype=np.float32)
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 7.5, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return _jpeg_roundtrip(Image.fromarray(arr), 70)


def _apply_heavy_blur(img: Image.Image) -> Image.Image:
    w, h = img.size
    radius = max(3.5, min(w, h) * 0.013)
    out = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return _jpeg_roundtrip(out, 65)


def _apply_recapture_perspective(img: Image.Image, rng: random.Random, strength: float = 0.16) -> Image.Image:
    arr = np.asarray(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    # 梯形透視變形（四邊內縮不對稱）
    s = strength
    if rng.random() < 0.5:
        dst = np.float32([
            [w * s, h * (s * 0.45)],
            [w * (1 - s * 0.45), h * (s * 0.15)],
            [w * (1 - s * 0.10), h * (1 - s * 0.35)],
            [w * (s * 0.30), h * (1 - s * 0.85)],
        ])
    else:
        dst = np.float32([
            [w * (s * 0.35), h * (s * 0.18)],
            [w * (1 - s), h * (s * 0.50)],
            [w * (1 - s * 0.25), h * (1 - s * 0.80)],
            [w * (s * 0.12), h * (1 - s * 0.30)],
        ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 20, 24))
    # 模擬翻拍螢幕反光漸層＋細紋摩爾紋＋色溫偏移
    f = warped.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    glare = 36.0 * np.exp(-(((xx / w - 0.28) ** 2) / 0.12 + ((yy / h - 0.22) ** 2) / 0.12))
    moire = 6.5 * np.sin(2 * np.pi * (yy / 5.5 + xx / 37.0))
    tint = np.array([0.96, 1.00, 1.08], dtype=np.float32)
    f = np.clip(f * tint + glare[:, :, None] + moire[:, :, None], 0, 255).astype(np.uint8)
    out = Image.fromarray(f).filter(ImageFilter.GaussianBlur(radius=0.8))
    return _jpeg_roundtrip(out, 65)


def _apply_rotation(img: Image.Image, angle_deg: float, rng: random.Random) -> Image.Image:
    signed = angle_deg if rng.random() < 0.5 else -angle_deg
    return img.rotate(signed, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(24, 24, 24))


def apply_transform(img: Image.Image, transform_name: str, seed: int) -> Image.Image:
    rng = random.Random(seed)
    if transform_name == "crop_center_50":
        return _jpeg_roundtrip(_crop_box(img, 0.25, 0.25, 0.50, 0.50), 85)
    if transform_name == "crop_center_35":
        return _jpeg_roundtrip(_crop_box(img, 0.325, 0.325, 0.35, 0.35), 85)
    if transform_name == "crop_asym_55_tl":
        return _jpeg_roundtrip(_crop_box(img, 0.02, 0.02, 0.55, 0.60), 85)
    if transform_name == "crop_asym_45_br":
        return _jpeg_roundtrip(_crop_box(img, 0.53, 0.48, 0.45, 0.50), 85)
    if transform_name == "occlude_sticker_30":
        return _jpeg_roundtrip(_apply_sticker_occlusion(img, 0.30, rng), 85)
    if transform_name == "occlude_mosaic_35":
        return _jpeg_roundtrip(_apply_mosaic_occlusion(img, 0.35, rng), 85)
    if transform_name == "occlude_watermark_30":
        return _jpeg_roundtrip(_apply_watermark_occlusion(img, rng), 82)
    if transform_name == "filter_extreme_overexpose":
        return _apply_extreme_overexpose(img)
    if transform_name == "filter_solarize_art":
        return _apply_solarize_art(img)
    if transform_name == "filter_color_tone":
        return _apply_color_tone_filter(img, rng)
    if transform_name == "filter_grayscale":
        return _apply_grayscale_filter(img, rng)
    if transform_name == "filter_blur_heavy":
        return _apply_heavy_blur(img)
    if transform_name == "recapture_perspective":
        return _apply_recapture_perspective(img, rng, strength=0.16)
    if transform_name == "rotate_18deg":
        return _jpeg_roundtrip(_apply_rotation(img, 18.0, rng), 85)
    if transform_name == "rotate_30deg":
        return _jpeg_roundtrip(_apply_rotation(img, 30.0, rng), 85)
    if transform_name == "combo_crop60_wm_color":
        out = _crop_box(img, 0.08, 0.05, 0.60, 0.60)
        out = _apply_watermark_occlusion(out, rng)
        out = _apply_color_tone_filter(out, rng)
        return _jpeg_roundtrip(out, 60)
    if transform_name == "combo_crop55_rot18_blur":
        out = _crop_box(img, 0.22, 0.20, 0.55, 0.55)
        out = _apply_rotation(out, 18.0, rng)
        out = out.filter(ImageFilter.GaussianBlur(radius=max(1.5, min(out.size) * 0.006)))
        return _jpeg_roundtrip(out, 55)
    if transform_name == "combo_occlude25_persp":
        out = _apply_sticker_occlusion(img, 0.25, rng)
        out = _apply_recapture_perspective(out, rng, strength=0.14)
        out = ImageEnhance.Brightness(out).enhance(1.18)
        return _jpeg_roundtrip(out, 65)
    raise ValueError(f"Unknown transform: {transform_name}")


# --------------------------- 合成場景與同構圖負樣本 ---------------------------

SYNTH_TEMPLATES = [
    {"size": (640, 480), "bg_top": (32, 54, 92), "bg_bot": (190, 145, 110), "palette": [(230, 88, 72), (242, 198, 78), (68, 178, 152), (245, 240, 228)]},
    {"size": (800, 450), "bg_top": (22, 68, 56), "bg_bot": (132, 186, 150), "palette": [(245, 134, 62), (248, 226, 120), (54, 108, 178), (235, 238, 240)]},
    {"size": (512, 512), "bg_top": (78, 42, 86), "bg_bot": (212, 132, 146), "palette": [(250, 210, 88), (82, 194, 218), (46, 52, 78), (242, 236, 230)]},
    {"size": (480, 640), "bg_top": (48, 56, 68), "bg_bot": (162, 172, 184), "palette": [(222, 74, 96), (72, 152, 222), (238, 186, 66), (40, 44, 52)]},
    {"size": (640, 480), "bg_top": (122, 76, 42), "bg_bot": (228, 196, 156), "palette": [(68, 112, 74), (192, 68, 58), (58, 86, 132), (250, 246, 234)]},
    {"size": (720, 480), "bg_top": (26, 36, 58), "bg_bot": (88, 128, 168), "palette": [(246, 164, 58), (224, 92, 132), (96, 214, 168), (244, 244, 248)]},
    {"size": (600, 600), "bg_top": (92, 34, 48), "bg_bot": (222, 164, 124), "palette": [(56, 142, 168), (244, 214, 92), (48, 88, 66), (248, 242, 234)]},
]


def _make_background(tpl: dict[str, Any], bg_seed: int) -> Image.Image:
    w, h = tpl["size"]
    rng = random.Random(bg_seed)
    nrng = np.random.default_rng(bg_seed)
    # 每個場景在同色調風格內隨機偏移色彩與漸層方向（模擬相似構圖／光影氛圍，不複製相同線條模板）
    t0 = np.clip(np.array(tpl["bg_top"], dtype=np.float32) + nrng.uniform(-35, 35, 3), 0, 255)
    t1 = np.clip(np.array(tpl["bg_bot"], dtype=np.float32) + nrng.uniform(-35, 35, 3), 0, 255)
    angle = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx / w - 0.5) * math.cos(angle) + (yy / h - 0.5) * math.sin(angle) + 0.5
    grad = np.clip(proj, 0.0, 1.0)[:, :, None]
    arr = t0[None, None, :] * (1.0 - grad) + t1[None, None, :] * grad

    # 多尺度平滑隨機紋理（每張獨立，避免重複背景圖樣）
    for grid_div, amp in [(24, 28.0), (10, 16.0)]:
        gh, gw = max(4, h // grid_div), max(4, w // grid_div)
        noise = nrng.normal(0.0, amp, (gh, gw, 3)).astype(np.float32)
        arr = arr + cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_synthetic_scene(template_idx: int, fg_seed: int, *, shared_bg_seed: int | None = None) -> Image.Image:
    tpl = SYNTH_TEMPLATES[template_idx % len(SYNTH_TEMPLATES)]
    bg_seed = shared_bg_seed if shared_bg_seed is not None else (fg_seed * 17 + template_idx * 131)
    img = _make_background(tpl, bg_seed)
    w, h = img.size
    rng = random.Random(fg_seed)
    draw = ImageDraw.Draw(img)
    pal = tpl["palette"]

    # 多層次前景幾何物件、曲線與細節（每張構圖風格相似但內容完全獨立）
    n_objs = rng.randint(18, 30)
    for i in range(n_objs):
        color = pal[rng.randrange(len(pal))]
        jitter = tuple(max(0, min(255, c + rng.randint(-45, 45))) for c in color)
        outline = tuple(max(0, min(255, c + rng.randint(-60, 60))) for c in pal[(i + 1) % len(pal)])
        cx = rng.randint(int(w * 0.06), int(w * 0.94))
        cy = rng.randint(int(h * 0.06), int(h * 0.94))
        rx = rng.randint(max(14, w // 26), max(38, w // 6))
        ry = rng.randint(max(14, h // 26), max(38, h // 6))
        kind = rng.choice(["poly", "rect", "ellipse", "arc", "lines"])
        if kind == "poly":
            n_v = rng.randint(3, 7)
            pts = []
            base_ang = rng.uniform(0, 2 * math.pi)
            for k in range(n_v):
                ang = base_ang + 2 * math.pi * k / n_v + rng.uniform(-0.2, 0.2)
                rr = rng.uniform(0.55, 1.25)
                pts.append((cx + int(math.cos(ang) * rx * rr), cy + int(math.sin(ang) * ry * rr)))
            draw.polygon(pts, fill=jitter, outline=outline)
        elif kind == "rect":
            draw.rounded_rectangle((cx - rx, cy - ry, cx + rx, cy + ry), radius=max(3, min(rx, ry) // 4), fill=jitter, outline=outline, width=rng.randint(2, 4))
        elif kind == "ellipse":
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=jitter, outline=outline, width=rng.randint(2, 4))
        elif kind == "arc":
            draw.pieslice((cx - rx, cy - ry, cx + rx, cy + ry), start=rng.randint(0, 180), end=rng.randint(185, 355), fill=jitter, outline=outline)
        else:
            for _ in range(rng.randint(3, 6)):
                x1 = cx + rng.randint(-rx, rx)
                y1 = cy + rng.randint(-ry, ry)
                x2 = cx + rng.randint(-rx, rx)
                y2 = cy + rng.randint(-ry, ry)
                draw.line((x1, y1, x2, y2), fill=jitter, width=rng.randint(2, 5))

    return img


# --------------------------- 素材抽取 ---------------------------

def _load_fairface_records() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    def _read_csv(p: Path) -> list[dict[str, str]]:
        with p.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return _read_csv(FAIRFACE_VAL_CSV), _read_csv(FAIRFACE_TRAIN_CSV)


def _extract_mv_distinct_frames(n_pos: int, n_neg: int, rng: random.Random) -> tuple[list[tuple[float, Image.Image]], list[tuple[float, Image.Image]]]:
    """抽取公開 MV 的不同鏡頭影格（跳過片頭靜態平移字幕，並用 ORB 幾何比對排除同鏡頭平移重疊）。"""
    cap = cv2.VideoCapture(str(MV_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    orb = cv2.ORB_create(nfeatures=500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    # 跳過前 16 秒片頭長平移字幕與最後 5 秒片尾，每 2 秒抽一張候選幀
    candidates: list[tuple[float, Image.Image, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
    t = 16.0
    while t < duration - 5.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            mean_v = float(gray.mean())
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if 22.0 <= mean_v <= 235.0 and lap_var >= 22.0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                im = _resize_max_side(Image.fromarray(rgb), 720)
                small = cv2.resize(rgb, (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                g_small = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
                kps, des = orb.detectAndCompute(g_small, None)
                pts = np.asarray([k.pt for k in kps], dtype=np.float32) if kps else None
                candidates.append((round(t, 2), im, small.ravel(), pts, des))
        t += 2.0
    cap.release()

    def _is_same_shot(c1, c2) -> bool:
        if abs(c1[0] - c2[0]) < 5.0:
            return True
        if float(np.mean(np.abs(c1[2] - c2[2]))) < 0.11:
            return True
        if c1[4] is not None and c2[4] is not None and len(c1[4]) >= 12 and len(c2[4]) >= 12:
            raw = bf.knnMatch(c1[4], c2[4], k=2)
            good = [m1 for p in raw if len(p) == 2 for m1, m2 in [p] if m1.distance < 0.75 * m2.distance]
            if len(good) >= 12:
                src = c1[3][[m.queryIdx for m in good]].reshape(-1, 1, 2)
                dst = c2[3][[m.trainIdx for m in good]].reshape(-1, 1, 2)
                H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                if H is not None and mask is not None and int(mask.sum()) >= 12:
                    return True
        return False

    rng.shuffle(candidates)
    selected: list[tuple[float, Image.Image, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
    for cand in candidates:
        if all(not _is_same_shot(cand, s) for s in selected):
            selected.append(cand)
        if len(selected) >= n_pos + n_neg:
            break

    selected.sort(key=lambda x: x[0])
    assert len(selected) >= n_pos + n_neg, f"MV distinct shots insufficient: {len(selected)} (need {n_pos + n_neg})"
    pos_indices = set(np.linspace(0, len(selected) - 1, n_pos, dtype=int).tolist())
    pos_out = [(selected[i][0], selected[i][1]) for i in range(len(selected)) if i in pos_indices]
    neg_out = [(selected[i][0], selected[i][1]) for i in range(len(selected)) if i not in pos_indices][:n_neg]
    return pos_out, neg_out


def _extract_dfdc_real_frames(n_pos: int, n_neg: int, rng: random.Random) -> tuple[list[tuple[str, Image.Image]], list[tuple[str, Image.Image]]]:
    """從 DFDC REAL 影片抽取視覺去重後的不同拍攝場景（每個固定腳架場景最多取 1 支影片）。"""
    with zipfile.ZipFile(DFDC_ZIP) as zf:
        meta = json.loads(zf.read("dfdc_train_part_0/metadata.json"))
        reals = sorted(k for k, v in meta.items() if v.get("label") == "REAL")
        rng.shuffle(reals)
        distinct: list[tuple[str, Image.Image, np.ndarray]] = []
        with tempfile.TemporaryDirectory() as td:
            tmp_mp4 = Path(td) / "clip.mp4"
            for name in reals:
                member = f"dfdc_train_part_0/{name}"
                try:
                    tmp_mp4.write_bytes(zf.read(member))
                    cap = cv2.VideoCapture(str(tmp_mp4))
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    target_idx = min(max(15, total // 3), max(0, total - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                    ok, bgr = cap.read()
                    cap.release()
                    if not ok or bgr is None:
                        continue
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    if float(gray.mean()) < 25.0 or float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 20.0:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    small = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    vec = small.ravel()
                    # 嚴格排除同一固定腳架／同一拍攝場次的不同片段
                    if any(float(np.mean(np.abs(vec - prev_v))) < 0.16 for _, _, prev_v in distinct):
                        continue
                    distinct.append((name, _resize_max_side(Image.fromarray(rgb), 720), vec))
                finally:
                    tmp_mp4.unlink(missing_ok=True)
                if len(distinct) >= n_pos + n_neg:
                    break
    assert len(distinct) >= n_pos + n_neg, f"DFDC distinct scenes insufficient: {len(distinct)}"
    picked = [(name, im) for name, im, _ in distinct]
    return picked[:n_pos], picked[n_pos : n_pos + n_neg]


def build_dataset(run_id: str | None = None) -> Path:
    rng = random.Random(SEED)
    run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = SAMPLES_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    bases: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []

    # 1. FairFace：30 張正樣本原圖（跨性別／年齡／族群）＋ 每張配 16 位「同性別、同年齡、同族群」不同人負樣本（480 張）
    print("[1/4] 讀取 FairFace（記憶體串流，不整包解壓）...")
    val_rows, train_rows = _load_fairface_records()
    by_bucket_val: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    by_bucket_train: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in val_rows:
        by_bucket_val[(r["gender"], r["age"], r["race"])].append(r)
    for r in train_rows:
        by_bucket_train[(r["gender"], r["age"], r["race"])].append(r)

    eligible_buckets = sorted(
        b for b, rows in by_bucket_val.items()
        if len(rows) >= 6 and (len(rows) + len(by_bucket_train[b])) >= 25
    )
    rng.shuffle(eligible_buckets)
    chosen_buckets = eligible_buckets[:30]

    used_ff_files: set[str] = set()
    ff_pos_specs: list[tuple[str, tuple[str, str, str], bool]] = []  # (file, bucket, crop_34)
    ff_neg_specs: list[tuple[str, tuple[str, str, str], int, bool]] = []  # (file, bucket, bucket_idx, crop_34)

    for b_idx, bucket in enumerate(chosen_buckets):
        v_list = list(by_bucket_val[bucket])
        rng.shuffle(v_list)
        pos_row = v_list[0]
        used_ff_files.add(pos_row["file"])
        crop_34 = (b_idx % 2 == 1)
        ff_pos_specs.append((pos_row["file"], bucket, crop_34))

        neg_pool = [r["file"] for r in v_list[1:] if r["file"] not in used_ff_files]
        if len(neg_pool) < 16:
            t_list = [r["file"] for r in by_bucket_train[bucket] if r["file"] not in used_ff_files]
            rng.shuffle(t_list)
            neg_pool.extend(t_list)
        picked_negs = neg_pool[:16]
        for n_i, nf in enumerate(picked_negs):
            used_ff_files.add(nf)
            ff_neg_specs.append((nf, bucket, b_idx, (n_i % 2 == 1)))

    with zipfile.ZipFile(FAIRFACE_ZIP) as zf:
        for idx, (fname, bucket, crop_34) in enumerate(ff_pos_specs):
            im = Image.open(io.BytesIO(zf.read(fname))).convert("RGB")
            if crop_34:
                w, h = im.size
                cw = int(round(h * 3 / 4))
                im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
            base_id = f"ff_{idx:02d}"
            rel_path = f"base/{base_id}.jpg"
            _save_jpeg(im, run_dir / rel_path, quality=95)
            bases.append({
                "id": base_id,
                "source": "fairface",
                "orig_ref": fname,
                "bucket": "|".join(bucket),
                "aspect": "3:4" if crop_34 else "1:1",
                "width": im.width,
                "height": im.height,
                "path": rel_path,
            })

        for n_idx, (fname, bucket, b_idx, crop_34) in enumerate(ff_neg_specs):
            im = Image.open(io.BytesIO(zf.read(fname))).convert("RGB")
            if crop_34:
                w, h = im.size
                cw = int(round(h * 3 / 4))
                im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
            neg_id = f"neg_ff_{n_idx:03d}"
            rel_path = f"negatives/fairface_same_demo/{neg_id}.jpg"
            _save_jpeg(im, run_dir / rel_path, quality=92)
            negatives.append({
                "id": neg_id,
                "group": "fairface_same_demo",
                "subgroup": f"ff_bucket_{b_idx:02d}",
                "orig_ref": fname,
                "bucket": "|".join(bucket),
                "width": im.width,
                "height": im.height,
                "path": rel_path,
            })

    # 2. DFDC（只取 REAL 影片且依拍攝場次視覺去重）：5 個獨立場景正樣本 ＋ 5 個其他獨立場景負樣本
    print("[2/4] 讀取 DFDC REAL 影片（單檔暫存抽幀即刪，依場次視覺去重）...")
    dfdc_pos, dfdc_neg = _extract_dfdc_real_frames(5, 5, rng)
    for idx, (clip_name, im) in enumerate(dfdc_pos):
        base_id = f"dfdc_{idx:02d}"
        rel_path = f"base/{base_id}.jpg"
        _save_jpeg(im, run_dir / rel_path, quality=95)
        bases.append({
            "id": base_id,
            "source": "dfdc_real",
            "orig_ref": clip_name,
            "width": im.width,
            "height": im.height,
            "path": rel_path,
        })
    for idx, (clip_name, im) in enumerate(dfdc_neg):
        neg_id = f"neg_dfdc_{idx:03d}"
        rel_path = f"negatives/dfdc_other_real/{neg_id}.jpg"
        _save_jpeg(im, run_dir / rel_path, quality=92)
        negatives.append({
            "id": neg_id,
            "group": "dfdc_other_real",
            "subgroup": "dfdc_indoor",
            "orig_ref": clip_name,
            "width": im.width,
            "height": im.height,
            "path": rel_path,
        })

    # 3. 公開 MV：8 張正樣本 ＋ 9 張幾何去重後的不同鏡頭（同一表演者同場地風格，非同一平移鏡頭）
    print("[3/4] 抽取公開 MV不同鏡頭影格（幾何去重）...")
    mv_pos, mv_neg = _extract_mv_distinct_frames(8, 9, rng)
    for idx, (ts, im) in enumerate(mv_pos):
        base_id = f"mv_{idx:02d}"
        rel_path = f"base/{base_id}.jpg"
        _save_jpeg(im, run_dir / rel_path, quality=95)
        bases.append({
            "id": base_id,
            "source": "public_mv",
            "orig_ref": f"t={ts:.2f}s",
            "width": im.width,
            "height": im.height,
            "path": rel_path,
        })
    for idx, (ts, im) in enumerate(mv_neg):
        neg_id = f"neg_mv_{idx:03d}"
        rel_path = f"negatives/mv_diff_shot/{neg_id}.jpg"
        _save_jpeg(im, run_dir / rel_path, quality=92)
        negatives.append({
            "id": neg_id,
            "group": "mv_diff_shot",
            "subgroup": "mv_same_video_diff_shot",
            "orig_ref": f"t={ts:.2f}s",
            "width": im.width,
            "height": im.height,
            "path": rel_path,
        })

    # 4. 合成場景：7 張正樣本 ＋ 126 張「同色系相似構圖」獨立負樣本（不複製固定網格線條）
    print("[4/4] 生成合成場景與相似構圖負樣本，並套用 18 種困難變形...")
    for idx in range(7):
        im = make_synthetic_scene(idx, fg_seed=10000 + idx)
        base_id = f"syn_{idx:02d}"
        rel_path = f"base/{base_id}.jpg"
        _save_jpeg(im, run_dir / rel_path, quality=95)
        bases.append({
            "id": base_id,
            "source": "synthetic",
            "orig_ref": f"template_{idx}",
            "width": im.width,
            "height": im.height,
            "path": rel_path,
        })

    # 126 張「同色系相似構圖」負樣本（每個風格 18 張，每張獨立背景漸層與前景）
    for idx in range(126):
        tpl_idx = idx % 7
        im = make_synthetic_scene(tpl_idx, fg_seed=80000 + idx)
        neg_id = f"neg_syn_{idx:03d}"
        rel_path = f"negatives/synth_similar_comp/{neg_id}.jpg"
        _save_jpeg(im, run_dir / rel_path, quality=92)
        negatives.append({
            "id": neg_id,
            "group": "synth_similar_comp",
            "subgroup": f"syn_tpl_{tpl_idx}",
            "orig_ref": f"similar_tpl_{tpl_idx}_{idx}",
            "width": im.width,
            "height": im.height,
            "path": rel_path,
        })

    # 5. 對全部 50 張正樣本原圖套用 17 種困難變形 = 850 張正樣本查詢圖
    queries: list[dict[str, Any]] = []
    for b_idx, base in enumerate(bases):
        base_img = Image.open(run_dir / base["path"]).convert("RGB")
        base_img.load()
        for t_idx, (t_name, t_cat, t_desc) in enumerate(TRANSFORM_SPECS):
            q_seed = SEED + b_idx * 1000 + t_idx * 31
            deformed = apply_transform(base_img, t_name, q_seed)
            q_id = f"{base['id']}__{t_name}"
            rel_path = f"positives/{t_name}/{base['id']}.jpg"
            _save_jpeg(deformed, run_dir / rel_path, quality=90)
            queries.append({
                "id": q_id,
                "base_id": base["id"],
                "base_source": base["source"],
                "transform": t_name,
                "category": t_cat,
                "description": t_desc,
                "width": deformed.width,
                "height": deformed.height,
                "path": rel_path,
            })

    manifest = {
        "run_id": run_id,
        "seed": SEED,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "counts": {
            "base_positives": len(bases),
            "transforms": len(TRANSFORM_SPECS),
            "positive_queries": len(queries),
            "negatives": len(negatives),
        },
        "transform_specs": [
            {"name": n, "category": c, "description": d} for n, c, d in TRANSFORM_SPECS
        ],
        "bases": bases,
        "queries": queries,
        "negatives": negatives,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成資料集建立：{run_dir}")
    print(f"  正樣本原圖：{len(bases)} 張")
    print(f"  變形正樣本：{len(queries)} 張（{len(TRANSFORM_SPECS)} 種變形）")
    print(f"  困難負樣本：{len(negatives)} 張")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None, help="指定本次 samples 資料夾名稱（預設用時間戳）")
    args = parser.parse_args()
    build_dataset(args.run_id)


if __name__ == "__main__":
    main()
