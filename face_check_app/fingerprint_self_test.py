"""已知影像指紋頁的本機耐受度自我測試與永久測試紀錄管理。"""

from __future__ import annotations

import errno
import io
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, UnidentifiedImageError

import photo_orb_features
from fingerprint import (
    VpdqUnavailableError,
    DEFAULT_ALLOW_SMALL_ROTATION,
    DEFAULT_ENABLE_STAGE2_ORB,
    DEFAULT_MAX_ROTATION_ANGLE,
    DEFAULT_MIN_VIDEO_MATCH_FRAMES,
    DEFAULT_REGION_CONSENSUS_MIN,
    DEFAULT_REGION_MODE,
    DEFAULT_REGION_STRICT_THRESHOLD,
    DEFAULT_STAGE2_ORB_MIN_INLIERS,
    IMAGE_EXTS,
    LOCAL_VIDEO_INPUT_OPTIONS,
    META_DEFAULT_DISTANCE_THRESHOLD,
    META_DEFAULT_QUALITY_THRESHOLD,
    PDQ_BITS,
    ROTATION_CENTER_STRICT_MAX,
    ROTATION_CONSENSUS_DISTANCE_MAX,
    ROTATION_FULL_DISTANCE_MAX,
    ROTATION_MIN_CONSENSUS,
    ROTATION_VIDEO_FULL_DISTANCE_MAX,
    _format_angle_deg,
    build_fingerprint_entry,
    clamp_max_rotation_angle,
    extract_video_vpdq,
    format_rotation_match_plain,
    hamming_distance_hex,
    image_query_frame,
    load_image_rgb,
    match_fingerprint_frames,
    match_image_rgb,
)

DOWNLOAD_PRIVACY_REMINDER = "這是你原檔的副本，請只存在自己的裝置，不要傳給不信任的人"
DEFAULT_SELF_TEST_DIR = Path.home() / "性影像追蹤_自我測試紀錄"
DEFAULT_SELF_TEST_CONFIG_PATH = (
    Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    if os.name == "nt" else Path.home() / "Library" / "Application Support"
) / "Face Check App" / "selftest_config.json"
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")

# 只用在自我測試：長邊超過此值的照片先縮小再做變形與比對（不改使用者的原檔）
SELF_TEST_MAX_SIDE = 2048
IMAGE_VARIANT_COUNT = 20
VIDEO_VARIANT_COUNT = 4
ROLE_SOURCE = "原始檔"
ROLE_CONTROL = "無關照片"

ProgressCallback = Callable[[str, int, int], None]


class SelfTestError(RuntimeError):
    """自我測試失敗；訊息是可直接顯示在畫面上的白話說明。role 為 None 代表問題不在特定檔案。"""

    def __init__(self, role: str | None, reason: str):
        self.role = role
        self.reason = reason
        if role:
            message = f"自我測試沒有完成。有問題的是「{role}」：{reason}。"
        else:
            message = f"自我測試沒有完成。保存測試紀錄時出錯：{reason}。"
        super().__init__(message)


def describe_failure(exc: BaseException, media_type: str = "image") -> str:
    """把程式例外翻成白話原因（詳細內容另外印在終端機）。"""
    text = str(exc)
    if isinstance(exc, VpdqUnavailableError):
        return text
    if isinstance(exc, subprocess.CalledProcessError):
        cmd = exc.cmd if isinstance(exc.cmd, str) else str((exc.cmd or [""])[0])
        if isinstance(exc.cmd, list) and any(str(a).endswith("video_hash.py") for a in exc.cmd):
            return "FFmpeg 讀不了這支影片，檔案可能不完整或格式不支援"
        if "sips" in cmd:
            return "這張 HEIC 照片轉檔失敗，檔案可能不完整或已損壞"
        if "ff" in Path(cmd).name:
            return "FFmpeg 處理影片失敗，檔案可能不完整、格式不支援，或本機 FFmpeg 缺少 libx264"
        return "本機的轉檔程式執行失敗"
    if isinstance(exc, FileNotFoundError) and Path(str(exc.filename or "")).name in ("ffmpeg", "ffprobe"):
        return "這台電腦找不到 FFmpeg，無法處理影片"
    if isinstance(exc, PermissionError):
        return "沒有權限讀寫檔案或資料夾"
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "磁碟空間不足"
    if isinstance(exc, UnidentifiedImageError):
        return "讀不了這個格式，或檔案內容已經損壞"
    if isinstance(exc, Image.DecompressionBombError):
        return "照片的像素太多，超過可處理的上限"
    if "truncated" in text.lower() or "broken data" in text.lower():
        return "檔案不完整（可能在下載或傳輸時中斷）"
    if "檔案是空的" in text:
        return "檔案是空的"
    if "擷取預覽影格" in text:
        return "FFmpeg 擷取影片畫面失敗，檔案可能不完整"
    if media_type == "video":
        return "影片處理失敗，檔案可能不完整或格式不支援"
    if isinstance(exc, OSError):
        return "讀寫檔案失敗，檔案可能不完整或格式不支援"
    return "處理時發生未預期的錯誤（詳細內容請看啟動工具的終端機視窗）"


@contextmanager
def _failure_stage(role: str, media_type: str = "image") -> Iterator[None]:
    try:
        yield
    except SelfTestError:
        raise
    except Exception as exc:
        raise SelfTestError(role, describe_failure(exc, media_type)) from exc


def _load_for_self_test(path: Path, tmp_dir: Path) -> tuple[np.ndarray, dict[str, int]]:
    """讀照片；長邊超過上限時在記憶體內縮小。回傳 (RGB, 原尺寸與測試尺寸)。"""
    rgb = load_image_rgb(path, tmp_dir=tmp_dir)
    height, width = rgb.shape[:2]
    if max(width, height) > SELF_TEST_MAX_SIDE:
        small = _shrink(Image.fromarray(rgb), SELF_TEST_MAX_SIDE / max(width, height))
        rgb = np.ascontiguousarray(np.asarray(small, dtype=np.uint8))
    return rgb, {
        "width": width, "height": height,
        "tested_width": rgb.shape[1], "tested_height": rgb.shape[0],
    }


def _resize_note(role: str, dims: dict[str, int]) -> str | None:
    if (dims["width"], dims["height"]) == (dims["tested_width"], dims["tested_height"]):
        return None
    return (
        f"{role}：原照片 {dims['width']}×{dims['height']}，"
        f"已縮到 {dims['tested_width']}×{dims['tested_height']} 測試，結果可能跟原尺寸略有不同。"
    )

_VARIANT_FILENAMES: dict[str, str] = {
    "jpeg70": "jpeg_q70.jpg",
    "jpeg40": "jpeg_q40.jpg",
    "resize": "resize_50pct.png",
    "messaging": "messaging_1280_q75.jpg",
    "screenshot": "screenshot_frame.png",
    "crop10": "crop_10.png",
    "crop25": "crop_25.png",
    "watermark": "watermark.png",
    "brightness": "brightness_plus20.png",
    "flip": "flip_horizontal.png",
    "rotate": "rotate_90.png",
    "rotate3": "rotate_3deg.png",
    "rotate5": "rotate_5deg.png",
    "rotate10": "rotate_10deg.png",
    "rotate15": "rotate_15deg.png",
    "crop50": "crop_50_center.png",
    "sticker30": "occlude_sticker_30.png",
    "recapture": "recapture_perspective.jpg",
    "heavy_watermark": "heavy_watermark.jpg",
    "combo_crop_wm_color": "combo_crop_wm_color.jpg",
    "crf35": "transcode_crf35.mp4",
    "clip": "clip_3s.mp4",
    "fps": "fps_reduced.mp4",
    "letterbox": "screen_record_letterbox.mp4",
}

_VARIANT_ACTIONS: dict[str, str] = {
    "jpeg70": "轉檔壓縮（品質 70）後",
    "jpeg40": "大幅壓縮畫質（品質 40）後",
    "resize": "長寬各縮到一半後",
    "messaging": "模擬 LINE／IG 轉傳壓縮縮圖後",
    "screenshot": "加上手機截圖的上下狀態列與邊框後",
    "crop10": "四周裁掉 10% 後",
    "crop25": "四周裁掉 25% 後",
    "watermark": "加上文字浮水印後",
    "brightness": "把亮度調高 20% 後",
    "flip": "左右水平翻轉後",
    "rotate": "順時針旋轉 90° 後",
    "rotate3": "斜角旋轉 3° 後",
    "rotate5": "斜角旋轉 5° 後",
    "rotate10": "斜角旋轉 10° 後",
    "rotate15": "斜角旋轉 15° 後",
    "crop50": "大幅中心裁切（只留一半邊長）後",
    "sticker30": "被彩色貼圖蓋住約三成畫面後",
    "recapture": "模擬手機斜拍螢幕（梯形透視＋反光＋摩爾紋）後",
    "heavy_watermark": "加上滿版斜向重複文字浮水印與底條後",
    "combo_crop_wm_color": "同時偏移裁切、滿版文字浮水印又強烈調色後",
    "crf35": "重新轉檔壓縮後",
    "clip": "只擷取中段（最長 3 秒）後",
    "fps": "降低影格率後",
    "letterbox": "加上手機錄影的上下黑邊後",
}

_VARIANT_DESCRIPTIONS: dict[str, str] = {
    "jpeg70": "將原圖重新存成 JPEG（品質 70），模擬一般網站或相簿轉存壓縮。",
    "jpeg40": "將原圖大幅壓縮為 JPEG（品質 40），模擬畫質明顯變差的轉傳檔。",
    "resize": "將原圖長與寬都縮小為原本的一半（像素總數變為四分之一）。",
    "messaging": "將長邊縮到 1280 像素以內並以 JPEG 品質 75 壓縮，模擬 LINE／IG 轉傳。",
    "screenshot": "在原圖上下加上深色狀態列（含時間與底部白條），模擬手機截圖畫面。",
    "crop10": "從原圖四邊各裁掉約 5%（整體裁掉 10% 邊緣）。",
    "crop25": "從原圖四邊各裁掉約 12.5%（整體裁掉 25% 邊緣）。",
    "watermark": "在原圖下方加上半透明的 DEMO WATERMARK 文字浮水印。",
    "brightness": "將整張照片的亮度提高 20%。",
    "flip": "將原圖左右鏡像水平翻轉。",
    "rotate": "將原圖順時針旋轉 90 度。",
    "rotate3": "將原圖斜角旋轉 3 度，角落以深色填補（測試輕微歪斜自動轉正）。",
    "rotate5": "將原圖斜角旋轉 5 度，角落以深色填補（測試小角度歪斜自動轉正）。",
    "rotate10": "將原圖斜角旋轉 10 度，角落以深色填補（測試較大歪斜自動轉正）。",
    "rotate15": "將原圖斜角旋轉 15 度，角落以深色填補（超過第一關 ±12° 上限，開啟第二關時可望救回）。",
    "crop50": "只保留原圖正中央 50% 邊長（面積剩 25%），模擬大幅裁切局部（第二關可補救項目）。",
    "sticker30": "在畫面貼上不透明彩色貼圖遮住約 30% 區域（第二關可補救項目）。",
    "recapture": "模擬用手機斜角翻拍螢幕：加入 16% 梯形透視、螢幕反光與摩爾紋（第二關可補救項目）。",
    "heavy_watermark": "覆蓋滿版高反差斜向重複文字浮水印與底部字幕條（極端遮擋，誠實呈現目前仍難辨識）。",
    "combo_crop_wm_color": "同時疊加偏移裁切 60%、滿版文字浮水印、強烈色調與低品質壓縮（組合變形，誠實呈現目前仍難辨識）。",
    "crf35": "以 H.264（CRF 35）重新壓縮影片，模擬平台高壓縮轉檔。",
    "clip": "從原片中段擷取最長 3 秒的片段，模擬只外流部分內容。",
    "fps": "降低影片每秒影格數，模擬流暢度降低的轉存版本。",
    "letterbox": "在影片上下加上黑邊與底部操作條，模擬手機螢幕錄影。",
    "unrelated": "你額外挑選的無關照片，用來確認工具不會把完全不同的畫面誤認成同一份。",
}

_MISS_REASONS: dict[str, str] = {
    "rotate3": "畫面斜角旋轉後亮度分布錯開，若關閉小角度轉正或畫面細節在轉正裁切後未達嚴格門檻即無法辨識",
    "rotate5": "畫面斜角旋轉後亮度分布錯開，若關閉小角度轉正或角度上限不足，感知指紋無法抵抗斜角旋轉",
    "rotate10": "畫面斜角旋轉 10° 後需要較大轉正幅度，若關閉小角度轉正、角度上限低於 10° 或畫面裁切後細節不足即無法辨識",
    "rotate15": "斜角旋轉 15° 已超過第一關小角度轉正上限（預設 ±12°），若關閉第二關或畫面紋理不足即可能認不出來",
    "crop50": "畫面被裁掉四分之三面積，若關閉第二關或剩餘局部細節過少，仍可能認不出來",
    "sticker30": "大面積貼圖遮住了原本畫面，若關閉第二關或露出區域細節不足，仍可能認不出來",
    "recapture": "翻拍造成明顯梯形變形與反光雜訊，若關閉第二關或畫面過糊，仍可能認不出來",
    "heavy_watermark": "滿版高反差重複文字會蓋過原圖本身的局部紋理，連第二關也容易被字體干擾，屬於目前仍做不到的情況",
    "combo_crop_wm_color": "同時疊加大幅偏移裁切、滿版文字浮水印與強烈調色，剩餘可比對的原始細節過少，屬於目前仍做不到的情況",
    "crop25": "邊緣被裁掉太多，畫面構圖比例改變較大，剩餘區域仍不夠接近",
    "crop10": "邊緣裁切改變了原本構圖，剩餘區域的差異超過安全門檻",
    "screenshot": "新增的上下狀態列與邊框影響整體畫面，自動去邊框未能完全還原原本比例",
    "letterbox": "新增的黑邊與操作條影響畫面比例，自動去邊框未能完全還原",
    "watermark": "疊加的文字遮擋了部分畫面細節，讓指紋差異拉大",
    "clip": "擷取後的片段較短或合格影格數不足，未達影片比對所需的連續命中條件",
    "fps": "降低影格率後，抽樣到的影格時間點與原片錯開，無法湊足相符的影格數",
    "crf35": "大幅壓縮讓畫面細節流失較多，指紋差異超過安全門檻",
    "jpeg40": "大幅壓縮讓畫面細節流失較多，指紋差異超過安全門檻",
    "jpeg70": "壓縮後畫面細節有所改變，指紋差異超過安全門檻",
    "messaging": "縮圖與壓縮讓畫面細節流失較多，指紋差異超過安全門檻",
    "resize": "縮小尺寸後細節流失較多，指紋差異超過安全門檻",
    "brightness": "亮度調整改變了局部明暗對比，指紋差異超過安全門檻",
}


def _format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "未知大小"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def check_icloud_sync_path(target: Path | str) -> tuple[bool, str]:
    """檢查指定路徑是否位於可能被 iCloud 同步的資料夾（Desktop／Documents／iCloud Drive）。"""
    raw_path = Path(str(target).strip()).expanduser()
    candidates = [raw_path]
    try:
        resolved = raw_path.resolve()
        if resolved != raw_path:
            candidates.append(resolved)
    except OSError:
        pass

    home = Path.home().resolve()
    desktop = (home / "Desktop").resolve()
    documents = (home / "Documents").resolve()
    mobile_docs = (home / "Library" / "Mobile Documents").resolve()

    for p in candidates:
        parts_lower = [part.lower() for part in p.parts]
        if (
            "mobile documents" in parts_lower
            or "com~apple~clouddocs" in parts_lower
            or "icloud drive" in parts_lower
        ):
            return (
                True,
                "警告：你選擇的位置位於 iCloud Drive 同步路徑，原檔與變形副本可能會自動上傳到 iCloud 雲端。私密影像建議改存在家目錄底下（例如預設的 ~/性影像追蹤_自我測試紀錄）。",
            )
        try:
            if p == mobile_docs or mobile_docs in p.parents:
                return (
                    True,
                    "警告：你選擇的位置位於 iCloud Drive 同步路徑，原檔與變形副本可能會自動上傳到 iCloud 雲端。私密影像建議改存在家目錄底下（例如預設的 ~/性影像追蹤_自我測試紀錄）。",
                )
            if p == desktop or desktop in p.parents:
                return (
                    True,
                    "警告：你選擇的位置位於「桌面（Desktop）」，macOS 若開啟 iCloud 桌面與文件同步，原檔與變形副本會自動上傳雲端。建議改存在家目錄底下（例如預設的 ~/性影像追蹤_自我測試紀錄）。",
                )
            if p == documents or documents in p.parents:
                return (
                    True,
                    "警告：你選擇的位置位於「文件（Documents）」，macOS 若開啟 iCloud 桌面與文件同步，原檔與變形副本會自動上傳雲端。建議改存在家目錄底下（例如預設的 ~/性影像追蹤_自我測試紀錄）。",
                )
        except OSError:
            pass
    return False, ""


def build_overall_summary(result: dict[str, Any]) -> str:
    """產生頁首與紀錄清單共用的白話總結。"""
    rows = result.get("rows") or []
    variants = [r for r in rows if r.get("role") == "variant"]
    hit_count = sum(1 for r in variants if r.get("matched"))
    control = next((r for r in rows if r.get("role") == "control"), None)
    base = f"原檔變形 {len(variants)} 種中認出 {hit_count} 種"
    if control is None:
        return f"{base}（未加選無關照片對照）。"
    if control.get("low_quality"):
        return f"{base}；無關照片品質不足無法判定。"
    if control.get("matched"):
        return f"{base}；注意：無關照片被誤認為相似，請人工確認。"
    return f"{base}；無關照片沒有被誤認。"


def build_plain_explanation(
    *,
    key: str,
    label: str,
    media_type: str,
    matched: bool,
    distance: int | None,
    original_distance: int | None,
    match_source: str,
    match_detail: str,
    low_quality: bool,
    role: str = "variant",
    distance_threshold: int = META_DEFAULT_DISTANCE_THRESHOLD,
    region_strict_threshold: int = DEFAULT_REGION_STRICT_THRESHOLD,
    min_region_consensus: int = DEFAULT_REGION_CONSENSUS_MIN,
    quality_threshold: int = META_DEFAULT_QUALITY_THRESHOLD,
    min_video_match_frames: int = DEFAULT_MIN_VIDEO_MATCH_FRAMES,
    rotation_matched: bool = False,
    rotation_angle: float | None = None,
    estimated_tilt_deg: float | None = None,
    rotation_threshold: int | None = None,
    stage2_orb_matched: bool = False,
    orb2_inliers: int | None = None,
    orb2_threshold: int | None = None,
    orb2_median_distance: int | None = None,
) -> dict[str, str]:
    """將自我測試比對結果轉成一般人看得懂的白話主句與可展開的技術細節。"""
    action = _VARIANT_ACTIONS.get(key, f"經過「{label}」處理後")
    transform_description = _VARIANT_DESCRIPTIONS.get(key, label)
    if key == "fps" and label:
        transform_description = f"{label}，模擬流暢度降低的轉存版本。"

    dist_text = f"漢明距離 {distance} / {PDQ_BITS}" if distance is not None else "無可用距離"
    tech_parts = [dist_text]
    if original_distance is not None and original_distance != distance:
        tech_parts.append(f"原圖原方向距離 {original_distance} / {PDQ_BITS}")
    if stage2_orb_matched or match_source == "stage2_orb":
        thr_v = int(orb2_threshold) if orb2_threshold is not None else DEFAULT_STAGE2_ORB_MIN_INLIERS
        in_v = int(orb2_inliers) if orb2_inliers is not None else 0
        med_txt = f"，描述子距離中位數 {orb2_median_distance}/{photo_orb_features.DESCRIPTOR_BITS}" if orb2_median_distance is not None else ""
        tech_parts.append(f"第二關強化版 ORB 幾何內點：{in_v}（門檻 ≥{thr_v}{med_txt}）")
    if rotation_matched or match_source == "rotation":
        tilt_val = estimated_tilt_deg if estimated_tilt_deg is not None else (
            abs(rotation_angle) if rotation_angle is not None else None
        )
        if tilt_val is not None:
            tech_parts.append(f"自動轉正角度：約 {_format_angle_deg(tilt_val)}°")
        applied_rot_thr = (
            int(rotation_threshold)
            if rotation_threshold is not None
            else min(
                distance_threshold,
                ROTATION_VIDEO_FULL_DISTANCE_MAX if media_type == "video" else ROTATION_FULL_DISTANCE_MAX,
            )
        )
        tech_parts.append(f"本次轉正門檻：≤{applied_rot_thr}（一般 ≤{distance_threshold}）")
    if match_detail:
        tech_parts.append(f"比對判定：{match_detail}")
    if media_type == "image":
        orb2_thr_rule = int(orb2_threshold) if orb2_threshold is not None else DEFAULT_STAGE2_ORB_MIN_INLIERS
        tech_parts.append(
            f"門檻規則：第一關全圖 ≤{distance_threshold}（區塊須同方向 ≥{min_region_consensus} 區塊 ≤{distance_threshold} "
            f"或中心區塊 ≤{region_strict_threshold}；旋轉補救更嚴格：全圖 ≤{min(distance_threshold, ROTATION_FULL_DISTANCE_MAX)}、"
            f"多區塊 ≥{ROTATION_MIN_CONSENSUS} 且 ≤{min(distance_threshold, ROTATION_CONSENSUS_DISTANCE_MAX)} "
            f"或中心區塊 ≤{min(distance_threshold, region_strict_threshold, ROTATION_CENTER_STRICT_MAX)}；品質 ≥{quality_threshold}）；"
            f"第二關強化版 ORB（1,000 點、256-bit、RANSAC 單應性）：≥{orb2_thr_rule} 個幾何內點"
        )
    else:
        tech_parts.append(
            f"門檻規則：影格漢明距離 ≤{distance_threshold}（雙方至少 {min_video_match_frames} 個合格影格命中；"
            f"品質 ≥{quality_threshold}）"
        )
    technical_detail = " · ".join(tech_parts)

    # 反向對照（無關照片）
    if role == "control":
        if matched and (stage2_orb_matched or match_source == "stage2_orb"):
            thr_v = int(orb2_threshold) if orb2_threshold is not None else DEFAULT_STAGE2_ORB_MIN_INLIERS
            in_v = int(orb2_inliers) if orb2_inliers is not None else 0
            return {
                "status_badge": "誤認提醒",
                "plain_summary": (
                    f"⚠️ 注意（第二關疑似誤認）：這張無關照片在第二關找到 {in_v} 處畫面局部特徵對得上"
                    f"（達門檻 {thr_v} 處），請自己再看一眼確認兩張畫面是否其實有相同背景或重疊。"
                ),
                "technical_detail": technical_detail,
                "transform_description": transform_description,
            }
        if low_quality or distance is None:
            return {
                "status_badge": "無法判定",
                "plain_summary": "⚠️ 無法判定：這張無關照片畫面太單調或反差太低，指紋資訊不足，無法當作反向對照。",
                "technical_detail": technical_detail,
                "transform_description": transform_description,
            }
        if matched:
            return {
                "status_badge": "誤認提醒",
                "plain_summary": (
                    f"⚠️ 注意（可能誤認）：這張無關照片被判定成相似（{PDQ_BITS} 個比對點只有 {distance} 個不同，"
                    f"在 {distance_threshold} 個以內），請人工確認兩張畫面是否其實很接近。"
                ),
                "technical_detail": technical_detail,
                "transform_description": transform_description,
            }
        return {
            "status_badge": "正常未誤認",
            "plain_summary": (
                f"✅ 正常（沒有誤認）：這張無關照片與原檔差異很大（{PDQ_BITS} 個比對點有 {distance} 個不同，"
                f"超過 {distance_threshold} 個），工具正確分辨出不是同一份。"
            ),
            "technical_detail": technical_detail,
            "transform_description": transform_description,
        }

    # 第二關命中（即使第一關品質低或距離遠，只要第二關命中即優先呈現）
    if matched and (stage2_orb_matched or match_source == "stage2_orb"):
        thr_v = int(orb2_threshold) if orb2_threshold is not None else DEFAULT_STAGE2_ORB_MIN_INLIERS
        in_v = int(orb2_inliers) if orb2_inliers is not None else 0
        plain = (
            f"✅ 第二關認得出來（疑似，請自己再看一眼確認）：{action}，第一關直接比認不出來，"
            f"但第二關找到 {in_v} 處畫面局部特徵位置對得上（至少 {thr_v} 處才算達標）。"
        )
        return {
            "status_badge": "第二關疑似認出",
            "plain_summary": plain,
            "technical_detail": technical_detail,
            "transform_description": transform_description,
        }

    # 品質不足
    if low_quality or distance is None:
        return {
            "status_badge": "無法判定",
            "plain_summary": (
                f"⚠️ 無法判定：{action}，畫面過於單調或模糊，取出的指紋品質不足（未達品質門檻 {quality_threshold}），"
                "工具無法可靠比對。"
            ),
            "technical_detail": technical_detail,
            "transform_description": transform_description,
        }

    # 命中
    if matched:
        if rotation_matched or match_source == "rotation":
            tilt_val = estimated_tilt_deg if estimated_tilt_deg is not None else (
                abs(rotation_angle) if rotation_angle is not None else None
            )
            applied_rot_thr = (
                int(rotation_threshold)
                if rotation_threshold is not None
                else min(
                    distance_threshold,
                    ROTATION_VIDEO_FULL_DISTANCE_MAX if media_type == "video" else ROTATION_FULL_DISTANCE_MAX,
                )
            )
            body = format_rotation_match_plain(
                tilt_val,
                distance,
                applied_rot_thr,
                distance_threshold,
                is_video_query=(media_type == "video"),
                target_is_image=(media_type == "image"),
            )
            plain = f"✅ 認得出來：{body}。"
        elif match_source == "deborder":
            if original_distance is not None and original_distance > distance_threshold:
                plain = (
                    f"✅ 認得出來：{action}，直接比差 {original_distance} 點（超過 {distance_threshold}），"
                    f"但工具自動去掉黑邊／邊框後只差 {distance} 點（{distance_threshold} 個以內就算同一份）。"
                )
            else:
                plain = (
                    f"✅ 認得出來：{action}，工具自動去掉邊框後順利比對出來"
                    f"（{PDQ_BITS} 個比對點有 {distance} 個不同，{distance_threshold} 個以內就算同一份）。"
                )
        elif match_source in ("region_consensus", "region_strict", "region_any"):
            if original_distance is not None and original_distance > distance_threshold:
                plain = (
                    f"✅ 認得出來：{action}，整張直接比差 {original_distance} 點（超過 {distance_threshold}），"
                    f"但工具改比畫面內部區塊後認出同一份（最接近區塊只差 {distance} 點）。"
                )
            else:
                plain = (
                    f"✅ 認得出來：{action}，工具透過比對畫面內部區塊認出是同一份"
                    f"（最接近區塊只差 {distance} 點）。"
                )
        elif original_distance is not None and original_distance > distance_threshold:
            plain = (
                f"✅ 認得出來：{action}，原本方向直接比差 {original_distance} 點（超過 {distance_threshold}），"
                f"但工具自動轉向／翻轉比對後只差 {distance} 點（{distance_threshold} 個以內就算同一份）。"
            )
        elif distance <= 5:
            plain = (
                f"✅ 認得出來：{action}，指紋與原檔幾乎相同"
                f"（{PDQ_BITS} 個比對點有 {distance} 個不同，{distance_threshold} 個以內就算同一份）。"
            )
        else:
            plain = (
                f"✅ 認得出來：{action}，指紋仍與原檔非常接近"
                f"（{PDQ_BITS} 個比對點有 {distance} 個不同，{distance_threshold} 個以內就算同一份）。"
            )
        return {
            "status_badge": "認得出來",
            "plain_summary": plain,
            "technical_detail": technical_detail,
            "transform_description": transform_description,
        }

    # 未命中
    reason = _MISS_REASONS.get(key, "因為畫面變化幅度較大，指紋差異超過安全門檻")
    if distance <= distance_threshold:
        if media_type == "video":
            plain = (
                f"❌ 認不出來：{action}，雖然有單一畫面接近（最近差 {distance} 點），"
                f"但相符影格數量不足（至少需 {min_video_match_frames} 格），{reason}。"
            )
        else:
            plain = (
                f"❌ 認不出來：{action}，雖然局部有接近之處（最近差 {distance} 點），"
                f"但未達多區塊一致或嚴格中心門檻（≤{region_strict_threshold}），{reason}。"
            )
    else:
        plain = (
            f"❌ 認不出來：{action}，指紋差異太大"
            f"（{PDQ_BITS} 個比對點有 {distance} 個不同，超過 {distance_threshold} 個的門檻），{reason}。"
        )
    return {
        "status_badge": "認不出來",
        "plain_summary": plain,
        "technical_detail": technical_detail,
        "transform_description": transform_description,
    }


def _jpeg_bytes(image: Image.Image, quality: int) -> tuple[Image.Image, bytes]:
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality)
        raw = buffer.getvalue()
    with Image.open(io.BytesIO(raw)) as decoded:
        return decoded.convert("RGB"), raw


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    decoded, _ = _jpeg_bytes(image, quality)
    return decoded


def _shrink(image: Image.Image, scale: float) -> Image.Image:
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _crop(image: Image.Image, proportion: float) -> Image.Image:
    x = min(round(image.width * proportion / 2), (image.width - 1) // 2)
    y = min(round(image.height * proportion / 2), (image.height - 1) // 2)
    return image.crop((x, y, image.width - x, image.height - y))


def _screenshot(image: Image.Image) -> Image.Image:
    bar = max(14, round(image.height * 0.10))
    framed = ImageOps.expand(image, border=(0, bar, 0, bar), fill=(26, 30, 34))
    draw = ImageDraw.Draw(framed)
    draw.text((max(1, image.width // 20), bar / 2), "9:41", fill="white", anchor="lm")
    draw.line(
        (image.width * 0.34, framed.height - bar / 2, image.width * 0.66, framed.height - bar / 2),
        fill="white", width=max(1, bar // 8),
    )
    return framed


def _watermark(image: Image.Image) -> Image.Image:
    text_layer = Image.new("RGBA", image.size)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", max(12, image.width // 12))
    except OSError:
        font = ImageFont.load_default()
    ImageDraw.Draw(text_layer).text(
        (image.width * 0.08, image.height * 0.78), "DEMO WATERMARK",
        font=font, fill=(255, 255, 255, 195), stroke_width=1, stroke_fill=(0, 0, 0, 140),
    )
    return Image.alpha_composite(image.convert("RGBA"), text_layer).convert("RGB")


def _rotate_small(image: Image.Image, angle: float) -> Image.Image:
    return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(24, 24, 24))


def _load_self_test_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _sticker_occlude(image: Image.Image) -> Image.Image:
    out = image.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    side1 = math.sqrt(w * h * 0.30 * 0.72)
    rw1, rh1 = int(side1 * 1.15), int(side1 * 0.87)
    cx1, cy1 = int(w * 0.50), int(h * 0.44)
    box1 = (cx1 - rw1 // 2, cy1 - rh1 // 2, cx1 + rw1 // 2, cy1 + rh1 // 2)
    draw.rounded_rectangle(
        box1, radius=max(10, min(rw1, rh1) // 5),
        fill=(255, 206, 48), outline=(255, 255, 255), width=max(3, w // 120),
    )
    eye_r = max(4, rw1 // 14)
    draw.ellipse((cx1 - rw1 // 4 - eye_r, cy1 - rh1 // 6 - eye_r, cx1 - rw1 // 4 + eye_r, cy1 - rh1 // 6 + eye_r), fill=(35, 35, 35))
    draw.ellipse((cx1 + rw1 // 4 - eye_r, cy1 - rh1 // 6 - eye_r, cx1 + rw1 // 4 + eye_r, cy1 - rh1 // 6 + eye_r), fill=(35, 35, 35))
    draw.arc((cx1 - rw1 // 4, cy1 - rh1 // 10, cx1 + rw1 // 4, cy1 + rh1 // 4), start=15, end=165, fill=(35, 35, 35), width=max(3, w // 110))
    side2 = math.sqrt(w * h * 0.30 * 0.28)
    rw2, rh2 = int(side2), int(side2)
    cx2, cy2 = int(w * 0.24), int(h * 0.74)
    draw.ellipse(
        (cx2 - rw2 // 2, cy2 - rh2 // 2, cx2 + rw2 // 2, cy2 + rh2 // 2),
        fill=(64, 196, 255), outline=(255, 255, 255), width=max(2, w // 150),
    )
    return out


def _recapture_perspective(image: Image.Image) -> tuple[Image.Image, bytes]:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    s = 0.16
    dst = np.float32([
        [w * s, h * (s * 0.45)],
        [w * (1 - s * 0.45), h * (s * 0.15)],
        [w * (1 - s * 0.10), h * (1 - s * 0.35)],
        [w * (s * 0.30), h * (1 - s * 0.85)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        arr, M, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 20, 24),
    )
    f = warped.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    glare = 36.0 * np.exp(-(((xx / w - 0.28) ** 2) / 0.12 + ((yy / h - 0.22) ** 2) / 0.12))
    moire = 6.5 * np.sin(2 * np.pi * (yy / 5.5 + xx / 37.0))
    tint = np.array([0.96, 1.00, 1.08], dtype=np.float32)
    f = np.clip(f * tint + glare[:, :, None] + moire[:, :, None], 0, 255).astype(np.uint8)
    out = Image.fromarray(f).filter(ImageFilter.GaussianBlur(radius=0.8))
    return _jpeg_bytes(out, 65)


def _heavy_watermark(image: Image.Image) -> Image.Image:
    w, h = image.size
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bar_h = max(24, int(round(h * 0.14)))
    draw.rectangle((0, h - bar_h, w, h), fill=(15, 15, 18, 215))
    font_bar = _load_self_test_font(max(14, bar_h // 2))
    draw.text((int(w * 0.05), h - int(bar_h * 0.78)), "REPOST @CHANNEL_2026  #DAILY", fill=(255, 245, 210, 245), font=font_bar)

    wm_layer = Image.new("RGBA", (int(w * 1.6), int(h * 1.6)), (0, 0, 0, 0))
    wm_draw = ImageDraw.Draw(wm_layer)
    font_wm = _load_self_test_font(max(18, min(w, h) // 13))
    step_y = max(42, int(h * 0.20))
    step_x = max(130, int(w * 0.54))
    text = "@SAMPLE_WATERMARK"
    for y in range(0, wm_layer.height, step_y):
        for x in range(0, wm_layer.width, step_x):
            wm_draw.rectangle((x - 6, y - 4, x + int(step_x * 0.78), y + int(step_y * 0.48)), fill=(0, 0, 0, 110))
            wm_draw.text((x, y), text, fill=(255, 255, 255, 215), font=font_wm)
    wm_rot = wm_layer.rotate(24, resample=Image.Resampling.BICUBIC)
    ox = (wm_rot.width - w) // 2
    oy = (wm_rot.height - h) // 2
    wm_crop = wm_rot.crop((ox, oy, ox + w, oy + h))
    return Image.alpha_composite(Image.alpha_composite(base, wm_crop), overlay).convert("RGB")


def _combo_crop_wm_color(image: Image.Image) -> tuple[Image.Image, bytes]:
    w, h = image.size
    x0 = int(round(w * 0.08))
    y0 = int(round(h * 0.05))
    cw = max(48, int(round(w * 0.60)))
    ch = max(48, int(round(h * 0.60)))
    cropped = image.crop((x0, y0, min(w, x0 + cw), min(h, y0 + ch)))
    wm = _heavy_watermark(cropped)
    arr = np.asarray(wm, dtype=np.float32)
    gains = np.array([1.22, 0.98, 0.72], dtype=np.float32)
    bias = np.array([18.0, 6.0, -14.0], dtype=np.float32)
    arr = np.clip(arr * gains + bias, 0, 255)
    hh, ww = arr.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww]
    dist2 = ((xx - ww / 2) / max(1.0, ww / 2)) ** 2 + ((yy - hh / 2) / max(1.0, hh / 2)) ** 2
    vig = np.clip(1.0 - 0.42 * dist2, 0.42, 1.0)[:, :, None]
    out = Image.fromarray(np.clip(arr * vig, 0, 255).astype(np.uint8))
    out = ImageEnhance.Color(out).enhance(1.65)
    return _jpeg_bytes(out, 60)


def _image_variants_with_bytes(image: Image.Image) -> Iterator[tuple[str, str, Image.Image, bytes | None, str, str]]:
    jpeg70_img, jpeg70_raw = _jpeg_bytes(image, 70)
    yield "jpeg70", "JPEG 壓縮（品質 70）", jpeg70_img, jpeg70_raw, ".jpg", "image/jpeg"
    jpeg40_img, jpeg40_raw = _jpeg_bytes(image, 40)
    yield "jpeg40", "JPEG 壓縮（品質 40）", jpeg40_img, jpeg40_raw, ".jpg", "image/jpeg"
    yield "resize", "縮到一半", _shrink(image, 0.5), None, ".png", "image/png"
    scale = min(1.0, 1280 / max(image.size))
    msg_img, msg_raw = _jpeg_bytes(_shrink(image, scale), 75)
    yield "messaging", "模擬 LINE／IG 轉傳（長邊上限 1280、JPEG 75）", msg_img, msg_raw, ".jpg", "image/jpeg"
    yield "screenshot", "模擬手機截圖（上下狀態列／邊框）", _screenshot(image), None, ".png", "image/png"
    yield "crop10", "裁掉 10%", _crop(image, 0.10), None, ".png", "image/png"
    yield "crop25", "裁掉 25%", _crop(image, 0.25), None, ".png", "image/png"
    yield "watermark", "加文字浮水印", _watermark(image), None, ".png", "image/png"
    yield "brightness", "亮度 +20%", ImageEnhance.Brightness(image).enhance(1.20), None, ".png", "image/png"
    yield "flip", "水平翻轉", ImageOps.mirror(image), None, ".png", "image/png"
    yield "rotate", "順時針旋轉 90°", image.transpose(Image.Transpose.ROTATE_270), None, ".png", "image/png"
    yield "rotate3", "斜角旋轉 3°", _rotate_small(image, 3.0), None, ".png", "image/png"
    yield "rotate5", "斜角旋轉 5°", _rotate_small(image, 5.0), None, ".png", "image/png"
    yield "rotate10", "斜角旋轉 10°", _rotate_small(image, 10.0), None, ".png", "image/png"
    yield "rotate15", "斜角旋轉 15°", _rotate_small(image, 15.0), None, ".png", "image/png"
    yield "crop50", "大幅裁切（中心保留 50%）", _crop(image, 0.50), None, ".png", "image/png"
    yield "sticker30", "貼圖遮擋（彩色貼圖約 30%）", _sticker_occlude(image), None, ".png", "image/png"
    recap_img, recap_raw = _recapture_perspective(image)
    yield "recapture", "翻拍透視（16% 梯形＋反光＋摩爾紋）", recap_img, recap_raw, ".jpg", "image/jpeg"
    hwm_img, hwm_raw = _jpeg_bytes(_heavy_watermark(image), 82)
    yield "heavy_watermark", "大面積文字浮水印（極限測試）", hwm_img, hwm_raw, ".jpg", "image/jpeg"
    combo_img, combo_raw = _combo_crop_wm_color(image)
    yield "combo_crop_wm_color", "組合變形（偏移裁切＋滿版浮水印＋調色）", combo_img, combo_raw, ".jpg", "image/jpeg"


def _image_variants(image: Image.Image) -> Iterator[tuple[str, str, Image.Image]]:
    for key, label, variant, _raw, _ext, _mime in _image_variants_with_bytes(image):
        yield key, label, variant


def _extract_frame_jpg(video_path: Path, timestamp_s: float, out_path: Path) -> tuple[int, int]:
    """使用 FFmpeg 擷取單一代表影格為 JPEG（權限 0600），回傳 (width, height)。"""
    attempts = []
    if timestamp_s > 0.01:
        attempts.append(["-ss", f"{timestamp_s:.3f}"])
    attempts.append([])
    for seek_args in attempts:
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", *LOCAL_VIDEO_INPUT_OPTIONS,
                *seek_args, "-i", str(video_path),
                "-map", "0:v:0", "-frames:v", "1", "-q:v", "3", "-y", str(out_path),
            ],
            capture_output=True,
        )
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            os.chmod(out_path, 0o600)
            with Image.open(out_path) as img:
                return img.width, img.height
    raise RuntimeError(f"無法從影片擷取預覽影格：{video_path.name}")


def _save_preview_jpg(image: Image.Image, out_path: Path, max_side: int = 1280) -> None:
    preview = image
    if max(image.size) > max_side:
        scale = max_side / max(image.size)
        preview = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    preview.save(out_path, format="JPEG", quality=88)
    os.chmod(out_path, 0o600)


def _video_variants(
    path: Path,
    ref: dict[str, Any],
    directory: Path,
    artifact_dir: Path | None = None,
    preview_dir: Path | None = None,
) -> Iterator[tuple[str, str, list[dict[str, Any]], dict[str, Any] | None]]:
    fps = min(10.0, ref["source_fps"] / 2)
    duration_s = float(ref.get("duration_s") or 0.0)
    start = max(0.0, (duration_s - 3.0) / 2)
    mid_ts = duration_s * 0.5 if duration_s > 0.2 else 0.0
    clip_dur = min(3.0, max(0.0, duration_s - start))
    clip_var_ts = clip_dur * 0.5 if clip_dur > 0.2 else 0.0
    clip_orig_ts = start + clip_var_ts

    letterbox_vf = (
        "pad=iw:trunc(ih*1.28/2)*2:0:trunc(ih*0.14/2)*2:color=#121212,"
        "drawbox=x=iw*0.33:y=ih-14:w=iw*0.34:h=4:color=white@0.85:t=fill"
    )
    variations = (
        ("crf35", "影片轉碼（H.264 CRF 35）", [], [], "35", mid_ts, mid_ts, "original_mid.jpg"),
        ("clip", "擷取中段（最長 3 秒）", ["-ss", f"{start:.3f}"], ["-t", "3"], "23", clip_orig_ts, clip_var_ts, "original_clip.jpg"),
        ("fps", f"降低影格率至 {fps:g} fps", [], ["-vf", f"fps={fps:g}"], "23", mid_ts, mid_ts, "original_mid.jpg"),
        ("letterbox", "模擬手機螢幕錄影（上下黑邊與操作條）", [], ["-vf", letterbox_vf], "23", mid_ts, mid_ts, "original_mid.jpg"),
    )

    p_root = preview_dir or artifact_dir
    if artifact_dir is not None and p_root is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(artifact_dir, 0o700)
        p_root.mkdir(parents=True, exist_ok=True)
        os.chmod(p_root, 0o700)
        extracted_originals: dict[str, tuple[int, int]] = {}
        orig_mid_path = p_root / "original_mid.jpg"
        extracted_originals["original_mid.jpg"] = _extract_frame_jpg(path, mid_ts, orig_mid_path)
        if abs(clip_orig_ts - mid_ts) > 0.05:
            orig_clip_path = p_root / "original_clip.jpg"
            extracted_originals["original_clip.jpg"] = _extract_frame_jpg(path, clip_orig_ts, orig_clip_path)
        else:
            extracted_originals["original_clip.jpg"] = extracted_originals["original_mid.jpg"]

    ctx = nullcontext(str(artifact_dir)) if artifact_dir is not None else tempfile.TemporaryDirectory(
        dir=directory, prefix="self-test-"
    )
    with ctx as target_dir:
        out_root = Path(target_dir)
        for key, label, before_input, output_options, crf, orig_ts, var_ts, orig_preview in variations:
            filename = _VARIANT_FILENAMES.get(key, f"{key}.mp4") if artifact_dir is not None else f"{key}.mp4"
            variant = out_root / filename
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-v", "error", *LOCAL_VIDEO_INPUT_OPTIONS, *before_input,
                        "-i", str(path), "-map", "0:v:0", "-an", "-map_metadata", "-1",
                        *output_options, "-c:v", "libx264", "-preset", "veryfast", "-crf", crf,
                        "-movflags", "+faststart", str(variant),
                    ],
                    capture_output=True, check=True,
                )
                if artifact_dir is not None:
                    os.chmod(variant, 0o600)
                frames = extract_video_vpdq(variant, include_dihedral=True, include_deborder=True)["frames"]
                artifact_meta: dict[str, Any] | None = None
                if artifact_dir is not None and p_root is not None:
                    preview_name = f"preview_{key}.jpg"
                    var_w, var_h = _extract_frame_jpg(variant, var_ts, p_root / preview_name)
                    actual_orig_preview = (
                        orig_preview if (p_root / orig_preview).is_file() else "original_mid.jpg"
                    )
                    artifact_meta = {
                        "filename": variant.name,
                        "preview_file": preview_name,
                        "original_preview_file": actual_orig_preview,
                        "mime_type": "video/mp4",
                        "width": var_w,
                        "height": var_h,
                        "file_size": variant.stat().st_size,
                        "original_timestamp_s": round(orig_ts, 2),
                        "variant_timestamp_s": round(var_ts, 2),
                    }
            finally:
                if artifact_dir is None:
                    variant.unlink(missing_ok=True)
            yield key, label, frames, artifact_meta


def _comparison(
    key: str,
    label: str,
    media_type: str,
    frames: list[dict[str, Any]],
    reference: dict[str, Any],
    comparison_role: str = "variant",
    artifact: dict[str, Any] | None = None,
    *,
    result_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if result_override is not None:
        result = result_override
    else:
        result = match_fingerprint_frames(
            media_type, frames, reference, META_DEFAULT_DISTANCE_THRESHOLD,
            META_DEFAULT_QUALITY_THRESHOLD, True, DEFAULT_MIN_VIDEO_MATCH_FRAMES,
            region_mode=DEFAULT_REGION_MODE,
            region_strict_threshold=DEFAULT_REGION_STRICT_THRESHOLD,
            min_region_consensus=DEFAULT_REGION_CONSENSUS_MIN,
            include_video_deborder=True,
        )
    if media_type == "image" and reference["media_type"] == "image":
        query = frames[0]
        raw = hamming_distance_hex(query["pdq_hex"], reference["pdq_hex"])
        distance = result["min_distance"]
    else:
        raw = result.get("original_distance")
        if raw is None:
            raw = match_fingerprint_frames(
                media_type, frames, reference, META_DEFAULT_DISTANCE_THRESHOLD,
                META_DEFAULT_QUALITY_THRESHOLD, False, DEFAULT_MIN_VIDEO_MATCH_FRAMES,
                include_video_deborder=False,
            )["min_distance"]
        distance = result["min_distance"]

    plain = build_plain_explanation(
        key=key,
        label=label,
        media_type=media_type,
        matched=result["matched"],
        distance=distance,
        original_distance=raw,
        match_source=result.get("match_source", "none"),
        match_detail=result.get("match_detail", ""),
        low_quality=result["low_quality_warning"],
        role=comparison_role,
        rotation_matched=bool(result.get("rotation_matched")),
        rotation_angle=result.get("rotation_angle"),
        estimated_tilt_deg=result.get("estimated_tilt_deg"),
        rotation_threshold=result.get("rotation_threshold"),
        stage2_orb_matched=bool(result.get("stage2_orb_matched")),
        orb2_inliers=result.get("orb2_inliers"),
        orb2_threshold=result.get("orb2_threshold"),
        orb2_median_distance=result.get("orb2_median_distance"),
    )
    row: dict[str, Any] = {
        "key": key,
        "label": label,
        "role": comparison_role,
        "matched": result["matched"],
        "distance": distance,
        "original_distance": raw,
        "match_source": result.get("match_source", "none"),
        "match_detail": result.get("match_detail", ""),
        "rotation_matched": bool(result.get("rotation_matched")),
        "rotation_angle": result.get("rotation_angle"),
        "estimated_tilt_deg": result.get("estimated_tilt_deg"),
        "rotation_threshold": result.get("rotation_threshold"),
        "stage2_orb_matched": bool(result.get("stage2_orb_matched")),
        "orb2_inliers": result.get("orb2_inliers"),
        "orb2_threshold": result.get("orb2_threshold"),
        "orb2_median_distance": result.get("orb2_median_distance"),
        "low_quality": result["low_quality_warning"],
        "status_badge": plain["status_badge"],
        "plain_summary": plain["plain_summary"],
        "technical_detail": plain["technical_detail"],
        "transform_description": plain["transform_description"],
    }
    if artifact is not None:
        row["artifact"] = artifact
    return row


def run_self_test(
    source: Path,
    unrelated_photo: Path | None,
    directory: Path,
    *,
    artifact_dir: Path | None = None,
    preview_subdir: str | None = ".previews",
    allow_small_rotation: bool = DEFAULT_ALLOW_SMALL_ROTATION,
    max_rotation_angle: int = DEFAULT_MAX_ROTATION_ANGLE,
    enable_stage2_orb: bool = DEFAULT_ENABLE_STAGE2_ORB,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    effective_max_angle = clamp_max_rotation_angle(max_rotation_angle) if allow_small_rotation else 0
    media_type = "image" if source.suffix.lower() in IMAGE_EXTS else "video"
    rows: list[dict[str, Any]] = []
    original_info: dict[str, Any] = {
        "media_type": media_type,
        "file_size": source.stat().st_size if source.is_file() else None,
    }

    preview_dir: Path | None = None
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(artifact_dir, 0o700)
        preview_dir = (artifact_dir / preview_subdir) if preview_subdir else artifact_dir
        preview_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(preview_dir, 0o700)

    total = IMAGE_VARIANT_COUNT if media_type == "image" else VIDEO_VARIANT_COUNT
    resize_notes: list[str] = []

    def report(stage: str, current: int = 0) -> None:
        if progress_cb is not None:
            progress_cb(stage, current, total)

    report("loading")
    other_rgb: np.ndarray | None = None
    if unrelated_photo is not None:
        # 先讀無關照片，讀不了就立刻回報，不必等所有變形做完
        with _failure_stage(ROLE_CONTROL):
            other_rgb, control_dims = _load_for_self_test(unrelated_photo, directory)
        control_note = _resize_note(ROLE_CONTROL, control_dims)

    with _failure_stage(ROLE_SOURCE, media_type):
        if media_type == "image":
            rgb, source_dims = _load_for_self_test(source, directory)
            source_note = _resize_note(ROLE_SOURCE, source_dims)
            if source_note:
                resize_notes.append(source_note)
                original_info["tested_width"] = source_dims["tested_width"]
                original_info["tested_height"] = source_dims["tested_height"]
            original = image_query_frame(rgb, check_dihedral=False, include_regions=True, include_deborder=True)
            orb_raw = photo_orb_features.pack_features(photo_orb_features.extract_features(rgb))
            reference = {
                "id": "self-test",
                "media_type": "image",
                "pdq_hex": original["pdq_hex"],
                "regions": original.get("regions", []),
                "frames": [original],
                **({"local_features": orb_raw} if orb_raw else {}),
            }
            image = Image.fromarray(rgb)
            original_info["width"] = source_dims["width"]
            original_info["height"] = source_dims["height"]
            if preview_dir is not None:
                _save_preview_jpg(image, preview_dir / "original_preview.jpg")
                original_info["preview_file"] = "original_preview.jpg"

            report("variant", 1)
            for key, label, variant, encoded_bytes, ext, mime_type in _image_variants_with_bytes(image):
                artifact_meta: dict[str, Any] | None = None
                if artifact_dir is not None:
                    out_name = _VARIANT_FILENAMES.get(key, f"{key}{ext}")
                    out_path = artifact_dir / out_name
                    if encoded_bytes is not None:
                        out_path.write_bytes(encoded_bytes)
                    else:
                        variant.save(out_path, format="PNG")
                    os.chmod(out_path, 0o600)
                    artifact_meta = {
                        "filename": out_name,
                        "preview_file": out_name,
                        "original_preview_file": "original_preview.jpg",
                        "mime_type": mime_type,
                        "width": variant.width,
                        "height": variant.height,
                        "file_size": out_path.stat().st_size,
                    }
                var_rgb = np.ascontiguousarray(np.asarray(variant, dtype=np.uint8))
                frame, match_res = match_image_rgb(
                    var_rgb,
                    reference,
                    distance_threshold=META_DEFAULT_DISTANCE_THRESHOLD,
                    quality_threshold=META_DEFAULT_QUALITY_THRESHOLD,
                    check_dihedral=True,
                    min_video_match_frames=DEFAULT_MIN_VIDEO_MATCH_FRAMES,
                    region_mode=DEFAULT_REGION_MODE,
                    region_strict_threshold=DEFAULT_REGION_STRICT_THRESHOLD,
                    min_region_consensus=DEFAULT_REGION_CONSENSUS_MIN,
                    include_video_deborder=True,
                    allow_small_rotation=bool(allow_small_rotation),
                    max_rotation_angle=effective_max_angle,
                    enable_stage2_orb=bool(enable_stage2_orb),
                )
                rows.append(
                    _comparison(
                        key, label, "image", [frame], reference,
                        artifact=artifact_meta, result_override=match_res,
                    )
                )
                if len(rows) < total:
                    report("variant", len(rows) + 1)
        else:
            reference = build_fingerprint_entry(source, "自我測試原始檔", tmp_dir=directory)
            original_info["duration_s"] = round(float(reference.get("duration_s") or 0.0), 2)
            original_info["fps"] = round(float(reference.get("source_fps") or 0.0), 2)
            report("variant", 1)
            for key, label, frames, artifact_meta in _video_variants(
                source, reference, directory, artifact_dir=artifact_dir, preview_dir=preview_dir
            ):
                rows.append(_comparison(key, label, "video", frames, reference, artifact=artifact_meta))
                if len(rows) < total:
                    report("variant", len(rows) + 1)
            if preview_dir is not None and (preview_dir / "original_mid.jpg").is_file():
                with Image.open(preview_dir / "original_mid.jpg") as orig_frame:
                    original_info["width"] = orig_frame.width
                    original_info["height"] = orig_frame.height
                original_info["preview_file"] = "original_mid.jpg"

    if other_rgb is not None:
        with _failure_stage(ROLE_CONTROL):
            report("control")
            if control_note:
                resize_notes.append(control_note)
            other, other_res = match_image_rgb(
                other_rgb,
                reference,
                distance_threshold=META_DEFAULT_DISTANCE_THRESHOLD,
                quality_threshold=META_DEFAULT_QUALITY_THRESHOLD,
                check_dihedral=True,
                min_video_match_frames=DEFAULT_MIN_VIDEO_MATCH_FRAMES,
                region_mode=DEFAULT_REGION_MODE,
                region_strict_threshold=DEFAULT_REGION_STRICT_THRESHOLD,
                min_region_consensus=DEFAULT_REGION_CONSENSUS_MIN,
                include_video_deborder=True,
                allow_small_rotation=bool(allow_small_rotation),
                max_rotation_angle=effective_max_angle,
                enable_stage2_orb=bool(enable_stage2_orb),
            )
            control_artifact: dict[str, Any] | None = None
            if preview_dir is not None:
                control_img = Image.fromarray(other_rgb)
                _save_preview_jpg(control_img, preview_dir / "control_preview.jpg")
                control_artifact = {
                    "filename": None,
                    "preview_file": "control_preview.jpg",
                    "original_preview_file": original_info.get("preview_file"),
                    "mime_type": "image/jpeg",
                    "width": control_img.width,
                    "height": control_img.height,
                    "file_size": unrelated_photo.stat().st_size if unrelated_photo.is_file() else None,
                }
            rows.append(_comparison(
                "unrelated", "無關照片（反向對照）", "image", [other], reference, "control",
                artifact=control_artifact, result_override=other_res,
            ))

    result: dict[str, Any] = {
        "media_type": media_type,
        "distance_threshold": META_DEFAULT_DISTANCE_THRESHOLD,
        "quality_threshold": META_DEFAULT_QUALITY_THRESHOLD,
        "region_mode": DEFAULT_REGION_MODE,
        "region_strict_threshold": DEFAULT_REGION_STRICT_THRESHOLD,
        "min_region_consensus": DEFAULT_REGION_CONSENSUS_MIN,
        "min_video_match_frames": DEFAULT_MIN_VIDEO_MATCH_FRAMES,
        "allow_small_rotation": bool(allow_small_rotation),
        "max_rotation_angle": effective_max_angle,
        "enable_stage2_orb": bool(enable_stage2_orb),
        "stage2_orb_min_inliers": DEFAULT_STAGE2_ORB_MIN_INLIERS,
        "original_info": original_info,
        "resize_notes": resize_notes,
        "rows": rows,
    }
    result["overall_summary"] = build_overall_summary(result)
    return result


def build_self_test_report_text(result: dict[str, Any]) -> str:
    """產生附在紀錄資料夾與下載 ZIP 內的繁體中文白話 README.txt 內容。"""
    threshold = result.get("distance_threshold", META_DEFAULT_DISTANCE_THRESHOLD)
    media_label = "照片" if result.get("media_type") == "image" else "影片"
    orig = result.get("original_info") or {}
    rows = result.get("rows") or []
    variants = [r for r in rows if r.get("role") == "variant"]
    control = next((r for r in rows if r.get("role") == "control"), None)
    overall = result.get("overall_summary") or build_overall_summary(result)

    orig_dims = (
        f"{orig['width']}×{orig['height']}"
        if orig.get("width") and orig.get("height")
        else "未知尺寸"
    )
    orig_size = _format_bytes(orig.get("file_size"))
    if orig.get("tested_width") and orig.get("tested_height"):
        variant_base = f"測試用 {orig['tested_width']}×{orig['tested_height']}（原檔 {orig_dims}，{orig_size}）"
    else:
        variant_base = f"原檔 {orig_dims}（{orig_size}）"

    lines = [
        "【指紋自我測試 — 變形檔案與比對結果說明】",
        "",
        f"⚠️ 隱私提醒：{DOWNLOAD_PRIVACY_REMINDER}。",
        "",
        "■ 什麼是「指紋」與「差幾個點」？",
        f"  工具會把畫面濃縮成 {PDQ_BITS} 個特徵點（無法反推還原原圖）。",
        f"  比對兩張畫面時，只要不同之處在 {threshold} 個以內，就算高度相似（同一份）；0 個不同代表幾乎完全一致。",
        "",
        "■ 本次測試總結",
        f"  總結：{overall}",
    ]
    if result.get("created_at_display"):
        lines.append(f"  測試時間：{result['created_at_display']}")
    if result.get("record_id"):
        lines.append(f"  紀錄編號：{result['record_id']}")
    lines.extend([
        f"  原始檔類型：{media_label}",
        f"  原始檔副本：{result.get('original_file') or '（未另存）'}（{orig_dims}，{orig_size}）",
    ])
    if result.get("allow_small_rotation", DEFAULT_ALLOW_SMALL_ROTATION) and result.get("max_rotation_angle", DEFAULT_MAX_ROTATION_ANGLE):
        lines.append(f"  小角度歪斜設定：開啟（上限 ±{result.get('max_rotation_angle', DEFAULT_MAX_ROTATION_ANGLE)}°，只在原方向認不出時才自動轉正試比）")
    else:
        lines.append("  小角度歪斜設定：關閉")
    if result.get("enable_stage2_orb", DEFAULT_ENABLE_STAGE2_ORB):
        orb2_thr = result.get("stage2_orb_min_inliers", DEFAULT_STAGE2_ORB_MIN_INLIERS)
        lines.append(
            f"  第二關（找大幅裁切／遮擋／翻拍）：開啟（只在第一關認不出照片時啟用，需至少 {orb2_thr} 處局部特徵位置對得上；命中屬疑似結果，請自己再看一眼確認）"
        )
    else:
        lines.append("  第二關（找大幅裁切／遮擋／翻拍）：關閉")
    lines.extend(f"  注意：{note}" for note in result.get("resize_notes") or [])
    if orig.get("duration_s") is not None:
        lines.append(f"  原始影片長度：約 {orig['duration_s']} 秒（{orig.get('fps', '?')} fps）")
    lines.extend(["", "■ 一、原檔的變形版本（應該認得出來）", ""])

    for idx, row in enumerate(variants, 1):
        art = row.get("artifact") or {}
        fname = art.get("filename") or "（未附檔）"
        var_dims = (
            f"{art['width']}×{art['height']}"
            if art.get("width") and art.get("height")
            else "未知尺寸"
        )
        var_size = _format_bytes(art.get("file_size"))
        lines.extend([
            f"{idx}. {row.get('label', row.get('key'))}",
            f"   檔案名稱：{fname}",
            f"   做了什麼變形：{row.get('transform_description', '')}",
            f"   檔案規格變化：{variant_base}→ 變形後 {var_dims}（{var_size}）",
            f"   白話比對結果：{row.get('plain_summary', '')}",
            f"   技術細節：{row.get('technical_detail', '')}",
            "",
        ])

    lines.append("■ 二、無關照片對照（應該認不出來）")
    lines.append("")
    if control is not None:
        if result.get("control_file"):
            lines.append(f"   對照副本：{result['control_file']}")
        lines.extend([
            f"   白話比對結果：{control.get('plain_summary', '')}",
            f"   技術細節：{control.get('technical_detail', '')}",
            "",
        ])
    else:
        lines.extend([
            "   本次未加選無關照片對照。",
            "",
        ])

    return "\n".join(lines)


def build_self_test_zip_bytes(result: dict[str, Any], artifact_dir: Path) -> bytes:
    """將自我測試紀錄資料夾內的原檔、所有變形檔、對照檔、result.json 與 README.txt 打包成 ZIP。"""
    buf = io.BytesIO()
    readme_path = artifact_dir / "README.txt"
    readme_bytes = readme_path.read_bytes() if readme_path.is_file() else build_self_test_report_text(result).encode("utf-8")
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", readme_bytes)
        result_json = artifact_dir / "result.json"
        if result_json.is_file():
            zf.write(result_json, arcname="result.json")
        orig_file = result.get("original_file")
        if orig_file:
            orig_path = artifact_dir / Path(orig_file).name
            if orig_path.is_file():
                zf.write(orig_path, arcname=orig_path.name)
        ctrl_file = result.get("control_file")
        if ctrl_file:
            ctrl_path = artifact_dir / Path(ctrl_file).name
            if ctrl_path.is_file():
                zf.write(ctrl_path, arcname=ctrl_path.name)
        for row in result.get("rows") or []:
            if row.get("role") != "variant":
                continue
            art = row.get("artifact") or {}
            fname = art.get("filename")
            if not fname:
                continue
            file_path = artifact_dir / Path(fname).name
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.name)
    return buf.getvalue()


class SelfTestRecordStore:
    """永久保存的指紋自我測試紀錄管理（預設 ~/性影像追蹤_自我測試紀錄，權限 0700）。"""

    def __init__(
        self,
        records_root: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        self._explicit_root = records_root is not None
        self.config_path = config_path if config_path is not None else (
            None if self._explicit_root else DEFAULT_SELF_TEST_CONFIG_PATH
        )
        if records_root is not None:
            self.records_root = Path(records_root).expanduser()
        else:
            self.records_root = self._load_configured_root()

    def _load_configured_root(self) -> Path:
        if self.config_path is not None and self.config_path.is_file():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                raw = str(cfg.get("records_dir") or "").strip()
                if raw:
                    return Path(raw).expanduser()
            except Exception:
                pass
        return DEFAULT_SELF_TEST_DIR

    def _save_configured_root(self, new_root: Path) -> None:
        if self.config_path is None:
            return
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.config_path.parent, 0o700)
        payload = {"records_dir": str(new_root)}
        self.config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(self.config_path, 0o600)

    def _ensure_root(self) -> Path:
        self.records_root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.records_root, 0o700)
        return self.records_root

    def get_settings(self) -> dict[str, Any]:
        is_icloud, warning = check_icloud_sync_path(self.records_root)
        return {
            "records_dir": str(self.records_root),
            "default_records_dir": str(DEFAULT_SELF_TEST_DIR),
            "is_icloud_risk": is_icloud,
            "icloud_warning": warning,
        }

    def set_records_dir(self, new_dir: str | Path | None, *, reset_default: bool = False) -> dict[str, Any]:
        if reset_default:
            target = DEFAULT_SELF_TEST_DIR
        else:
            text = str(new_dir or "").strip()
            if not text:
                raise ValueError("請輸入有效的本機資料夾路徑。")
            target = Path(text).expanduser()
            if not target.is_absolute():
                raise ValueError("請輸入完整絕對路徑（例如 ~/性影像追蹤_自我測試紀錄）。")
        target.mkdir(parents=True, exist_ok=True)
        os.chmod(target, 0o700)
        self.records_root = target
        self._save_configured_root(target)
        return self.get_settings()

    def _safe_record_dir(self, record_id: str) -> Path | None:
        if not _RECORD_ID_RE.match(record_id or ""):
            return None
        root_resolved = self.records_root.expanduser().resolve()
        candidate = (root_resolved / record_id).resolve()
        if candidate.parent != root_resolved:
            return None
        return candidate

    def create_record(
        self,
        source: Path,
        source_ext: str,
        unrelated_photo: Path | None,
        unrelated_ext: str | None,
        tmp_dir: Path,
        *,
        allow_small_rotation: bool = DEFAULT_ALLOW_SMALL_ROTATION,
        max_rotation_angle: int = DEFAULT_MAX_ROTATION_ANGLE,
        enable_stage2_orb: bool = DEFAULT_ENABLE_STAGE2_ORB,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        root = self._ensure_root()
        now_struct = time.localtime()
        record_id = f"{time.strftime('%Y-%m-%d_%H%M%S', now_struct)}_{uuid.uuid4().hex[:6]}"
        record_dir = root / record_id
        record_dir.mkdir(parents=True, exist_ok=False)
        os.chmod(record_dir, 0o700)
        try:
            orig_ext = source_ext.lower() if source_ext.startswith(".") else f".{source_ext.lower()}"
            orig_name = f"original{orig_ext}"
            orig_dst = record_dir / orig_name
            shutil.copy2(source, orig_dst)
            os.chmod(orig_dst, 0o600)

            control_name: str | None = None
            if unrelated_photo is not None and unrelated_ext:
                ctrl_ext = unrelated_ext.lower() if unrelated_ext.startswith(".") else f".{unrelated_ext.lower()}"
                control_name = f"unrelated_control{ctrl_ext}"
                ctrl_dst = record_dir / control_name
                shutil.copy2(unrelated_photo, ctrl_dst)
                os.chmod(ctrl_dst, 0o600)

            result = run_self_test(
                source,
                unrelated_photo,
                tmp_dir,
                artifact_dir=record_dir,
                preview_subdir=".previews",
                allow_small_rotation=allow_small_rotation,
                max_rotation_angle=max_rotation_angle,
                enable_stage2_orb=enable_stage2_orb,
                progress_cb=progress_cb,
            )
            result["record_id"] = record_id
            result["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", now_struct)
            result["created_at_display"] = time.strftime("%Y-%m-%d %H:%M:%S", now_struct)
            result["original_file"] = orig_name
            result["control_file"] = control_name
            result["overall_summary"] = build_overall_summary(result)

            # 更新 control row 的檔案名稱，讓 README 與 result.json 清楚記錄
            if control_name:
                for row in result["rows"]:
                    if row.get("role") == "control" and isinstance(row.get("artifact"), dict):
                        row["artifact"]["filename"] = control_name

            readme_path = record_dir / "README.txt"
            readme_path.write_text(build_self_test_report_text(result), encoding="utf-8")
            os.chmod(readme_path, 0o600)

            result_path = record_dir / "result.json"
            result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            os.chmod(result_path, 0o600)
            return record_dir, result
        except Exception:
            shutil.rmtree(record_dir, ignore_errors=True)
            raise

    def load_record(self, record_id: str) -> tuple[Path, dict[str, Any]] | None:
        record_dir = self._safe_record_dir(record_id)
        if record_dir is None or not record_dir.is_dir():
            return None
        result_path = record_dir / "result.json"
        if not result_path.is_file():
            return None
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
            return None
        data.setdefault("record_id", record_id)
        data.setdefault("overall_summary", build_overall_summary(data))
        return record_dir, data

    def list_records(self) -> list[dict[str, Any]]:
        if not self.records_root.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for entry in self.records_root.iterdir():
            if not entry.is_dir() or not _RECORD_ID_RE.match(entry.name):
                continue
            loaded = self.load_record(entry.name)
            if loaded is None:
                continue
            record_dir, data = loaded
            rows = data.get("rows") or []
            variants = [r for r in rows if r.get("role") == "variant"]
            hit_count = sum(1 for r in variants if r.get("matched"))
            has_control = any(r.get("role") == "control" for r in rows)
            media_type = data.get("media_type", "image")
            items.append({
                "record_id": entry.name,
                "created_at": data.get("created_at") or entry.name,
                "created_at_display": data.get("created_at_display") or entry.name,
                "media_type": media_type,
                "media_label": "照片" if media_type == "image" else "短片",
                "overall_summary": data.get("overall_summary") or build_overall_summary(data),
                "variant_count": len(variants),
                "hit_count": hit_count,
                "has_control": has_control,
                "folder_path": str(record_dir),
            })
        items.sort(key=lambda x: (x["created_at"], x["record_id"]), reverse=True)
        return items

    def delete_record(self, record_id: str) -> bool:
        loaded = self.load_record(record_id)
        if loaded is None:
            return False
        record_dir, _ = loaded
        shutil.rmtree(record_dir)
        return True

    def delete_all_records(self) -> int:
        deleted = 0
        for item in self.list_records():
            if self.delete_record(item["record_id"]):
                deleted += 1
        return deleted

    def resolve_variant_file(self, record_id: str, key: str) -> tuple[Path, str, str] | None:
        loaded = self.load_record(record_id)
        if loaded is None:
            return None
        record_dir, data = loaded
        for row in data.get("rows") or []:
            if row.get("key") != key or row.get("role") != "variant":
                continue
            art = row.get("artifact") or {}
            fname = art.get("filename")
            if not fname:
                return None
            safe = Path(fname).name
            path = (record_dir / safe).resolve()
            if path.parent != record_dir.resolve() or not path.is_file():
                return None
            mime = art.get("mime_type") or mimetypes.guess_type(safe)[0] or "application/octet-stream"
            return path, safe, mime
        return None

    def resolve_preview_file(self, record_id: str, filename: str) -> tuple[Path, str] | None:
        loaded = self.load_record(record_id)
        if loaded is None:
            return None
        record_dir, data = loaded
        safe = Path(filename).name
        if safe != filename:
            return None
        allowed: set[str] = set()
        orig_preview = (data.get("original_info") or {}).get("preview_file")
        if orig_preview:
            allowed.add(Path(orig_preview).name)
        for row in data.get("rows") or []:
            art = row.get("artifact") or {}
            for field in ("preview_file", "original_preview_file"):
                if art.get(field):
                    allowed.add(Path(art[field]).name)
        if safe not in allowed:
            return None
        for base in (record_dir / ".previews", record_dir):
            candidate = (base / safe).resolve()
            if candidate.parent == base.resolve() and candidate.is_file():
                mime, _ = mimetypes.guess_type(safe)
                return candidate, mime or "image/jpeg"
        return None

    def build_record_zip_bytes(self, record_id: str) -> tuple[str, bytes] | None:
        loaded = self.load_record(record_id)
        if loaded is None:
            return None
        record_dir, data = loaded
        media_tag = data.get("media_type", "media")
        return media_tag, build_self_test_zip_bytes(data, record_dir)
