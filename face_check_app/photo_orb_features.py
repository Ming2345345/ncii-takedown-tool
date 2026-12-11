"""強化版 ORB 第二關（照片對照片／截圖局部幾何對齊）。

演算法與參數與階段一複驗（scripts/orb2_validation/run_phase1_validation.py）完全一致，
門檻依複驗結果與主人裁示收緊為 >= 24 組幾何一致對齊點（較 22 留 3 點安全餘量）。

隱私原則：
- ORB 局部描述子與座標可能被反推出大致畫面，只留在本機記憶體或使用者明確勾選的本機備份 JSON；
- 絕不寫入申訴包、下架追蹤簿或預設匯出檔。
"""

from __future__ import annotations

import base64
import binascii
import struct
from typing import Any

import cv2
import numpy as np


NFEATURES = 1000
MAX_SIDE = 640
DESCRIPTOR_BYTES = 32  # 256-bit
DESCRIPTOR_BITS = 8 * DESCRIPTOR_BYTES
FAST_THRESHOLD = 10
SCALE_FACTOR = 1.2
NLEVELS = 8
EDGE_THRESHOLD = 15
PATCH_SIZE = 31

RATIO_THRESHOLD = 0.75
MAX_DESC_DISTANCE = 64
REPROJ_THRESHOLD = 5.0
MIN_COVERAGE = 0.015
MIN_HOMOGRAPHY_INLIERS = 8

# 主人裁示之第二關門檻（由 22 收緊至 24，對齊所有顯示文字與判定邏輯）
MIN_INLIERS = 24

_MAGIC = b"OR2\x01"
_HEADER = struct.Struct("<4sHHH")  # magic(4), width(2), height(2), count(2)
_POINT_BYTES = 8 + DESCRIPTOR_BYTES  # float32 x, float32 y + 32-byte descriptor

OrbFeatures = tuple[np.ndarray, np.ndarray, tuple[int, int]]


def extract_features(rgb: np.ndarray) -> OrbFeatures | None:
    """從 RGB uint8 影像抽取強化版 ORB 局部特徵（1,000 點、256-bit、長邊上限 640）。"""
    if rgb is None or rgb.size == 0:
        return None
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        return None

    h, w = gray.shape
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        gray = cv2.resize(
            gray,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = gray.shape
    if min(h, w) < 32:
        return None

    detector = cv2.ORB_create(
        nfeatures=NFEATURES,
        scaleFactor=SCALE_FACTOR,
        nlevels=NLEVELS,
        edgeThreshold=EDGE_THRESHOLD,
        patchSize=PATCH_SIZE,
        fastThreshold=FAST_THRESHOLD,
    )
    kps, des = detector.detectAndCompute(gray, None)
    if des is None or len(kps) < MIN_HOMOGRAPHY_INLIERS:
        return None

    pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
    q_pts = np.rint(pts / 2.0).astype(np.int32)
    _, uniq_idx = np.unique(q_pts, axis=0, return_index=True)
    uniq_idx = np.sort(uniq_idx)[:NFEATURES]
    if len(uniq_idx) < MIN_HOMOGRAPHY_INLIERS:
        return None

    pts_out = np.ascontiguousarray(pts[uniq_idx], dtype=np.float32)
    des_out = np.ascontiguousarray(des[uniq_idx, :DESCRIPTOR_BYTES], dtype=np.uint8)
    return pts_out, des_out, (int(w), int(h))


def pack_features(features: OrbFeatures | None) -> bytes:
    """將 ORB 座標與 256-bit 描述子封裝為精確二進位格式（不含像素）。"""
    if features is None:
        return b""
    pts, des, (w, h) = features
    count = int(len(pts))
    if count < MIN_HOMOGRAPHY_INLIERS or count > NFEATURES:
        return b""
    pts_f32 = np.ascontiguousarray(pts[:count], dtype="<f4")
    des_u8 = np.ascontiguousarray(des[:count, :DESCRIPTOR_BYTES], dtype=np.uint8)
    header = _HEADER.pack(_MAGIC, int(w), int(h), count)
    return header + pts_f32.tobytes() + des_u8.tobytes()


def unpack_features(payload: bytes | None) -> OrbFeatures | None:
    """反序列化並嚴格驗證本機 ORB 特徵位元組。"""
    if not payload or not isinstance(payload, (bytes, bytearray)):
        return None
    if len(payload) < _HEADER.size:
        raise ValueError("照片的第二關局部特徵格式無效。")
    magic, w, h, count = _HEADER.unpack_from(payload, 0)
    if magic != _MAGIC:
        raise ValueError("照片的第二關局部特徵標頭無效。")
    if not (32 <= w <= MAX_SIDE and 32 <= h <= MAX_SIDE):
        raise ValueError("照片的第二關局部特徵尺寸無效。")
    if not (MIN_HOMOGRAPHY_INLIERS <= count <= NFEATURES):
        raise ValueError("照片的第二關局部特徵點數無效。")
    expected_len = _HEADER.size + count * _POINT_BYTES
    if len(payload) != expected_len:
        raise ValueError("照片的第二關局部特徵長度無效。")

    pts_end = _HEADER.size + count * 8
    pts = np.frombuffer(payload, dtype="<f4", count=count * 2, offset=_HEADER.size).reshape(count, 2)
    if not np.isfinite(pts).all():
        raise ValueError("照片的第二關局部特徵座標無效。")
    if (
        float(pts[:, 0].min()) < -1.0
        or float(pts[:, 0].max()) > float(w) + 1.0
        or float(pts[:, 1].min()) < -1.0
        or float(pts[:, 1].max()) > float(h) + 1.0
    ):
        raise ValueError("照片的第二關局部特徵座標超出範圍。")
    des = np.frombuffer(payload, dtype=np.uint8, count=count * DESCRIPTOR_BYTES, offset=pts_end).reshape(
        count, DESCRIPTOR_BYTES
    )
    return np.ascontiguousarray(pts, dtype=np.float32), np.ascontiguousarray(des, dtype=np.uint8), (int(w), int(h))


def feature_count(payload: bytes | None) -> int:
    if not payload or not isinstance(payload, (bytes, bytearray)) or len(payload) < _HEADER.size:
        return 0
    magic, _w, _h, count = _HEADER.unpack_from(payload, 0)
    if magic != _MAGIC:
        return 0
    return int(count)


def encode_features(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def decode_features(text: object) -> bytes:
    """驗證 base64 編碼的照片第二關特徵，避免匯入任意文字或超量資料。"""
    max_raw = _HEADER.size + NFEATURES * _POINT_BYTES
    max_chars = 4 * ((max_raw + 2) // 3)
    if not isinstance(text, str) or not text or len(text) > max_chars:
        raise ValueError("照片的第二關局部特徵格式無效。")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("照片的第二關局部特徵格式無效。") from exc
    unpack_features(raw)
    return raw


def match_pair(
    query_features: OrbFeatures | None,
    target_features: OrbFeatures | None,
    *,
    min_inliers: int = MIN_INLIERS,
    matcher: cv2.BFMatcher | None = None,
) -> dict[str, Any]:
    """以 Lowe 0.75 + 一對一過濾 + RANSAC 單應性幾何對齊比對兩張照片的 ORB 特徵。"""
    threshold = max(MIN_HOMOGRAPHY_INLIERS, int(min_inliers))
    empty = {
        "matched": False,
        "inliers": 0,
        "min_inliers": threshold,
        "median_distance": None,
    }
    if query_features is None or target_features is None:
        return empty

    pts_a, des_a, (wa, ha) = query_features
    pts_b, des_b, (wb, hb) = target_features
    if len(des_a) < MIN_HOMOGRAPHY_INLIERS or len(des_b) < MIN_HOMOGRAPHY_INLIERS:
        return empty

    bf = matcher if matcher is not None else cv2.BFMatcher(cv2.NORM_HAMMING)
    raw = bf.knnMatch(des_a, des_b, k=2)
    best_by_b: dict[int, tuple[int, float]] = {}
    for pair in raw:
        if len(pair) < 2:
            continue
        m1, m2 = pair
        if m1.distance > MAX_DESC_DISTANCE or m1.distance >= RATIO_THRESHOLD * m2.distance:
            continue
        prev = best_by_b.get(m1.trainIdx)
        if prev is None or m1.distance < prev[1]:
            best_by_b[m1.trainIdx] = (m1.queryIdx, float(m1.distance))

    if len(best_by_b) < MIN_HOMOGRAPHY_INLIERS:
        return empty

    idx_a = [qa for qa, _ in best_by_b.values()]
    idx_b = list(best_by_b.keys())
    dists = [d for _, d in best_by_b.values()]
    src = pts_a[idx_a].reshape(-1, 1, 2)
    dst = pts_b[idx_b].reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, REPROJ_THRESHOLD, maxIters=1000, confidence=0.995
    )
    if H is None or mask is None:
        return empty
    inlier_mask = mask.ravel().astype(bool)
    n_inliers = int(inlier_mask.sum())
    if n_inliers < MIN_HOMOGRAPHY_INLIERS:
        return empty

    if abs(float(np.linalg.det(H[:2, :2]))) < 1e-4:
        return empty

    in_a = pts_a[idx_a][inlier_mask]
    in_b = pts_b[idx_b][inlier_mask]
    cov_a = cv2.contourArea(cv2.convexHull(in_a)) / float(wa * ha)
    cov_b = cv2.contourArea(cv2.convexHull(in_b)) / float(wb * hb)
    if cov_a < MIN_COVERAGE or cov_b < MIN_COVERAGE:
        return empty

    inlier_dists = [dists[i] for i in range(len(dists)) if inlier_mask[i]]
    med_dist = int(round(float(np.median(inlier_dists)))) if inlier_dists else None
    return {
        "matched": n_inliers >= threshold,
        "inliers": n_inliers,
        "min_inliers": threshold,
        "median_distance": med_dist,
    }


def format_stage2_match_plain(inliers: int, min_inliers: int = MIN_INLIERS) -> str:
    """第二關命中之白話說明（不含術語，明示疑似需再看一眼確認，門檻數字與程式一致）。"""
    return (
        f"第二關認得出來：畫面局部特徵有 {int(inliers)} 處位置對得上"
        f"（至少 {int(min_inliers)} 處才算達標）。此為疑似結果，請自己再看一眼確認。"
    )


def format_stage2_missing_hint() -> str:
    """舊指紋 JSON 缺少第二關特徵時的白話提示。"""
    return "這筆舊指紋沒有第二關資料，若要找大幅裁切／遮擋／翻拍，請重新加入原照片建立指紋。"
