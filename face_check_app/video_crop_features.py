"""以局部二值特徵與幾何對齊比對影片的偏移裁切截圖。"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Iterator

import cv2
import numpy as np


POINT_LIMIT = 120
_QUERY_POINT_LIMIT = 300
_MAX_SIDE = 512
_DESCRIPTOR_BYTES = 24
DESCRIPTOR_BITS = 8 * _DESCRIPTOR_BYTES
POINT_BYTES = 2 + _DESCRIPTOR_BYTES
_MIN_INLIERS = 12
_MIN_INLIER_RATIO = 0.65
_MIN_COVERAGE = 0.035
_MAX_REPROJECTION_ERROR = 0.018
_MAX_PAIR_DISTANCE = 48
_MAX_MEDIAN_DISTANCE = 32
_BATCH_FRAMES = 64

Points = tuple[np.ndarray, np.ndarray]


def create_detector(*, query: bool = False):
    return cv2.ORB_create(
        nfeatures=_QUERY_POINT_LIMIT if query else POINT_LIMIT,
        scaleFactor=1.15, nlevels=8, edgeThreshold=15, patchSize=31, fastThreshold=12,
    )


def extract_points(rgb: np.ndarray, detector) -> Points | None:
    """保留量化位置與 192 位元 ORB 描述子，不保留像素。"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    if max(height, width) > _MAX_SIDE:
        scale = _MAX_SIDE / max(height, width)
        gray = cv2.resize(
            gray, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    if min(gray.shape) < 32:
        return None
    points, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or len(points) < _MIN_INLIERS:
        return None
    # 同一位置可能出現在不同金字塔層，避免重複特徵增加共識票數。
    xy = np.asarray([point.pt for point in points])
    coords = np.rint(xy * (255 / np.asarray(gray.shape[::-1]))).astype(np.uint8)
    _, unique = np.unique(coords, axis=0, return_index=True)
    indexes = np.sort(unique)[:_QUERY_POINT_LIMIT]
    if len(indexes) < _MIN_INLIERS:
        return None
    return coords[indexes], np.ascontiguousarray(descriptors[indexes, :_DESCRIPTOR_BYTES])


def pack_frame(rgb: np.ndarray, detector) -> bytes:
    points = extract_points(rgb, detector)
    if points is None:
        return b""
    coords, descriptors = points
    return np.column_stack((coords[:POINT_LIMIT], descriptors[:POINT_LIMIT])).tobytes()


def encode_frame(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def decode_frame(text: object) -> bytes:
    """限制指紋欄位為固定格式，避免匯入任意文字或超量局部特徵。"""
    max_chars = 4 * ((POINT_LIMIT * POINT_BYTES + 2) // 3)
    if not isinstance(text, str) or len(text) > max_chars:
        raise ValueError("影片的偏移裁切指紋格式無效。")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("影片的偏移裁切指紋格式無效。") from exc
    count, extra = divmod(len(raw), POINT_BYTES)
    if extra or not _MIN_INLIERS <= count <= POINT_LIMIT:
        raise ValueError("影片的偏移裁切指紋長度無效。")
    if len({raw[i:i + 2] for i in range(0, len(raw), POINT_BYTES)}) != count:
        raise ValueError("影片的偏移裁切指紋含有重複座標。")
    return raw


def _verify_geometry(q: np.ndarray, t: np.ndarray, distances: list[float]) -> tuple[int, int] | None:
    # 用穩健估計找出同一影格上的點對，再以裁切所需的平移與縮放重估。
    affine, initial = cv2.estimateAffine2D(
        q, t, ransacReprojThreshold=_MAX_REPROJECTION_ERROR, maxIters=160, confidence=0.99,
    )
    if affine is None or np.count_nonzero(initial) < _MIN_INLIERS:
        return None
    mask = initial.ravel().astype(bool)
    q_origin, t_origin = q[mask].mean(axis=0), t[mask].mean(axis=0)
    delta_q, delta_t = q[mask] - q_origin, t[mask] - t_origin
    variance = np.square(delta_q).sum(axis=0)
    if np.any(variance < 0.01):
        return None
    scale = (delta_q * delta_t).sum(axis=0) / variance
    shift = t_origin - q_origin * scale
    margins = np.concatenate((shift, 1 - (shift + scale)))
    # 允許兩側各裁約 30%，並留少量解析度與編碼捨入誤差。
    if np.any(margins < -0.035) or np.any(margins > 0.335):
        return None
    squared_error = np.square(q * scale + shift - t).sum(axis=1)
    matched = squared_error <= _MAX_REPROJECTION_ERROR ** 2
    count = int(matched.sum())
    if count < _MIN_INLIERS or count < _MIN_INLIER_RATIO * len(q):
        return None
    coverage = cv2.contourArea(cv2.convexHull(q[matched]))
    if coverage < _MIN_COVERAGE:
        return None
    median = int(round(float(np.median(np.asarray(distances)[matched]))))
    if median > _MAX_MEDIAN_DISTANCE:
        return None
    return count, median


def match_frames(query: Points, targets: list[bytes]) -> Iterator[tuple[int, int, int]]:
    """逐批搜尋局部點，每個影格各自驗證一對一配對與空間分布。"""
    query_xy, query_descriptors = query
    query_coords = query_xy.astype(np.float32) / 255
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    for start in range(0, len(targets), _BATCH_FRAMES):
        group = targets[start:start + _BATCH_FRAMES]
        rows = [np.frombuffer(data, dtype=np.uint8).reshape(-1, POINT_BYTES) for data in group]
        points = np.concatenate(rows)
        descriptions = np.ascontiguousarray(points[:, 2:])
        matches = matcher.knnMatch(descriptions, query_descriptors, k=2)
        offset = 0
        for index, frame in enumerate(rows):
            candidates = {}
            for nearest, second in matches[offset:offset + len(frame)]:
                if nearest.distance > _MAX_PAIR_DISTANCE or nearest.distance >= 0.83 * second.distance:
                    continue
                prev = candidates.get(nearest.trainIdx)
                if prev is None or nearest.distance < prev.distance:
                    candidates[nearest.trainIdx] = nearest
            offset += len(frame)
            if len(candidates) < _MIN_INLIERS:
                continue
            pairs = list(candidates.values())
            q = query_coords[[m.trainIdx for m in pairs]]
            t = points[[m.queryIdx for m in pairs], :2].astype(np.float32) / 255
            result = _verify_geometry(q, t, [m.distance for m in pairs])
            if result is not None:
                yield start + index, *result
