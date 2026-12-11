"""漏檢最多的影片：只用數值線索找原因（不輸出任何影像）。

對沒偵測到臉的抽樣幀：
  1. 用主角臉軌跡前後幀內插出「臉應該在哪」。
  2. 量該區域亮度、清晰度，和有偵測到的幀比較。
  3. 試幾種補救（降門檻、換 det_size、旋轉、放大裁切、提亮），看哪一種救得回來。
  4. 用 3D 68 點模型估鄰近幀的頭部角度（yaw / pitch / roll）。
"""

import cv2
import numpy as np

from analysis import View, iou
from common import decode_sampled, resize_short

LOW = 0.05


def region_stats(gray, box):
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, gray.shape[1]), min(y2, gray.shape[0])
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    patch = cv2.resize(gray[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_AREA)
    return {"luma": float(patch.mean()), "contrast": float(patch.std()),
            "sharpness": float(cv2.Laplacian(patch, cv2.CV_64F).var())}


def best_hit(boxes, expected):
    """回傳和預期位置重疊（IoU ≥ 0.2）的最高分框；沒有預期位置就取最高分。"""
    hits = [b for b in boxes if expected is None or iou(b[:4], expected) >= 0.2]
    return max(hits, key=lambda b: b[4]) if hits else None


def summarize(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    a = np.asarray(values, float)
    return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}


def diagnose(app, path, rec, base):
    view = View(rec, base["short"], base["det"], base["thresh"], base["fps"])
    frames, _, _ = decode_sampled(path, [base["fps"]])
    primary = view.primary()
    p_index = np.array([rec["frame_index"][view.pos[f]] for f in primary])
    p_box = view.bbox[primary] if len(primary) else np.empty((0, 4))
    counts = dict(zip((int(rec["frame_index"][p]) for p in view.positions), view.counts.tolist()))
    pose_model = app.models["landmark_3d_68"]
    det = app.det_model

    def pose_of(image, box):
        from insightface.app.common import Face
        face = Face(bbox=np.asarray(box, np.float32))
        pose_model.get(image, face)
        pitch, yaw, roll = (float(v) for v in face.pose)
        return {"pitch": pitch, "yaw": yaw, "roll": roll}

    miss, hit = [], []
    for index, frame in frames:
        image, scale = resize_short(frame, base["short"])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        expected = None
        if len(p_index):
            expected = np.array([np.interp(index, p_index, p_box[:, c]) for c in range(4)]) * scale
        entry = {"frame": int(index), "time_s": round(index / rec["info"]["source_fps"], 2),
                 "frame_luma": float(gray.mean())}
        if expected is not None:
            entry["region"] = region_stats(gray, expected)
            entry["expected_width_px"] = float(expected[2] - expected[0])
        if counts.get(int(index), 0) > 0:
            if expected is not None:
                boxes, _ = det.detect(image, input_size=(base["det"],) * 2, det_thresh=base["thresh"])
                found = best_hit(boxes, expected)
                if found is not None:
                    entry["det_score"] = float(found[4])
                    entry["pose"] = pose_of(image, found[:4])
            hit.append(entry)
            continue

        # ---- 漏檢幀：逐一嘗試補救 ----
        boxes, _ = det.detect(image, input_size=(base["det"],) * 2, det_thresh=LOW)
        low = best_hit(boxes, expected)
        entry["low_thresh_best_score"] = None if low is None else float(low[4])
        if low is not None:
            entry["low_thresh_pose"] = pose_of(image, low[:4])
        rescue = {}
        rescue["thresh_0.3"] = low is not None and low[4] >= 0.3
        for size in (320, 960, 1280):
            b, _ = det.detect(image, input_size=(size, size), det_thresh=base["thresh"])
            rescue[f"det_size_{size}"] = best_hit(b, expected) is not None
        h, w = image.shape[:2]
        for angle, code in ((90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180),
                            (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            b, _ = det.detect(cv2.rotate(image, code), input_size=(base["det"],) * 2, det_thresh=base["thresh"])
            back = []
            for x1, y1, x2, y2, s in b:
                if angle == 90:
                    back.append(np.array([y1, h - x2, y2, h - x1, s]))
                elif angle == 180:
                    back.append(np.array([w - x2, h - y2, w - x1, h - y1, s]))
                else:
                    back.append(np.array([w - y2, x1, w - y1, x2, s]))
            rescue[f"rotate_{angle}"] = best_hit(back, expected) is not None
        bright = cv2.convertScaleAbs(255 * ((image / 255.0) ** 0.5))
        b, _ = det.detect(bright, input_size=(base["det"],) * 2, det_thresh=base["thresh"])
        rescue["brighten_gamma0.5"] = best_hit(b, expected) is not None
        if expected is not None:
            cx, cy = (expected[0] + expected[2]) / 2, (expected[1] + expected[3]) / 2
            side = 2.5 * max(expected[2] - expected[0], expected[3] - expected[1])
            x1, y1 = max(int(cx - side / 2), 0), max(int(cy - side / 2), 0)
            x2, y2 = min(int(cx + side / 2), w), min(int(cy + side / 2), h)
            if x2 - x1 > 16 and y2 - y1 > 16:
                b, _ = det.detect(image[y1:y2, x1:x2], input_size=(base["det"],) * 2, det_thresh=base["thresh"])
                shifted = [np.array([q[0] + x1, q[1] + y1, q[2] + x1, q[3] + y1, q[4]]) for q in b]
                rescue["crop_around_expected"] = best_hit(shifted, expected) is not None
        entry["rescue"] = {k: bool(v) for k, v in rescue.items()}
        miss.append(entry)

    keys = sorted({k for m in miss for k in m.get("rescue", {})})

    def agg(entries, getter):
        out = []
        for e in entries:
            try:
                out.append(getter(e))
            except (KeyError, TypeError):
                pass
        return summarize(out)

    summary = {
        "sampled_frames": len(frames), "miss_frames": len(miss),
        "miss_times_s": [m["time_s"] for m in miss],
        "tracks": len(view.tracks()), "primary_frames": int(len(primary)),
        "rescue_rate": {k: float(np.mean([m["rescue"].get(k, False) for m in miss])) for k in keys} if miss else {},
        "low_thresh_best_score": agg(miss, lambda e: e["low_thresh_best_score"]),
    }
    for group, entries in (("miss", miss), ("hit", hit)):
        summary[group] = {
            "frame_luma": agg(entries, lambda e: e["frame_luma"]),
            "region_luma": agg(entries, lambda e: e["region"]["luma"]),
            "region_contrast": agg(entries, lambda e: e["region"]["contrast"]),
            "region_sharpness": agg(entries, lambda e: e["region"]["sharpness"]),
            "expected_width_px": agg(entries, lambda e: e["expected_width_px"]),
        }
    summary["hit"]["det_score"] = agg(hit, lambda e: e["det_score"])
    for axis in ("yaw", "pitch", "roll"):
        summary["hit"][f"abs_{axis}"] = agg(hit, lambda e: abs(e["pose"][axis]))
        summary["miss"][f"abs_{axis}_low_candidate"] = agg(miss, lambda e: abs(e["low_thresh_pose"][axis]))
    # 緊鄰漏檢段的有臉幀（前後 1 秒內）的姿態
    near = [e for e in hit if any(abs(e["time_s"] - m["time_s"]) <= 1.0 for m in miss)]
    summary["near_miss_hits"] = {
        "det_score": agg(near, lambda e: e["det_score"]),
        **{f"abs_{a}": agg(near, lambda e, a=a: abs(e["pose"][a])) for a in ("yaw", "pitch", "roll")},
        "region_sharpness": agg(near, lambda e: e["region"]["sharpness"]),
    }
    return summary
