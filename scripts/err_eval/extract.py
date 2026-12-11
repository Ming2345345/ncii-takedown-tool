"""err_eval 的特徵抽取階段：把公開資料集的偵測框、偵測分數、512 維特徵存成快取。

只讀公開資料集（LFW、FairFace、COCO val2017、DFDC part_00）。不讀任何本人照片。
快取預設放 ~/Datasets/err_eval_cache/（不放專案資料夾；內容只有公開資料集的數字，無影像）。
每個階段可中斷續跑：已存在的分片不會重算。
用 face_check_app 現成的辨識器與追蹤函式（只匯入、不修改），因此量到的就是產品現在的行為。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # 讓 face_check_app 可匯入（唯讀使用）
sys.path.insert(0, str(ROOT / 'face_check_app'))  # engine 內部用同層匯入

CACHE = Path(os.environ.get("ERR_EVAL_CACHE", Path.home() / "Datasets" / "err_eval_cache"))
MODEL_ROOT = Path.home() / ".insightface"  # 內含 models/buffalo_l（唯讀）
DET_SIZE, DET_THRESH = 640, 0.5  # 與產品 analyze_video 預設相同
FPS, SHORT_SIDE, MIN_TRACK = 5.0, 720, 3


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_REC = None


def recognizer():
    global _REC
    if _REC is None:
        from face_check_app.recognizers import ArcFaceBuffaloLRecognizer

        _REC = ArcFaceBuffaloLRecognizer(model_root=MODEL_ROOT, prefer_coreml=True)
        _REC.load()
        log("辨識器載入，provider：", _REC.active_providers)
    return _REC


def _central_index(boxes, scores, w, h) -> int:
    """資料集影像的標註臉都在正中央：框包含影像中心點者算「該有的那張臉」。"""
    cx, cy = w / 2.0, h / 2.0
    best, bs = -1, -1.0
    for i, b in enumerate(boxes):
        if b[0] <= cx <= b[2] and b[1] <= cy <= b[3] and scores[i] > bs:
            best, bs = i, float(scores[i])
    return best


def _detect_pack(imgs, want_central: bool):
    rec = recognizer()
    emb, box, score, img_of = [], [], [], []
    n_faces, central, wh = [], [], []
    for k, im in enumerate(imgs):
        if im is None:
            n_faces.append(-1)
            central.append(-1)
            wh.append((0, 0))
            continue
        faces = rec.detect_and_embed(im, det_size=DET_SIZE, det_thresh=DET_THRESH)
        h, w = im.shape[:2]
        b = np.array([f.box for f in faces], np.float32).reshape(-1, 4)
        s = np.array([f.score for f in faces], np.float32)
        n_faces.append(len(faces))
        wh.append((w, h))
        central.append(_central_index(b, s, w, h) if want_central else -1)
        for f in faces:
            emb.append(f.emb.astype(np.float16))
            box.append(f.box)
            score.append(f.score)
            img_of.append(k)
    return dict(
        emb=np.array(emb, np.float16).reshape(-1, 512),
        box=np.array(box, np.float32).reshape(-1, 4),
        score=np.array(score, np.float32),
        img_of=np.array(img_of, np.int32),
        n_faces=np.array(n_faces, np.int32),
        central=np.array(central, np.int32),
        wh=np.array(wh, np.int32).reshape(-1, 2),
    )


def _read_bgr(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def run_image_stage(name: str, keys: list, loader, want_central: bool, part=500):
    """keys：固定順序的影像清單；loader(key)->bytes。分片存檔、可續跑，最後合併成 name.npz。"""
    out = CACHE / f"{name}.npz"
    if out.exists():
        log(name, "已有快取，略過")
        return out
    (CACHE / name).mkdir(parents=True, exist_ok=True)
    starts = list(range(0, len(keys), part))
    for p0 in starts:
        pf = CACHE / name / f"part_{p0:07d}.npz"
        if pf.exists():
            continue
        imgs = [_read_bgr(loader(k)) for k in keys[p0:p0 + part]]
        np.savez(pf, **_detect_pack(imgs, want_central))
        log(f"{name} {min(p0 + part, len(keys))}/{len(keys)}")
    cols = {k: [] for k in ("emb", "box", "score", "img_of", "n_faces", "central", "wh")}
    for p0 in starts:
        with np.load(CACHE / name / f"part_{p0:07d}.npz") as z:
            for k in cols:
                cols[k].append(z[k] + p0 if k == "img_of" else z[k])
    merged = {k: np.concatenate(v) for k, v in cols.items()}
    first = np.concatenate([[0], np.cumsum(merged["n_faces"].clip(min=0))[:-1]])
    merged["central_global"] = np.where(merged["central"] >= 0, first + merged["central"], -1).astype(np.int64)
    np.savez(out, **merged)
    log(name, "完成", out)
    return out


# ---------------------------------------------------------------- DFDC
def _track_video(frame_faces, frame_times):
    from face_check_app.engine import track_faces_spatial

    ff = [[dict(box=f["box"], sim=0.0, score=f["score"], emb=f["emb"]) for f in fs] for fs in frame_faces]
    return track_faces_spatial(ff, frame_times, max_gap_s=1.5)


def process_video(path: Path, out720: Path, out360):
    """與產品 analyze_video 相同的抽幀：5 fps、短邊 720、偵測 640／0.5、空間追蹤。
    out360 不為 None 時，把同一批 720 影格縮到短邊 360 再跑一次（模擬低畫質；沒有重新壓縮）。"""
    from face_check_app.engine import resize_short_side

    rec = recognizer()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("cannot open " + path.name)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    res = {720: ([], []), 360: ([], [])}
    raw_idx = next_k = 0
    while cap.grab():
        target = int(round(next_k * src_fps / FPS))
        if raw_idx == target:
            while int(round(next_k * src_fps / FPS)) <= raw_idx:
                next_k += 1
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            t = raw_idx / src_fps
            im720, _ = resize_short_side(frame, SHORT_SIDE)
            for tag in (720, 360):
                if tag == 360:
                    if out360 is None:
                        continue
                    im, _ = resize_short_side(im720, 360)
                else:
                    im = im720
                faces = rec.detect_and_embed(im, det_size=DET_SIZE, det_thresh=DET_THRESH)
                res[tag][0].append([dict(box=f.box, score=f.score, emb=f.emb) for f in faces])
                res[tag][1].append(t)
        raw_idx += 1
    cap.release()
    for tag, out in ((720, out720), (360, out360)):
        if out is None:
            continue
        frame_faces, times = res[tag]
        tracks = _track_video(frame_faces, times)
        emb, box, score, tid, pos, tt = [], [], [], [], [], []
        for ti, tr in enumerate(tracks):
            for o in tr:
                emb.append(o["emb"].astype(np.float16))
                box.append(o["box"])
                score.append(o["score"])
                tid.append(ti)
                pos.append(o["pos"])
                tt.append(o["t"])
        np.savez(
            out,
            emb=np.array(emb, np.float16).reshape(-1, 512),
            box=np.array(box, np.float32).reshape(-1, 4),
            score=np.array(score, np.float32),
            tid=np.array(tid, np.int32),
            pos=np.array(pos, np.int32),
            t=np.array(tt, np.float32),
            n_frames=np.int32(len(times)),
            n_noface_frames=np.int32(sum(1 for f in frame_faces if not f)),
        )


def run_dfdc(zip_path: Path, names: list, names360: set, shard: int, nshard: int):
    d = CACHE / "dfdc"
    d.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="err_eval_dfdc_"))
    mine = [n for i, n in enumerate(names) if i % nshard == shard]
    with zipfile.ZipFile(zip_path) as zf:
        for j, n in enumerate(mine):
            stem = Path(n).stem
            o720, o360 = d / f"{stem}_720.npz", d / f"{stem}_360.npz"
            need360 = n in names360
            if o720.exists() and (not need360 or o360.exists()):
                continue
            vp = tmp / (stem + ".mp4")
            with zf.open(n) as src, open(vp, "wb") as dst:
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    dst.write(buf)
            try:
                process_video(vp, o720, o360 if need360 else None)
            except Exception as e:  # 壞檔記錄後略過
                log("失敗", stem, repr(e))
                (d / f"{stem}_FAILED.txt").write_text(repr(e))
            finally:
                vp.unlink(missing_ok=True)
            if j % 10 == 0:
                log(f"dfdc shard {shard}: {j + 1}/{len(mine)}")
    try:
        tmp.rmdir()
    except OSError:
        pass
