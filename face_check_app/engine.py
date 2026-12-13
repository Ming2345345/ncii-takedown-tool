"""人臉比對核心引擎：參考照片樣板建立、影片抽幀、臉部空間追蹤與軌跡投票。

隱私原則：
- 啟動時不自動載入任何照片；只有 --photos-dir 指定的資料夾會讀取（全程只讀，絕不修改原檔）。
- HEIC 轉檔暫存圖在讀入記憶體後立即刪除。
- 合照中非本人臉孔的特徵只於比對瞬間存在記憶體，隨即丟棄，不寫入樣板或磁碟。
- 影片分析只保留相似度分數與臉框時間序列，不保留影片人臉嵌入向量；縮圖僅暫存於系統暫存區。
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageOps

from fingerprint import _looks_like_heif, convert_heif_to_jpeg
from recognizers import BaseFaceRecognizer, DetectedFace, l2_normalize


PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
MIN_OWNER_COS = 0.25
DEFAULT_VOTE_RATIO = 0.10
DEFAULT_MIN_TRACK_LEN = 3
DEFAULT_SEGMENT_MERGE_GAP_S = 1.0
DEFAULT_MIN_SEGMENT_S = 0.6


def content_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_image_upright_bgr(path: Path, tmp_dir: Path) -> np.ndarray:
    """讀取照片（支援 jpg/png/webp/heic），依 EXIF 轉正並回傳 BGR ndarray。"""
    src = path
    converted: Path | None = None
    try:
        # 依內容辨識 HEIC：副檔名是 .jpg 但內容是 HEIC 的照片也要能讀
        if path.suffix.lower() == ".heic" or _looks_like_heif(path):
            converted = tmp_dir / f"conv_{time.time_ns()}.jpg"
            convert_heif_to_jpeg(path, converted)
            src = converted
        with Image.open(src) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            return np.asarray(rgb)[:, :, ::-1].copy()
    finally:
        if converted is not None:
            converted.unlink(missing_ok=True)


def resize_short_side(frame: np.ndarray, short_side: int) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    scale = short_side / min(h, w)
    if abs(scale - 1.0) < 1e-4:
        return frame, 1.0
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=interp), float(scale)


def _scale_detected_faces(
    faces: list[DetectedFace], scale_x: float, scale_y: float
) -> list[DetectedFace]:
    if abs(scale_x - 1.0) < 1e-6 and abs(scale_y - 1.0) < 1e-6:
        return faces
    scaled: list[DetectedFace] = []
    for f in faces:
        box = f.box.copy().astype(np.float32)
        box[0] *= scale_x
        box[1] *= scale_y
        box[2] *= scale_x
        box[3] *= scale_y
        kps = f.kps.copy().astype(np.float32)
        kps[:, 0] *= scale_x
        kps[:, 1] *= scale_y
        scaled.append(DetectedFace(box=box, score=float(f.score), kps=kps, emb=f.emb))
    return scaled


def prepare_video_frame(
    frame: np.ndarray,
    short_side: int = 720,
    *,
    lowres_enhance: bool = False,
) -> tuple[np.ndarray, int, int, float]:
    """準備單張影片影格供偵測，回傳 ``(det_frame, ref_h, ref_w, box_scale)``。

    - 預設（``lowres_enhance=False``）：沿用既有 ``resize_short_side`` 行為。
    - 開啟 ``lowres_enhance=True`` 且原影格短邊小於 ``short_side``（如 480p／360p）：
      改以 Lanczos4 放大 2 倍供偵測與對齊，並回傳 ``box_scale`` 將臉框座標對應回 ``short_side`` 基準空間。
    """
    h, w = frame.shape[:2]
    target_scale = short_side / min(h, w)
    ref_w = w if abs(target_scale - 1.0) < 1e-4 else max(2, int(round(w * target_scale)))
    ref_h = h if abs(target_scale - 1.0) < 1e-4 else max(2, int(round(h * target_scale)))
    if lowres_enhance and min(h, w) < short_side:
        up = cv2.resize(frame, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        return up, ref_h, ref_w, float(target_scale / 2.0)
    resized, _ = resize_short_side(frame, short_side)
    rh, rw = resized.shape[:2]
    return resized, rh, rw, 1.0


def detect_video_faces(
    recognizer: BaseFaceRecognizer,
    frame: np.ndarray,
    *,
    det_size: int,
    det_thresh: float,
    small_face_fallback: bool = False,
) -> list[DetectedFace]:
    """影片原設定找不到臉時，補找近拍臉；開啟 ``small_face_fallback`` 時優先以高解析補找小臉。"""
    faces = recognizer.detect_and_embed(frame, det_size=det_size, det_thresh=det_thresh)
    if faces:
        return faces

    if small_face_fallback:
        small_faces = recognizer.detect_and_embed(
            frame,
            det_size=max(det_size, 1280),
            det_thresh=min(det_thresh, 0.35),
        )
        if small_faces:
            return small_faces

    height, width = frame.shape[:2]
    min_area = height * width / 4
    closeup_faces = []
    for face in recognizer.detect_and_embed(frame, det_size=320, det_thresh=0.35):
        x1, y1, x2, y2 = face.box[:4]
        visible_width = min(x2, width) - max(x1, 0)
        visible_height = min(y2, height) - max(y1, 0)
        if visible_width > 0 and visible_height > 0 and visible_width * visible_height >= min_area:
            closeup_faces.append(face)
    return closeup_faces


def _crop_face_thumb(bgr: np.ndarray, box: np.ndarray, size: tuple[int, int] = (160, 160), pad: float = 0.45) -> bytes:
    """以臉框為中心加上留白裁出縮圖並編碼為 JPEG bytes。"""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    target_ar = size[0] / size[1]
    side = max(bw, bh) * (1.0 + 2.0 * pad)
    crop_w = side * target_ar if target_ar >= 1.0 else side
    crop_h = side if target_ar >= 1.0 else side / target_ar

    rx1 = int(round(max(0.0, cx - crop_w / 2.0)))
    ry1 = int(round(max(0.0, cy - crop_h / 2.0)))
    rx2 = int(round(min(float(w), cx + crop_w / 2.0)))
    ry2 = int(round(min(float(h), cy + crop_h / 2.0)))
    if rx2 <= rx1 or ry2 <= ry1:
        patch = bgr
    else:
        patch = bgr[ry1:ry2, rx1:rx2]
    resized = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("縮圖編碼失敗")
    return buf.tobytes()


def _pose_metrics(kps: np.ndarray) -> tuple[float, float]:
    """從 5 點特徵估算水平偏角指標（yaw_proxy）與傾斜角度（roll_deg）。"""
    left_eye, right_eye, nose, left_mouth, right_mouth = kps[:5]
    mid_eye = (left_eye + right_eye) / 2.0
    mid_mouth = (left_mouth + right_mouth) / 2.0
    eye_dist = float(np.linalg.norm(right_eye - left_eye))
    yaw_proxy = float((nose[0] - mid_eye[0]) / max(eye_dist, 1e-6))
    v = mid_mouth - mid_eye
    roll_deg = float(np.degrees(np.arctan2(v[0], v[1])))
    return yaw_proxy, roll_deg


@dataclass
class ReferencePhotoItem:
    id: str
    source: str  # "default" | "upload"
    status: str  # "used" | "no_face" | "not_owner" | "error" | "unsupported"
    n_faces: int = 0
    filtered_others: int = 0
    thumb_path: Path | None = None
    yaw_proxy: float = 0.0
    roll_deg: float = 0.0
    seed_cos: float | None = None
    # 原始檔名只留在本機記憶體與畫面，不寫入任何紀錄檔
    filename: str = ""
    # 沒用上的照片：整張小圖（畫面預設模糊）
    preview_path: Path | None = None

    def to_public_dict(self) -> dict[str, Any]:
        score = None
        threshold = None
        if self.status == "used":
            label = "有用上"
            reason = "這張照片有用來比對。"
            if self.filtered_others:
                reason += f"照片裡另外 {self.filtered_others} 張臉已丟棄，沒有使用。"
        elif self.status == "no_face":
            label = "找不到臉"
            reason = "臉可能離鏡頭太近、占滿畫面，也可能太小、太暗、模糊或被遮住。試試光線充足的正面照。"
        elif self.status == "not_owner":
            label = "臉跟主要的人不像，所以沒用"
            score = round(float(self.seed_cos or 0.0), 4)
            threshold = MIN_OWNER_COS
            # 無條件捨去到小數三位，避免 0.2496 顯示成「0.250 低於 0.25」
            shown = math.floor(score * 1000) / 1000
            reason = (
                f"相似度 {shown:.3f}，低於要求的 {threshold:.2f}。"
                "可能是別人的照片，也可能是角度、光線或年紀差太多。"
            )
        elif self.status == "unsupported":
            label = "格式不支援"
            reason = "只支援 JPG、PNG、WebP、HEIC 照片，這個檔案沒有收下。"
        else:
            label = "檔案讀不了"
            reason = "打不開這個檔案，可能是空檔、已損壞，或內容不是照片。"
        image = self.thumb_path or self.preview_path
        return {
            "id": self.id,
            "filename": self.filename,
            "source": self.source,
            "status": self.status,
            "status_label": label,
            "reason": reason,
            "n_faces": self.n_faces,
            "score": score,
            "threshold": threshold,
            "thumb_url": f"/api/template/thumb/{self.id}" if image else None,
        }


@dataclass
class TemplateState:
    model_id: str
    template_emb: np.ndarray | None
    used_count: int
    total_count: int
    default_count: int
    uploaded_count: int
    filtered_other_faces: int
    skipped_no_face: int
    skipped_mismatch: int
    quality_level: str          # "good" | "warn" | "empty"
    quality_label: str
    warnings: list[str]
    items: list[ReferencePhotoItem] = field(default_factory=list)
    default_dir_exists: bool = False
    use_default_dir: bool = True
    pose_yaw_span: float = 0.0
    pose_roll_span: float = 0.0
    photo_hashes: frozenset[str] = field(default_factory=frozenset)

    def to_public_dict(self) -> dict[str, Any]:
        used_items = [it for it in self.items if it.status == "used"]
        return {
            "model_id": self.model_id,
            "ready": self.template_emb is not None and self.used_count > 0,
            "used_count": self.used_count,
            "total_count": self.total_count,
            "default_count": self.default_count,
            "uploaded_count": self.uploaded_count,
            "filtered_other_faces": self.filtered_other_faces,
            "skipped_no_face": self.skipped_no_face,
            "skipped_mismatch": self.skipped_mismatch,
            "quality_level": self.quality_level,
            "quality_label": self.quality_label,
            "warnings": self.warnings,
            "default_dir_exists": self.default_dir_exists,
            "use_default_dir": self.use_default_dir,
            "pose_yaw_span": round(self.pose_yaw_span, 3),
            "pose_roll_span": round(self.pose_roll_span, 1),
            # 沒用上的排前面
            "items": [
                it.to_public_dict() for it in sorted(self.items, key=lambda it: it.status == "used")
            ],
            "thumbs": [
                {
                    "id": it.id,
                    "source": it.source,
                    "url": f"/api/template/thumb/{it.id}",
                }
                for it in used_items
            ],
        }


def pixelate_boxes(bgr: np.ndarray, boxes: list[Any], pad: float = 0.25) -> np.ndarray:
    """把指定臉框（含留白）打成馬賽克，回傳新影像。"""
    out = bgr.copy()
    h, w = out.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        rx1, ry1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        rx2, ry2 = min(w, int(math.ceil(x2 + px))), min(h, int(math.ceil(y2 + py)))
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        patch = out[ry1:ry2, rx1:rx2]
        small = cv2.resize(patch, (6, 6), interpolation=cv2.INTER_AREA)
        out[ry1:ry2, rx1:rx2] = cv2.resize(small, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST)
    return out


def _write_preview(bgr: np.ndarray, path: Path, long_side: int = 240) -> Path:
    """沒用上的照片存一張整張小圖到系統暫存區（0600）。"""
    h, w = bgr.shape[:2]
    scale = min(1.0, long_side / max(h, w))
    small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("縮圖編碼失敗")
    path.write_bytes(buf.tobytes())
    path.chmod(0o600)
    return path


def build_reference_template(
    recognizer: BaseFaceRecognizer,
    default_dir: Path | None,
    extra_photo_paths: list[Path],
    thumb_dir: Path,
    use_default_dir: bool = True,
    det_size: int = 640,
    det_thresh: float = 0.5,
    upload_names: dict[Path, str] | None = None,
    rejected_uploads: list[tuple[str, str]] | None = None,
) -> TemplateState:
    """讀取使用者上傳的照片（以及有指定時的參考資料夾，唯讀），建立單一樣板向量。

    合照處理：只取每張照片中最接近種子的單張臉；其他臉孔特徵不參與樣板且立即丟棄。
    """
    thumb_dir.mkdir(parents=True, exist_ok=True)
    for old in thumb_dir.glob("*"):
        if old.is_file():
            old.unlink(missing_ok=True)

    sources: list[tuple[Path, str]] = []
    default_exists = default_dir is not None and default_dir.is_dir()
    if use_default_dir and default_exists:
        default_files = sorted(
            p
            for p in default_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXTS
        )
        sources.extend((p, "default") for p in default_files)
    for p in extra_photo_paths:
        if p.is_file() and p.suffix.lower() in PHOTO_EXTS:
            sources.append((p, "upload"))

    upload_names = upload_names or {}
    # 上傳時就沒收下的檔案（格式不支援、空檔）也列進逐張結果
    rejected_items = [
        ReferencePhotoItem(id=f"skip_{idx:03d}", source="upload", status=status, filename=name)
        for idx, (name, status) in enumerate(rejected_uploads or [], start=1)
    ]

    default_count = sum(1 for _, s in sources if s == "default")
    uploaded_count = sum(1 for _, s in sources if s == "upload")

    if not sources:
        return TemplateState(
            model_id=recognizer.info.id,
            template_emb=None,
            used_count=0,
            total_count=0,
            default_count=0,
            uploaded_count=0,
            filtered_other_faces=0,
            skipped_no_face=0,
            skipped_mismatch=0,
            quality_level="empty",
            quality_label="尚未載入參考照片",
            warnings=["請先加入參考照片。建議選 10 張以上、角度不同的照片。"],
            items=rejected_items,
            default_dir_exists=default_exists,
            use_default_dir=use_default_dir,
        )

    parsed: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="face_check_refconv_") as conv_tmp_str:
        conv_tmp = Path(conv_tmp_str)
        for idx, (path, src_kind) in enumerate(sources, start=1):
            item_id = f"ref_{idx:03d}"
            name = upload_names.get(path, path.name)
            try:
                bgr = load_image_upright_bgr(path, conv_tmp)
                h, w = bgr.shape[:2]
                # 過大解析度先縮放到合理範圍以加速偵測（不改原檔）
                if min(h, w) > 1600:
                    bgr_det, scale = resize_short_side(bgr, 1600)
                else:
                    bgr_det, scale = bgr, 1.0
                faces = recognizer.detect_and_embed(bgr_det, det_size=det_size, det_thresh=det_thresh)
                if not faces:
                    # 輕微降低偵測門檻做一次備援，減少正常自拍漏檢
                    faces = recognizer.detect_and_embed(bgr_det, det_size=960, det_thresh=0.35)
                if not faces:
                    # 臉占滿畫面時，用較小的偵測尺寸再試一次。
                    faces = recognizer.detect_and_embed(bgr_det, det_size=320, det_thresh=0.35)
                parsed.append(
                    {
                        "id": item_id,
                        "filename": name,
                        "source": src_kind,
                        "bgr": bgr_det,
                        "area": float(bgr_det.shape[0] * bgr_det.shape[1]),
                        "faces": faces,
                        "photo_hash": content_sha256(path) if faces else None,
                        "error": False,
                    }
                )
            except Exception:
                parsed.append(
                    {
                        "id": item_id,
                        "filename": name,
                        "source": src_kind,
                        "bgr": None,
                        "area": 1.0,
                        "faces": [],
                        "error": True,
                    }
                )

    def _face_area_ratio(rec: dict[str, Any], f: DetectedFace) -> float:
        x1, y1, x2, y2 = f.box
        return float(max(0.0, x2 - x1) * max(0.0, y2 - y1)) / max(rec["area"], 1.0)

    # 挑選初始種子臉：優先選「單人照且臉框佔比最大」的照片
    singles = [r for r in parsed if len(r["faces"]) == 1]
    if singles:
        seed_rec = max(singles, key=lambda r: _face_area_ratio(r, r["faces"][0]))
        seed_emb = seed_rec["faces"][0].emb
    else:
        with_faces = [r for r in parsed if len(r["faces"]) > 0]
        if not with_faces:
            return TemplateState(
                model_id=recognizer.info.id,
                template_emb=None,
                used_count=0,
                total_count=len(sources),
                default_count=default_count,
                uploaded_count=uploaded_count,
                filtered_other_faces=0,
                skipped_no_face=len(sources),
                skipped_mismatch=0,
                quality_level="empty",
                quality_label="偵測不到人臉",
                warnings=["這些照片都找不到清楚的臉。若拍得太近、臉占滿畫面，請換一張距離稍遠、光線充足的正面照。"],
                items=[
                    ReferencePhotoItem(
                        id=r["id"],
                        source=r["source"],
                        status="error" if r["error"] else "no_face",
                        filename=r["filename"],
                        preview_path=None if r["error"] else _write_preview(r["bgr"], thumb_dir / f"{r['id']}.jpg"),
                    )
                    for r in parsed
                ] + rejected_items,
                default_dir_exists=default_exists,
                use_default_dir=use_default_dir,
            )
        best_pair = max(
            ((r, f) for r in with_faces for f in r["faces"]),
            key=lambda pair: _face_area_ratio(pair[0], pair[1]),
        )
        seed_rec, seed_face = best_pair
        seed_emb = seed_face.emb

    # 第一輪以種子臉挑出每張照片最像樣板的單張臉，再做一次中心精修以穩定合照判定
    first_pass_embs: list[np.ndarray] = []
    for r in parsed:
        faces: list[DetectedFace] = r["faces"]
        if not faces:
            continue
        sims = [recognizer.compute_similarity(f.emb, seed_emb) for f in faces]
        best_i = int(np.argmax(sims))
        if sims[best_i] >= MIN_OWNER_COS or r is seed_rec:
            first_pass_embs.append(faces[best_i].emb)
    refined_ref = recognizer.build_template(first_pass_embs) if first_pass_embs else seed_emb

    items: list[ReferencePhotoItem] = []
    used_embs: list[np.ndarray] = []
    photo_hashes: set[str] = set()
    yaws: list[float] = []
    rolls: list[float] = []
    filtered_other_faces = 0
    skipped_no_face = 0
    skipped_mismatch = 0

    for r in parsed:
        faces = r.pop("faces")
        bgr = r.pop("bgr")
        if r["error"]:
            skipped_no_face += 1
            items.append(
                ReferencePhotoItem(id=r["id"], source=r["source"], status="error", filename=r["filename"])
            )
            continue
        if not faces:
            skipped_no_face += 1
            items.append(
                ReferencePhotoItem(
                    id=r["id"],
                    source=r["source"],
                    status="no_face",
                    filename=r["filename"],
                    preview_path=_write_preview(bgr, thumb_dir / f"{r['id']}.jpg"),
                )
            )
            continue

        sims = [recognizer.compute_similarity(f.emb, refined_ref) for f in faces]
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        best_face = faces[best_i]

        if best_sim < MIN_OWNER_COS and r is not seed_rec:
            skipped_mismatch += 1
            # 合照裡的臉都不是本人：小圖上全部打馬賽克，不顯示他人臉孔
            shown = pixelate_boxes(bgr, [f.box for f in faces]) if len(faces) > 1 else bgr
            items.append(
                ReferencePhotoItem(
                    id=r["id"],
                    source=r["source"],
                    status="not_owner",
                    n_faces=len(faces),
                    seed_cos=best_sim,
                    filename=r["filename"],
                    preview_path=_write_preview(shown, thumb_dir / f"{r['id']}.jpg"),
                )
            )
            # 離開迴圈前顯式解除其他臉參考
            faces = []
            continue

        other_cnt = max(0, len(faces) - 1)
        filtered_other_faces += other_cnt
        yaw_p, roll_d = _pose_metrics(best_face.kps)
        used_embs.append(best_face.emb)
        photo_hashes.add(r["photo_hash"])
        yaws.append(yaw_p)
        rolls.append(roll_d)

        thumb_path = thumb_dir / f"{r['id']}.jpg"
        thumb_bytes = _crop_face_thumb(bgr, best_face.box, size=(120, 120), pad=0.4)
        thumb_path.write_bytes(thumb_bytes)
        thumb_path.chmod(0o600)

        items.append(
            ReferencePhotoItem(
                id=r["id"],
                source=r["source"],
                status="used",
                n_faces=len(faces),
                filtered_others=other_cnt,
                thumb_path=thumb_path,
                yaw_proxy=yaw_p,
                roll_deg=roll_d,
                seed_cos=best_sim,
                filename=r["filename"],
            )
        )
        # 立即釋放合照內其他人的特徵
        faces = []

    items.extend(rejected_items)

    if not used_embs:
        return TemplateState(
            model_id=recognizer.info.id,
            template_emb=None,
            used_count=0,
            total_count=len(sources),
            default_count=default_count,
            uploaded_count=uploaded_count,
            filtered_other_faces=filtered_other_faces,
            skipped_no_face=skipped_no_face,
            skipped_mismatch=skipped_mismatch,
            quality_level="empty",
            quality_label="無法建立樣板",
            warnings=["找不到清楚的臉。若臉太近、占滿畫面，請換一張距離稍遠的正面照。"],
            items=items,
            default_dir_exists=default_exists,
            use_default_dir=use_default_dir,
        )

    template_emb = recognizer.build_template(used_embs)
    used_count = len(used_embs)

    yaw_arr = np.asarray(yaws, dtype=np.float64)
    roll_arr = np.asarray(rolls, dtype=np.float64)
    yaw_span = float(yaw_arr.max() - yaw_arr.min()) if yaw_arr.size >= 2 else 0.0
    yaw_std = float(yaw_arr.std()) if yaw_arr.size >= 2 else 0.0
    roll_span = float(roll_arr.max() - roll_arr.min()) if roll_arr.size >= 2 else 0.0

    warnings_list: list[str] = []
    few_photos = used_count < 10
    narrow_angle = (used_count < 2) or (yaw_std < 0.075 and yaw_span < 0.22 and roll_span < 12.0)

    if few_photos:
        warnings_list.append(f"目前用上 {used_count} 張照片。建議補到 10 張，選不同時間、光線下拍的照片。")
    if narrow_angle:
        warnings_list.append("角度比較相近。可以加幾張稍微側臉、抬頭或低頭的照片。")

    if not warnings_list:
        quality_level = "good"
        quality_label = "參考照片狀況良好"
    elif few_photos and narrow_angle:
        quality_level = "warn"
        quality_label = "建議補充多角度照片"
    elif few_photos:
        quality_level = "warn"
        quality_label = "照片張數偏少"
    else:
        quality_level = "warn"
        quality_label = "照片角度較單一"

    return TemplateState(
        model_id=recognizer.info.id,
        template_emb=template_emb,
        used_count=used_count,
        total_count=len(sources),
        default_count=default_count,
        uploaded_count=uploaded_count,
        filtered_other_faces=filtered_other_faces,
        skipped_no_face=skipped_no_face,
        skipped_mismatch=skipped_mismatch,
        quality_level=quality_level,
        quality_label=quality_label,
        warnings=warnings_list,
        items=items,
        default_dir_exists=default_exists,
        use_default_dir=use_default_dir,
        pose_yaw_span=yaw_span,
        pose_roll_span=roll_span,
        photo_hashes=frozenset(photo_hashes),
    )


# ---------------------------------------------------------------- 影片空間追蹤與軌跡投票


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (
        max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
        + max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        - inter
    )
    return inter / union if union > 0.0 else 0.0


def track_faces_spatial(
    frame_faces: list[list[dict[str, Any]]],
    frame_times: list[float],
    max_gap_s: float = 1.5,
) -> list[list[dict[str, Any]]]:
    """純空間追蹤（與 scripts/self_eval/run_swap_eval.py 一致）。

    每個 frame_faces[pos] 元素須含 ``box`` (np.ndarray[4]), ``sim`` (float), ``score`` (float)。
    回傳每條軌跡的觀測列表，每個元素為 ``{pos, t, frame_idx, box, sim, score}``。
    """
    tracks: list[list[dict[str, Any]]] = []
    for pos, faces in enumerate(frame_faces):
        t = frame_times[pos]
        cand: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(tracks):
            last = tr[-1]
            if t - last["t"] > max_gap_s:
                continue
            a = last["box"]
            size = max(float(a[2] - a[0]), float(a[3] - a[1]), 1.0)
            for fi, f in enumerate(faces):
                b = f["box"]
                overlap = _iou(a, b)
                dist = float(
                    math.hypot(
                        (float(a[0] + a[2]) - float(b[0] + b[2])) / 2.0,
                        (float(a[1] + a[3]) - float(b[1] + b[3])) / 2.0,
                    )
                )
                ratio = float(b[2] - b[0]) / max(float(a[2] - a[0]), 1e-6)
                if overlap >= 0.2:
                    cand.append((1.0 + overlap, ti, fi))
                elif dist < 0.6 * size and 0.5 < ratio < 2.0:
                    cand.append((1.0 - dist / size, ti, fi))

        used_t: set[int] = set()
        used_f: set[int] = set()
        for _, ti, fi in sorted(cand, reverse=True):
            if ti not in used_t and fi not in used_f:
                tracks[ti].append({"pos": pos, "t": t, **faces[fi]})
                used_t.add(ti)
                used_f.add(fi)

        alive = [ti for ti, tr in enumerate(tracks) if t - tr[-1]["t"] <= max_gap_s]
        if len(faces) == 1 and len(alive) == 1 and not used_f:
            tracks[alive[0]].append({"pos": pos, "t": t, **faces[0]})
            used_f.add(0)

        for fi, f in enumerate(faces):
            if fi not in used_f:
                tracks.append([{"pos": pos, "t": t, **f}])

    return tracks


def _merge_spans(spans: list[tuple[float, float]]) -> list[dict[str, float]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[list[float]] = []
    for s, e in ordered:
        if merged and s <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [{"start_s": round(a, 2), "end_s": round(b, 2)} for a, b in merged]


def compute_segments_from_tracks(
    tracks: list[list[dict[str, Any]]],
    duration_s: float,
    fps: float,
    suspect_thr: float = 0.26,
    high_thr: float = 0.31,
    vote_ratio: float = DEFAULT_VOTE_RATIO,
    min_track_len: int = DEFAULT_MIN_TRACK_LEN,
    merge_gap_s: float = DEFAULT_SEGMENT_MERGE_GAP_S,
    min_segment_s: float = DEFAULT_MIN_SEGMENT_S,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, float]]]]:
    """依正式規則（ArcFace＋整段軌跡投票 X × frac_k）判定命中軌跡，再抽出超門檻連續區間。

    規則（對齊 results/self_eval_draft/swap_eval_v5.md 之 X × frac_k01）：
    - 軌跡層級：僅評估長度 >= min_track_len（預設 3 幀）的臉部軌跡；
      同一條軌跡中，cosine >= suspect_thr 的幀比例 >= vote_ratio（預設 0.10）即判定該軌跡命中。
    - 片段層級：在已命中的軌跡內，將 cosine >= suspect_thr 的幀依時間分群，
      相鄰超門檻幀間隔 <= merge_gap_s（預設 1.0 秒）合併為同一段，
      每段顯示時長最短為 min_segment_s（預設 0.6 秒）；同一條軌跡可產出多段。
    - 時間軸色塊（bands）亦依各命中片段區間標示，避免未超門檻的後半段被整段標綠。
    """
    high_thr = max(high_thr, suspect_thr)
    vote_ratio = max(0.01, min(1.0, float(vote_ratio)))
    min_track_len = max(1, int(min_track_len))
    merge_gap_s = max(0.0, float(merge_gap_s))
    min_segment_s = max(0.0, float(min_segment_s))
    step_s = 1.0 / max(fps, 0.5)

    segments: list[dict[str, Any]] = []
    suspect_spans: list[tuple[float, float]] = []
    high_spans: list[tuple[float, float]] = []

    for track_idx, tr in enumerate(tracks):
        total_frames = len(tr)
        if total_frames < min_track_len:
            continue

        ordered_tr = sorted(tr, key=lambda o: float(o["t"]))
        sims = np.asarray([o["sim"] for o in ordered_tr], dtype=np.float64)
        req_frames = max(1, int(math.ceil(vote_ratio * total_frames - 1e-12)))
        hit_frames = int(np.sum(sims >= suspect_thr))
        if hit_frames < req_frames:
            continue

        hit_obs = [o for o in ordered_tr if float(o["sim"]) >= suspect_thr]
        if not hit_obs:
            continue

        # 依相鄰超門檻幀間隔 <= merge_gap_s 合併成連續區間（一條軌跡可有多段）
        groups: list[list[dict[str, Any]]] = []
        for obs in hit_obs:
            if groups and (float(obs["t"]) - float(groups[-1][-1]["t"])) <= merge_gap_s + 1e-6:
                groups[-1].append(obs)
            else:
                groups.append([obs])

        for grp in groups:
            grp_first_t = float(grp[0]["t"])
            grp_last_t = float(grp[-1]["t"])
            seg_obs = [
                o for o in ordered_tr
                if grp_first_t - 1e-6 <= float(o["t"]) <= grp_last_t + 1e-6
            ]
            if not seg_obs:
                seg_obs = grp

            seg_sims = np.asarray([o["sim"] for o in seg_obs], dtype=np.float64)
            seg_total = len(seg_obs)
            seg_hit_frames = int(np.sum(seg_sims >= suspect_thr))
            seg_high_frames = int(np.sum(seg_sims >= high_thr))
            seg_req_frames = max(1, int(math.ceil(vote_ratio * seg_total - 1e-12)))
            seg_level = "high" if seg_high_frames >= seg_req_frames else "suspect"

            peak_obs = max(seg_obs, key=lambda o: o["sim"])
            median_sim = float(np.median(seg_sims))
            max_sim = float(np.max(seg_sims))

            start_s = max(0.0, grp_first_t)
            end_s = grp_last_t + step_s
            if duration_s > 0:
                end_s = min(duration_s, end_s)
            end_s = max(end_s, start_s + step_s)

            if min_segment_s > 0 and (end_s - start_s) < min_segment_s:
                need = min_segment_s - (end_s - start_s)
                start_s = max(0.0, start_s - need / 2.0)
                end_s = start_s + min_segment_s
                if duration_s > 0 and end_s > duration_s:
                    end_s = duration_s
                    start_s = max(0.0, end_s - min_segment_s)

            suspect_spans.append((start_s, end_s))
            if seg_level == "high":
                high_spans.append((start_s, end_s))

            segments.append(
                {
                    "track_id": track_idx,
                    "start_s": round(start_s, 2),
                    "end_s": round(end_s, 2),
                    "peak_s": round(float(peak_obs["t"]), 2),
                    "peak_frame_idx": int(peak_obs["frame_idx"]),
                    "peak_box": [float(v) for v in peak_obs["box"]],
                    "max_sim": round(max_sim, 4),
                    "median_sim": round(median_sim, 4),
                    "frame_count": seg_total,
                    "hit_frame_count": seg_hit_frames,
                    "hit_ratio": round(seg_hit_frames / max(seg_total, 1), 4),
                    "high_frame_count": seg_high_frames,
                    "high_ratio": round(seg_high_frames / max(seg_total, 1), 4),
                    "required_frames": req_frames,
                    "level": seg_level,
                    "level_label": "高度疑似" if seg_level == "high" else "疑似本人",
                }
            )

    segments.sort(key=lambda s: (s["start_s"], -s["max_sim"]))
    for idx, seg in enumerate(segments, start=1):
        seg["id"] = f"seg_{idx:03d}"

    bands = {
        "suspect": _merge_spans(suspect_spans),
        "high": _merge_spans(high_spans),
    }
    return segments, bands


REVIEW_THRESHOLD = 0.22


def compute_hit_and_review_segments(
    tracks: list[list[dict[str, Any]]],
    duration_s: float,
    fps: float,
    suspect_thr: float,
    high_thr: float,
    vote_ratio: float,
    min_track_len: int = DEFAULT_MIN_TRACK_LEN,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, float]]]]:
    segments, bands = compute_segments_from_tracks(
        tracks, duration_s, fps, suspect_thr, high_thr, vote_ratio, min_track_len,
    )
    review = []
    if suspect_thr > REVIEW_THRESHOLD:
        hit_tracks = {seg["track_id"] for seg in segments}
        # 保留原始軌跡編號。通過命中投票的軌跡不再用 0.22 切片。
        review, _ = compute_segments_from_tracks(
            [track if index not in hit_tracks else [] for index, track in enumerate(tracks)],
            duration_s, fps, REVIEW_THRESHOLD, high_thr, vote_ratio, min_track_len,
        )
        for seg in review:
            seg["id"] = seg["id"].replace("seg_", "review_", 1)
            seg["level"] = "review"
            seg["level_label"] = "待人工複核"
    return segments, review, bands


def build_frame_boxes(
    frame_times: list[float],
    tracks: list[list[dict[str, Any]]],
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """組合每個取樣幀的正規化人臉框（座標 0–1），不含特徵向量或裁切影像。"""
    hit_track_levels: dict[int, str] = {}
    for seg in segments:
        tid = int(seg["track_id"])
        lvl = str(seg["level"])
        if tid not in hit_track_levels or lvl == "high":
            hit_track_levels[tid] = lvl
    per_frame: list[list[dict[str, Any]]] = [[] for _ in range(len(frame_times))]
    for track_idx, tr in enumerate(tracks):
        is_hit = track_idx in hit_track_levels
        track_level = hit_track_levels.get(track_idx)
        for obs in tr:
            pos = int(obs["pos"])
            if 0 <= pos < len(per_frame):
                norm_box = obs.get("norm_box")
                if not norm_box or len(norm_box) != 4:
                    continue
                per_frame[pos].append(
                    {
                        "box": [round(float(v), 4) for v in norm_box],
                        "track_id": track_idx,
                        "sim": round(float(obs["sim"]), 4),
                        "is_hit_track": is_hit,
                        "track_level": track_level,
                    }
                )

    frame_boxes: list[dict[str, Any]] = []
    for pos, t_sec in enumerate(frame_times):
        faces = per_frame[pos]
        faces.sort(key=lambda item: (item["is_hit_track"], item["sim"]))
        frame_boxes.append(
            {
                "t": round(float(t_sec), 3),
                "faces": faces,
            }
        )
    return frame_boxes


def extract_segment_thumbnails(
    video_path: Path,
    segments: list[dict[str, Any]],
    thumb_dir: Path,
    short_side: int = 720,
) -> None:
    """為每個命中軌跡擷取 1 張代表臉部縮圖，寫入系統暫存區（0600）。"""
    if not segments or not video_path.exists():
        return
    thumb_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    try:
        for seg in segments:
            seg_id = seg["id"]
            track_id = int(seg.get("track_id", 0))
            frame_idx = int(seg["peak_frame_idx"])
            out_path = thumb_dir / f"{seg_id}_t{track_id}_f{frame_idx}.jpg"
            seg["thumb_file"] = out_path.name
            if out_path.exists():
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            resized, _ = resize_short_side(frame, short_side)
            box = np.asarray(seg["peak_box"], dtype=np.float32)
            jpg = _crop_face_thumb(resized, box, size=(240, 180), pad=0.65)
            out_path.write_bytes(jpg)
            out_path.chmod(0o600)
    finally:
        cap.release()


def analyze_video(
    recognizer: BaseFaceRecognizer,
    template_emb: np.ndarray,
    video_path: Path,
    thumb_dir: Path,
    fps: float = 5.0,
    short_side: int = 720,
    det_size: int = 640,
    det_thresh: float = 0.5,
    suspect_thr: float = 0.26,
    high_thr: float = 0.31,
    vote_ratio: float = DEFAULT_VOTE_RATIO,
    min_track_len: int = DEFAULT_MIN_TRACK_LEN,
    lowres_enhance: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """完整執行單支影片的抽幀 → SCRFD 偵測 → ArcFace 特徵比對 → 空間追蹤 → 整段軌跡投票。"""
    t0 = time.perf_counter()

    def report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(max(0, min(100, int(pct))), stage)

    report(3, "開啟影片並準備抽幀")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片檔案：{video_path.name}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 0.0:
        src_fps = 25.0
    est_sampled = max(1, int(round((total_src_frames / src_fps) * fps))) if total_src_frames > 0 else 100

    frame_faces: list[list[dict[str, Any]]] = []
    frame_times: list[float] = []
    curve: list[dict[str, Any]] = []
    sampled_count = 0
    raw_idx = 0
    next_k = 0
    total_faces_detected = 0
    max_sim_overall = 0.0

    try:
        while cap.grab():
            target_idx = int(round(next_k * src_fps / fps))
            if raw_idx == target_idx:
                while int(round(next_k * src_fps / fps)) <= raw_idx:
                    next_k += 1
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                t_sec = raw_idx / src_fps
                det_frame, rh, rw, box_scale = prepare_video_frame(
                    frame, short_side, lowres_enhance=lowres_enhance
                )
                faces = detect_video_faces(
                    recognizer,
                    det_frame,
                    det_size=det_size,
                    det_thresh=det_thresh,
                    small_face_fallback=lowres_enhance,
                )
                faces = _scale_detected_faces(faces, box_scale, box_scale)
                obs_list: list[dict[str, Any]] = []
                frame_max_sim: float | None = None
                for f in faces:
                    sim = float(recognizer.compute_similarity(f.emb, template_emb))
                    if frame_max_sim is None or sim > frame_max_sim:
                        frame_max_sim = sim
                    if sim > max_sim_overall:
                        max_sim_overall = sim
                    bx1, by1, bx2, by2 = [float(v) for v in f.box[:4]]
                    norm_box = [
                        round(max(0.0, min(1.0, bx1 / max(rw, 1))), 4),
                        round(max(0.0, min(1.0, by1 / max(rh, 1))), 4),
                        round(max(0.0, min(1.0, bx2 / max(rw, 1))), 4),
                        round(max(0.0, min(1.0, by2 / max(rh, 1))), 4),
                    ]
                    obs_list.append(
                        {
                            "frame_idx": raw_idx,
                            "box": f.box.copy(),
                            "norm_box": norm_box,
                            "score": float(f.score),
                            "sim": sim,
                        }
                    )
                total_faces_detected += len(obs_list)
                frame_faces.append(obs_list)
                frame_times.append(t_sec)
                curve.append(
                    {
                        "t": round(t_sec, 3),
                        "sim": round(frame_max_sim, 4) if frame_max_sim is not None else 0.0,
                        "has_face": frame_max_sim is not None,
                    }
                )
                sampled_count += 1
                if sampled_count == 1 or sampled_count % 3 == 0:
                    pct = 5 + int(min(82, (sampled_count / max(est_sampled, sampled_count)) * 82))
                    report(pct, f"分析人臉特徵（已處理 {sampled_count} 幀）")
            raw_idx += 1
    finally:
        cap.release()

    if sampled_count == 0:
        raise RuntimeError("影片中無法抽出任何有效影格，請確認影片格式是否正常。")

    duration_s = max(raw_idx / src_fps, frame_times[-1] + (1.0 / max(fps, 0.5)))

    report(89, "串接臉部軌跡與整段軌跡投票")
    tracks = track_faces_spatial(frame_faces, frame_times, max_gap_s=1.5)
    segments, review, bands = compute_hit_and_review_segments(
        tracks=tracks,
        duration_s=duration_s,
        fps=fps,
        suspect_thr=suspect_thr,
        high_thr=high_thr,
        vote_ratio=vote_ratio,
        min_track_len=min_track_len,
    )
    frame_boxes = build_frame_boxes(
        frame_times=frame_times,
        tracks=tracks,
        segments=segments,
    )

    report(95, "產生命中片段縮圖（預設模糊）")
    extract_segment_thumbnails(video_path, segments + review, thumb_dir, short_side=short_side)

    elapsed_s = time.perf_counter() - t0
    report(100, "比對完成")

    return {
        "duration_s": round(duration_s, 2),
        "source_fps": round(src_fps, 2),
        "sampled_fps": fps,
        "short_side": short_side,
        "sampled_frames": sampled_count,
        "total_faces_detected": total_faces_detected,
        "track_count": len(tracks),
        "max_sim_overall": round(max_sim_overall, 4),
        "elapsed_s": round(elapsed_s, 2),
        "curve": curve,
        "frame_times": frame_times,
        "frame_boxes": frame_boxes,
        "tracks": tracks,
        "segments": segments,
        "review_segments": review,
        "bands": bands,
        "vote_ratio": max(0.01, min(1.0, float(vote_ratio))),
        "min_track_len": max(1, int(min_track_len)),
        "lowres_enhance": bool(lowres_enhance),
    }
