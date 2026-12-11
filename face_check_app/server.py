#!/usr/bin/env python3
"""人臉比對本機操作介面後端（FastAPI，僅綁定 127.0.0.1）。

課堂、非商業研究用途。
所有上傳影片、抽幀縮圖、上傳參考照副本皆存放於系統暫存資料夾（權限 0700），
更換影片、手動清除或關閉程式時即自動刪除，不上傳至任何外部服務。
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import mimetypes
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from contextlib import asynccontextmanager, contextmanager, nullcontext
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from changelog import load_changelog
from preview_video import PreviewTask
from complaint_pack import (
    build_complaint_pack_data,
    build_complaint_pack_zip_bytes,
    extract_safe_face_match_summary,
    extract_safe_fp_match_summary,
    lookup_domain_dns_cdn,
    parse_urls,
)
from engine import (
    DEFAULT_MIN_TRACK_LEN,
    DEFAULT_VOTE_RATIO,
    PHOTO_EXTS,
    ReferencePhotoItem,
    TemplateState,
    analyze_video,
    build_frame_boxes,
    build_reference_template,
    compute_hit_and_review_segments,
    detect_video_faces,
    extract_segment_thumbnails,
)
from face_exclusions import (
    SegmentDecision,
    SegmentDecisionStore,
    bands_for_segments,
    classify_segments,
    decision_matches,
    segment_key,
)
from face_report import build_face_report_zip_bytes
from fingerprint import (
    DEFAULT_ALLOW_SMALL_ROTATION,
    DEFAULT_ENABLE_STAGE2_ORB,
    DEFAULT_MAX_ROTATION_ANGLE,
    DEFAULT_MIN_VIDEO_MATCH_FRAMES,
    DEFAULT_REGION_CONSENSUS_MIN,
    DEFAULT_REGION_MODE,
    DEFAULT_REGION_STRICT_THRESHOLD,
    DEFAULT_SECONDS_PER_HASH,
    DEFAULT_STAGE2_ORB_MIN_INLIERS,
    IMAGE_EXTS as FP_IMAGE_EXTS,
    META_DEFAULT_DISTANCE_THRESHOLD,
    META_DEFAULT_QUALITY_THRESHOLD,
    ROTATION_MAX_ANGLE_OPTIONS,
    VPDQ_AVAILABLE,
    VPDQ_MISSING_MESSAGE,
    VpdqUnavailableError,
    VIDEO_EXTS as FP_VIDEO_EXTS,
    VIDEO_SAMPLE_INTERVALS,
    build_fingerprint_entry,
    clamp_max_rotation_angle,
    clamp_video_interval,
    export_fingerprints_csv,
    export_fingerprints_json,
    match_suspicious_file,
    parse_imported_fingerprints_json,
)
from fingerprint_self_test import (
    DOWNLOAD_PRIVACY_REMINDER,
    ROLE_CONTROL,
    ROLE_SOURCE,
    SelfTestError,
    SelfTestRecordStore,
    describe_failure,
)
from recognizers import (
    host_name,
    BaseFaceRecognizer,
    create_recognizer,
    list_recognizers,
    resolve_model_root,
)
from tracker import DEFAULT_PATH as DEFAULT_TRACKER_PATH, TrackerConflict, TrackerError, TrackerLocked, TrackerStore
from tracker_api import ComplaintImportRequest, create_tracker_router


APP_DIR = Path(__file__).resolve().parent
STATIC_INDEX = APP_DIR / "static" / "index.html"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


class RethresholdRequest(BaseModel):
    suspect_thr: float = Field(0.26, ge=0.05, le=0.80)
    high_thr: float = Field(0.31, ge=0.05, le=0.90)
    vote_ratio: float = Field(DEFAULT_VOTE_RATIO, ge=0.01, le=1.0)


class ReanalyzeRequest(BaseModel):
    model_id: str = "arcface"
    fps: float = Field(5.0, ge=0.5, le=15.0)
    short_side: int = Field(720, ge=360, le=1080)
    suspect_thr: float = Field(0.26, ge=0.05, le=0.80)
    high_thr: float = Field(0.31, ge=0.05, le=0.90)
    vote_ratio: float = Field(DEFAULT_VOTE_RATIO, ge=0.01, le=1.0)


class FaceReportRequest(BaseModel):
    # 畫面上目前的門檻；沒帶就用這份比對結果現有的值
    suspect_thr: float | None = Field(None, ge=0.05, le=0.80)
    high_thr: float | None = Field(None, ge=0.05, le=0.90)
    vote_ratio: float | None = Field(None, ge=0.01, le=1.0)
    include_frames: bool = True
    include_filename: bool = False


class SegmentExclusionRequest(BaseModel):
    segment_keys: list[str] = Field(min_length=1)
    excluded: bool | None = None
    confirmed: bool = False


class FingerprintSettingsRequest(BaseModel):
    hide_filenames: bool = True


class SelfTestSettingsRequest(BaseModel):
    records_dir: str = Field("", max_length=1000)
    reset_default: bool = False


class ComplaintDnsRequest(BaseModel):
    urls: str = Field("", max_length=4000)


class ComplaintPackRequest(ComplaintImportRequest):
    uploader_account: str = Field("", max_length=160)
    hide_filenames: bool = True
    include_face_match: bool = True
    run_dns_lookup: bool = False


@contextmanager
def _temporary_fingerprint_input(file: UploadFile, directory: Path, suffix: str):
    path = None
    try:
        with file.file, tempfile.NamedTemporaryFile(dir=directory, suffix=suffix, delete=False) as target:
            path = Path(target.name)
            shutil.copyfileobj(file.file, target, length=1 << 20)
        if not path.stat().st_size:
            raise ValueError("檔案是空的。")
        yield path
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


@contextmanager
def _self_test_input(file: UploadFile, directory: Path, suffix: str, role: str):
    """同 _temporary_fingerprint_input，但接收檔案失敗時標明是哪一個檔案。"""
    entered = False
    try:
        with _temporary_fingerprint_input(file, directory, suffix) as path:
            entered = True
            yield path
    except (OSError, ValueError) as exc:
        if entered:
            raise
        raise SelfTestError(role, describe_failure(exc)) from exc


def _log_self_test_failure(exc: BaseException) -> None:
    print(f"[指紋自我測試] 失敗：{exc}", file=sys.stderr)
    traceback.print_exception(exc, file=sys.stderr)
    cause = exc.__cause__ or exc
    stderr = getattr(cause, "stderr", None)
    if stderr:
        text = stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else str(stderr)
        print(f"[指紋自我測試] 外部程式訊息：{text[-4000:]}", file=sys.stderr)
    sys.stderr.flush()


class SelfTestProgress:
    """自我測試進度。用自己的鎖，因為測試期間 state.lock 一直被持有。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {"running": False}
        self._started = 0.0

    def start(self) -> None:
        with self._lock:
            self._started = time.monotonic()
            self._data = {"running": True, "stage": "loading", "current": 0, "total": 0}

    def update(self, stage: str, current: int, total: int) -> None:
        with self._lock:
            self._data = {"running": True, "stage": stage, "current": current, "total": total}

    def finish(self) -> None:
        with self._lock:
            self._data = {"running": False}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = dict(self._data)
            if data["running"]:
                data["elapsed_s"] = int(time.monotonic() - self._started)
            return data


class AppState:
    def __init__(
        self,
        photos_dir: Path | None,
        model_root: Path | None,
        prefer_coreml: bool,
        self_test_dir: Path | None = None,
        self_test_config_path: Path | None = None,
    ):
        self.photos_dir = photos_dir
        self.model_root = resolve_model_root(model_root)
        self.prefer_coreml = prefer_coreml

        self.tmp_root = Path(tempfile.mkdtemp(prefix="face_check_app_"))
        os.chmod(self.tmp_root, 0o700)
        self.ref_upload_dir = self.tmp_root / "ref_uploads"
        self.ref_thumb_dir = self.tmp_root / "ref_thumbs"
        self.video_dir = self.tmp_root / "video"
        self.seg_thumb_dir = self.tmp_root / "seg_thumbs"
        self.fp_tmp_dir = self.tmp_root / "fp_tmp"
        for d in (
            self.ref_upload_dir,
            self.ref_thumb_dir,
            self.video_dir,
            self.seg_thumb_dir,
            self.fp_tmp_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
            os.chmod(d, 0o700)

        self.lock = threading.RLock()
        self.recognizers: dict[str, BaseFaceRecognizer] = {}
        self.active_model_id: str = "arcface"
        self.init_status: str = "loading"  # loading | ready | error
        self.init_message: str = "正在準備人臉比對和參考照片…"
        self.init_error: str | None = None

        self.use_default_dir: bool = photos_dir is not None
        self.extra_photo_paths: list[Path] = []
        # 暫存路徑 → 原始檔名，以及沒收下的上傳檔（只放記憶體，不寫入磁碟）
        self.upload_names: dict[Path, str] = {}
        self.rejected_uploads: list[tuple[str, str]] = []
        self.template: TemplateState | None = None

        self.jobs: dict[str, dict[str, Any]] = {}
        self.previews: dict[str, PreviewTask] = {}
        self.current_job_id: str | None = None

        # 已知影像指紋（僅存不可還原雜湊與品質，絕不保留原檔或縮圖）
        self.fp_entries: list[dict[str, Any]] = []
        self.fp_hide_filenames: bool = True
        self.last_fp_match: dict[str, Any] | None = None
        # 自我測試永久紀錄（預設 ~/性影像追蹤_自我測試紀錄，權限 0700，僅由使用者於介面刪除）
        self.self_test_progress = SelfTestProgress()
        self.self_test_store = SelfTestRecordStore(
            records_root=self_test_dir,
            config_path=self_test_config_path,
        )

        atexit.register(self.cleanup)
        if sys.platform == "win32":
            self._install_console_close_handler()
        if hasattr(signal, "SIGHUP"):
            def _on_sighup(_signum, _frame):
                self.cleanup()
                raise SystemExit(0)
            try:
                signal.signal(signal.SIGHUP, _on_sighup)
            except Exception:
                pass

    def _install_console_close_handler(self) -> None:
        """Windows 直接按 X 關視窗不會跑 atexit，這裡補清暫存檔。"""
        import ctypes
        from ctypes import wintypes

        handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _handler(event: int) -> bool:
            if event in (2, 5, 6):  # 關視窗、登出、關機
                self.cleanup()
            return False

        self._console_handler = handler_type(_handler)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(self._console_handler, True)

    def cancel_previews(self) -> None:
        for task in list(self.previews.values()):
            task.cancel()
        self.previews.clear()

    def cleanup(self) -> None:
        try:
            self.cancel_previews()
            if self.tmp_root.exists():
                shutil.rmtree(self.tmp_root, ignore_errors=True)
        except Exception:
            pass

    def get_recognizer(self, model_id: str = "arcface") -> BaseFaceRecognizer:
        with self.lock:
            rec = self.recognizers.get(model_id)
            if rec is None:
                # 沒有本機模型時仍可使用追蹤簿，避免 InsightFace 在啟動時自動下載。
                if model_id == "arcface" and not (self.model_root / "models" / "buffalo_l").is_dir():
                    raise RuntimeError("找不到本機 buffalo_l 模型，請依 README 放置模型檔案。")
                rec = create_recognizer(
                    model_id=model_id,
                    model_root=self.model_root,
                    prefer_coreml=self.prefer_coreml,
                )
                self.recognizers[model_id] = rec
        rec.load()
        return rec

    def initialize_in_background(self) -> None:
        def _worker() -> None:
            try:
                with self.lock:
                    self.init_status = "loading"
                    self.init_message = "正在載入人臉比對功能…"
                rec = self.get_recognizer("arcface")
                with self.lock:
                    self.init_message = "正在讀取參考照片…"
                tmpl = build_reference_template(
                    recognizer=rec,
                    default_dir=self.photos_dir,
                    extra_photo_paths=list(self.extra_photo_paths),
                    thumb_dir=self.ref_thumb_dir,
                    use_default_dir=self.use_default_dir,
                    upload_names=dict(self.upload_names),
                    rejected_uploads=list(self.rejected_uploads),
                )
                with self.lock:
                    self.template = tmpl
                    self.init_status = "ready"
                    self.init_message = "就緒"
                    self.init_error = None
            except Exception as exc:
                with self.lock:
                    self.init_status = "error"
                    self.init_error = "無法載入人臉比對功能。請確認模型檔案齊全，再重開工具。"
                    self.init_message = "工具啟動失敗"
                traceback.print_exception(exc)

        threading.Thread(target=_worker, daemon=True, name="face-check-init").start()

    def rebuild_template(self, model_id: str | None = None) -> TemplateState:
        mid = model_id or self.active_model_id
        rec = self.get_recognizer(mid)
        with self.lock:
            extra_copy = list(self.extra_photo_paths)
            use_default = self.use_default_dir
            names = dict(self.upload_names)
            rejected = list(self.rejected_uploads)
        tmpl = build_reference_template(
            recognizer=rec,
            default_dir=self.photos_dir,
            extra_photo_paths=extra_copy,
            thumb_dir=self.ref_thumb_dir,
            use_default_dir=use_default,
            upload_names=names,
            rejected_uploads=rejected,
        )
        with self.lock:
            self.template = tmpl
            self.active_model_id = mid
        return tmpl

    def clear_video_temp(self) -> None:
        with self.lock:
            self.cancel_previews()
            for p in self.video_dir.glob("*"):
                p.unlink(missing_ok=True)
            for p in self.seg_thumb_dir.glob("*"):
                p.unlink(missing_ok=True)
            self.jobs.clear()
            self.current_job_id = None

    def device_info(self) -> dict[str, Any]:
        rec = self.recognizers.get(self.active_model_id)
        if rec is None or not rec._loaded:
            return {
                "device_label": f"{host_name()} ／ 偵測中…",
                "device_short": "偵測中",
                "active_providers": [],
            }
        return {
            "device_label": rec.device_label,
            "device_short": rec.device_short,
            "active_providers": rec.active_providers,
        }


def _public_job_view(job: dict[str, Any]) -> dict[str, Any]:
    out = {
        "job_id": job["job_id"],
        "status": job["status"],
        "progress": job["progress"],
        "stage": job["stage"],
        "error": job["error"],
        "filename": job["filename"],
        "model_id": job["model_id"],
        "fps": job["fps"],
        "short_side": job["short_side"],
        "suspect_thr": job["suspect_thr"],
        "high_thr": job["high_thr"],
        "vote_ratio": job["vote_ratio"],
        "device_label": job["device_label"],
        "device_short": job["device_short"],
        "video_url": f"/api/jobs/{job['job_id']}/video" if job.get("video_path") else None,
        "result": None,
    }
    preview = job.get("preview")
    out["preview"] = preview.public() if preview is not None else None
    res = job.get("result")
    if res is not None:
        kept_segments, pending_segments, excluded_segments = classify_segments(
            job, res["segments"], res.get("review_segments", [])
        )
        excluded_keys = {segment_key(seg) for seg in excluded_segments}
        public_segments = []
        public_reviews = []
        for seg in sorted(kept_segments + pending_segments + excluded_segments, key=lambda s: (s["start_s"], -s["max_sim"])):
            key = segment_key(seg)
            target = public_reviews if seg["level"] == "review" else public_segments
            target.append(
                {
                    "id": seg["id"],
                    "exclusion_key": key,
                    "excluded": key in excluded_keys,
                    "track_id": seg["track_id"],
                    "start_s": seg["start_s"],
                    "end_s": seg["end_s"],
                    "peak_s": seg["peak_s"],
                    "max_sim": seg["max_sim"],
                    "median_sim": seg["median_sim"],
                    "frame_count": seg["frame_count"],
                    "hit_frame_count": seg["hit_frame_count"],
                    "hit_ratio": seg["hit_ratio"],
                    "high_frame_count": seg["high_frame_count"],
                    "high_ratio": seg["high_ratio"],
                    "required_frames": seg["required_frames"],
                    "level": seg["level"],
                    "level_label": seg["level_label"],
                    "thumb_url": (
                        f"/api/jobs/{job['job_id']}/thumb/{seg['thumb_file']}"
                        if seg.get("thumb_file")
                        else None
                    ),
                }
            )
        out["result"] = {
            "duration_s": res["duration_s"],
            "source_fps": res["source_fps"],
            "sampled_fps": res["sampled_fps"],
            "short_side": res["short_side"],
            "sampled_frames": res["sampled_frames"],
            "total_faces_detected": res["total_faces_detected"],
            "track_count": res["track_count"],
            "max_sim_overall": res["max_sim_overall"],
            "elapsed_s": res["elapsed_s"],
            "curve": res["curve"],
            "frame_boxes": res.get("frame_boxes", []),
            "bands": (
                bands_for_segments(kept_segments)
                if any(seg["level"] != "review" for seg in excluded_segments)
                or any(seg["level"] == "confirmed" for seg in kept_segments)
                else res["bands"]
            ),
            "segments": public_segments,
            "review_segments": public_reviews,
            "decision_warning": job.get("decision_warning"),
            "vote_ratio": res["vote_ratio"],
            "min_track_len": res["min_track_len"],
        }
    return out


def create_app(
    photos_dir: Path | None = None,
    model_root: Path | None = None,
    prefer_coreml: bool = True,
    tracker_path: Path = DEFAULT_TRACKER_PATH,
    self_test_dir: Path | None = None,
    self_test_config_path: Path | None = None,
    decision_path: Path | None = None,
) -> FastAPI:
    state = AppState(
        photos_dir=photos_dir,
        model_root=model_root,
        prefer_coreml=prefer_coreml,
        self_test_dir=self_test_dir,
        self_test_config_path=self_test_config_path,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.initialize_in_background()
        try:
            yield
        finally:
            state.cleanup()

    app = FastAPI(title="人臉比對（本機研究工具）", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.include_router(create_tracker_router(TrackerStore(tracker_path), state, _temporary_fingerprint_input))
    decisions = SegmentDecisionStore(decision_path or tracker_path.with_name("face_review.sqlite3"))

    @app.exception_handler(TrackerError)
    async def tracker_error(_request: Request, exc: TrackerError):
        status = 401 if isinstance(exc, TrackerLocked) else 409 if isinstance(exc, TrackerConflict) else 400
        return JSONResponse({"detail": str(exc)}, status_code=status)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/api/tracker/"):
            # 避免驗證錯誤回顯密碼、備註或其他案件內容。
            return JSONResponse({"detail": "送出的欄位格式或長度不符，請檢查後再試。"}, status_code=422)
        return await request_validation_exception_handler(request, exc)

    @app.middleware("http")
    async def restrict_fingerprint_origin(request: Request, call_next):
        tracker_request = request.url.path.startswith("/api/tracker/")
        path = request.url.path
        exclusion_request = path.startswith("/api/jobs/") and path.endswith("/segment-exclusions")
        if tracker_request or exclusion_request or path.startswith(("/api/fingerprint/", "/api/complaint/")):
            origin = request.headers.get("origin")
            expected_origin = f"{request.url.scheme}://{request.url.netloc}"
            if (origin and origin != expected_origin) or request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "請從本機工具頁面操作此功能。"}, status_code=403,
                                    headers={"Cache-Control": "no-store"})
        response = await call_next(request)
        if tracker_request:
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", response_class=HTMLResponse)
    def index():
        if not STATIC_INDEX.exists():
            raise HTTPException(status_code=500, detail="找不到前端頁面 index.html")
        return HTMLResponse(
            content=STATIC_INDEX.read_text(encoding="utf-8"),
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "connect-src 'self'; form-action 'self'; frame-ancestors 'none'",
                "Referrer-Policy": "no-referrer",
            },
        )

    @app.get("/assets/fingerprint.js", include_in_schema=False)
    def fingerprint_script():
        return FileResponse(APP_DIR / "static" / "fingerprint.js", media_type="text/javascript")

    @app.get("/assets/complaint.js", include_in_schema=False)
    def complaint_script():
        return FileResponse(APP_DIR / "static" / "complaint.js", media_type="text/javascript")

    @app.get("/assets/tracker.js", include_in_schema=False)
    def tracker_script():
        return FileResponse(APP_DIR / "static" / "tracker.js", media_type="text/javascript")

    @app.get("/api/changelog")
    def get_changelog():
        return JSONResponse(load_changelog(), headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def get_status():
        with state.lock:
            tmpl = state.template.to_public_dict() if state.template is not None else None
            dev = state.device_info()
            return JSONResponse(
                {
                    "notices": [] if VPDQ_AVAILABLE else [VPDQ_MISSING_MESSAGE],
                    "init_status": state.init_status,
                    "init_message": state.init_message,
                    "init_error": state.init_error,
                    "active_model_id": state.active_model_id,
                    "models": list_recognizers(),
                    "default_photos_dir": str(state.photos_dir) if state.photos_dir else None,
                    "use_default_dir": state.use_default_dir,
                    "defaults": {
                        "fps": 5.0,
                        "short_side": 720,
                        "suspect_thr": 0.26,
                        "high_thr": 0.31,
                        "vote_ratio": DEFAULT_VOTE_RATIO,
                        "min_track_len": DEFAULT_MIN_TRACK_LEN,
                    },
                    "device": dev,
                    "template": tmpl,
                    "current_job_id": state.current_job_id,
                },
                headers={"Cache-Control": "no-store"},
            )

    @app.get("/api/template/thumb/{thumb_id}")
    def get_ref_thumb(thumb_id: str):
        safe_id = Path(thumb_id).name
        if not safe_id.startswith("ref_"):
            raise HTTPException(status_code=404, detail="無效的縮圖編號")
        path = state.ref_thumb_dir / f"{safe_id}.jpg"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="找不到縮圖")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/template/upload")
    async def upload_ref_photos(
        files: list[UploadFile] = File(...),
        replace_default: bool = Form(False),
    ):
        saved: list[Path] = []
        names: dict[Path, str] = {}
        rejected: list[tuple[str, str]] = []
        try:
            for uf in files:
                orig_name = Path(uf.filename or "photo.jpg").name
                ext = Path(orig_name).suffix.lower()
                if ext not in PHOTO_EXTS:
                    rejected.append((orig_name, "unsupported"))
                    continue
                dst = state.ref_upload_dir / f"up_{uuid.uuid4().hex[:12]}{ext}"
                data = await uf.read()
                if not data:
                    rejected.append((orig_name, "error"))
                    continue
                dst.write_bytes(data)
                os.chmod(dst, 0o600)
                saved.append(dst)
                names[dst] = orig_name
        except Exception:
            for p in saved:
                p.unlink(missing_ok=True)
            raise

        if not saved:
            # 一張都沒收下：保留目前的樣板與比對結果，只把這些檔案列進逐張結果
            template_view = None
            with state.lock:
                state.rejected_uploads.extend(rejected)
                if state.template is not None:
                    start = sum(1 for it in state.template.items if it.id.startswith("skip_"))
                    state.template.items.extend(
                        ReferencePhotoItem(id=f"skip_{i:03d}", source="upload", status=status, filename=name)
                        for i, (name, status) in enumerate(rejected, start=start + 1)
                    )
                    template_view = state.template.to_public_dict()
            return JSONResponse(
                {"detail": "未收到支援格式的照片（支援 jpg / png / webp / heic）。", "template": template_view},
                status_code=400,
                headers={"Cache-Control": "no-store"},
            )

        with state.lock:
            had_job = state.current_job_id is not None or bool(state.jobs)
            if replace_default:
                state.use_default_dir = False
                saved_resolved = {p.resolve() for p in saved}
                for old in state.extra_photo_paths:
                    old.unlink(missing_ok=True)
                for p in state.ref_upload_dir.glob("*"):
                    if p.is_file() and p.resolve() not in saved_resolved:
                        p.unlink(missing_ok=True)
                state.extra_photo_paths = saved
                state.upload_names = names
                state.rejected_uploads = rejected
            else:
                state.extra_photo_paths.extend(saved)
                state.upload_names.update(names)
                state.rejected_uploads.extend(rejected)
            # 切換或更新參考照片後，自動清掉上一次的比對結果與暫存影片，避免把 A 的結果誤看成 B
            state.clear_video_temp()

        tmpl = state.rebuild_template()
        return JSONResponse(
            {
                "template": tmpl.to_public_dict(),
                "added": len(saved),
                "replaced": bool(replace_default),
                "cleared_previous_job": had_job,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/template/reset")
    def reset_ref_photos():
        with state.lock:
            had_job = state.current_job_id is not None or bool(state.jobs)
            state.use_default_dir = state.photos_dir is not None
            for p in state.ref_upload_dir.glob("*"):
                if p.is_file():
                    p.unlink(missing_ok=True)
            state.extra_photo_paths = []
            state.upload_names = {}
            state.rejected_uploads = []
            # 重設參考照片時一併清掉上一次的比對結果與暫存影片
            state.clear_video_temp()
        tmpl = state.rebuild_template()
        return JSONResponse(
            {
                "template": tmpl.to_public_dict(),
                "cleared_previous_job": had_job,
            },
            headers={"Cache-Control": "no-store"},
        )

    def _start_analysis_job(
        video_path: Path,
        filename: str,
        video_hash: str,
        model_id: str,
        fps: float,
        short_side: int,
        suspect_thr: float,
        high_thr: float,
        vote_ratio: float = DEFAULT_VOTE_RATIO,
    ) -> dict[str, Any]:
        with state.lock:
            if state.template is None or state.template.template_emb is None:
                has_photos = state.template is not None and state.template.total_count > 0
                raise HTTPException(
                    status_code=400,
                    detail="請先加入至少一張看得清楚臉的參考照片。"
                    if has_photos
                    else "還沒有參考照片。請先在「參考照片」按「多加幾張照片」上傳，再開始比對。",
                )
            template_emb = state.template.template_emb.copy()
            photo_hashes = state.template.photo_hashes
            # 匯出報告用的張數摘要（不含檔名、照片或特徵）
            reference_summary = {
                key: getattr(state.template, key)
                for key in ("used_count", "total_count", "skipped_no_face", "skipped_mismatch")
            }
            dev = state.device_info()

        job_id = uuid.uuid4().hex[:12]
        high_thr = max(high_thr, suspect_thr)
        vote_ratio = max(0.01, min(1.0, float(vote_ratio)))
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "progress": 1,
            "stage": "準備分析影片…",
            "error": None,
            "filename": filename,
            "video_path": video_path,
            "video_hash": video_hash,
            "photo_hashes": photo_hashes,
            "preview": state.previews.get(str(video_path)),
            "model_id": model_id,
            "fps": fps,
            "short_side": short_side,
            "suspect_thr": suspect_thr,
            "high_thr": high_thr,
            "vote_ratio": vote_ratio,
            "device_label": dev["device_label"],
            "device_short": dev["device_short"],
            "reference_summary": reference_summary,
            "result": None,
        }
        with state.lock:
            state.jobs[job_id] = job
            state.current_job_id = job_id

        def _run() -> None:
            try:
                rec = state.get_recognizer(model_id)
                with state.lock:
                    job["device_label"] = rec.device_label
                    job["device_short"] = rec.device_short

                def on_progress(pct: int, stage: str) -> None:
                    with state.lock:
                        job["progress"] = pct
                        job["stage"] = {
                            3: "正在開啟影片…",
                            89: "正在整理相似片段…",
                            95: "正在準備片段縮圖…",
                        }.get(pct, stage.replace("分析人臉特徵（已處理", "正在比對人臉（已檢查").replace(" 幀）", " 張畫面）"))

                res = analyze_video(
                    recognizer=rec,
                    template_emb=template_emb,
                    video_path=video_path,
                    thumb_dir=state.seg_thumb_dir,
                    fps=fps,
                    short_side=short_side,
                    suspect_thr=suspect_thr,
                    high_thr=high_thr,
                    vote_ratio=vote_ratio,
                    min_track_len=DEFAULT_MIN_TRACK_LEN,
                    progress_cb=on_progress,
                )
                marks, warning = (), None
                try:
                    marks = decisions.read(video_hash, photo_hashes)
                except (OSError, sqlite3.Error, ValueError):
                    warning = "讀不到之前的複核紀錄，這次會先顯示所有符合條件的片段。"
                with state.lock:
                    job["result"] = res
                    job["segment_decisions"] = marks
                    job["decision_warning"] = warning
                    job["status"] = "done"
                    job["progress"] = 100
                    job["stage"] = "比對完成"
            except Exception as exc:
                with state.lock:
                    job["status"] = "error"
                    job["error"] = "影片比對沒完成。請先確認影片能正常播放，再試一次。"
                    job["stage"] = "影片比對沒完成"
                traceback.print_exception(exc)

        threading.Thread(target=_run, daemon=True, name=f"face-check-job-{job_id}").start()
        return _public_job_view(job)

    @app.post("/api/analyze")
    async def upload_and_analyze(
        video: UploadFile = File(...),
        model_id: str = Form("arcface"),
        fps: float = Form(5.0),
        short_side: int = Form(720),
        suspect_thr: float = Form(0.26),
        high_thr: float = Form(0.31),
        vote_ratio: float = Form(DEFAULT_VOTE_RATIO),
    ):
        orig_name = Path(video.filename or "待確認影片.mp4").name
        ext = Path(orig_name).suffix.lower() or ".mp4"
        if ext not in VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"無法使用 {ext} 影片。請選 MP4、MOV、M4V、WebM、MKV 或 AVI。")

        fps = max(0.5, min(15.0, float(fps)))
        short_side = max(360, min(1080, int(short_side)))
        suspect_thr = max(0.05, min(0.80, float(suspect_thr)))
        high_thr = max(suspect_thr, min(0.90, float(high_thr)))
        vote_ratio = max(0.01, min(1.0, float(vote_ratio)))

        # 上傳新影片前，立刻刪除前一支暫存影片與縮圖
        state.clear_video_temp()

        video_path = state.video_dir / f"vid_{uuid.uuid4().hex[:12]}{ext}"
        digest = hashlib.sha256()
        with open(video_path, "wb") as out_f:
            while True:
                chunk = await video.read(1 << 20)
                if not chunk:
                    break
                out_f.write(chunk)
                digest.update(chunk)
        os.chmod(video_path, 0o600)
        # 同時準備播放用預覽檔（分析仍用原檔）
        with state.lock:
            state.previews[str(video_path)] = PreviewTask(video_path)

        view = _start_analysis_job(
            video_path=video_path,
            filename=orig_name,
            video_hash=digest.hexdigest(),
            model_id=model_id,
            fps=fps,
            short_side=short_side,
            suspect_thr=suspect_thr,
            high_thr=high_thr,
            vote_ratio=vote_ratio,
        )
        return JSONResponse(view, headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        with state.lock:
            job = state.jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="找不到這次比對。請重新選擇影片。")
            view = _public_job_view(job)
        return JSONResponse(view, headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/{job_id}/segment-exclusions")
    def update_segment_exclusions(job_id: str, req: SegmentExclusionRequest):
        if req.confirmed == (req.excluded is not None):
            raise HTTPException(status_code=422, detail="請選擇確認、排除或復原。")
        with state.lock:
            job = state.jobs.get(job_id)
            if job is None or job.get("status") != "done" or job.get("result") is None:
                raise HTTPException(status_code=404, detail="找不到這次比對的片段。")
            keys = set(req.segment_keys)
            result = job["result"]
            reviews = result.get("review_segments", [])
            choices = reviews if req.confirmed else result["segments"] + reviews
            by_key = {segment_key(seg): seg for seg in choices}
            if not keys.issubset(by_key):
                raise HTTPException(status_code=409, detail="片段已更新，請重新勾選。")
            selected = [by_key[key] for key in keys]
            photos = job["photo_hashes"]
            track_scopes = dict(job.get("decision_tracks", {}))
            additions, removals = set(), set()
            if req.confirmed or req.excluded:
                kind = "confirm" if req.confirmed else "exclude"
                for seg in selected:
                    mark = SegmentDecision(kind, seg["start_s"], seg["end_s"], photos)
                    additions.add(mark)
                    track_scopes[mark] = track_scopes.get(mark, frozenset()) | {seg["track_id"]}
            else:
                removals = {
                    mark for mark in job.get("segment_decisions", ())
                    if mark.kind == "exclude" and any(decision_matches(job, mark, seg) for seg in selected)
                }
                for mark in removals:
                    track_scopes.pop(mark, None)
            try:
                marks = decisions.update(job["video_hash"], photos, additions, removals)
            except (OSError, sqlite3.Error, ValueError):
                raise HTTPException(status_code=500, detail="無法儲存複核紀錄，請稍後再試。")
            job["segment_decisions"] = marks
            job["decision_tracks"] = track_scopes
            job["decision_warning"] = None
            view = _public_job_view(job)
        return JSONResponse(view, headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/{job_id}/rethreshold")
    def rethreshold_job(job_id: str, req: RethresholdRequest):
        with state.lock:
            job = state.jobs.get(job_id)
            if job is None or job.get("result") is None:
                raise HTTPException(status_code=404, detail="還沒有比對結果。請先比對一部影片。")
            res = job["result"]
            video_path: Path = job["video_path"]
            suspect_thr = float(req.suspect_thr)
            high_thr = max(float(req.high_thr), suspect_thr)
            vote_ratio = max(0.01, min(1.0, float(req.vote_ratio)))

            segments, review, bands = compute_hit_and_review_segments(
                tracks=res["tracks"],
                duration_s=res["duration_s"],
                fps=res["sampled_fps"],
                suspect_thr=suspect_thr,
                high_thr=high_thr,
                vote_ratio=vote_ratio,
                min_track_len=res.get("min_track_len", DEFAULT_MIN_TRACK_LEN),
            )
            extract_segment_thumbnails(
                video_path=video_path,
                segments=segments + review,
                thumb_dir=state.seg_thumb_dir,
                short_side=res["short_side"],
            )
            res["segments"] = segments
            res["review_segments"] = review
            res["bands"] = bands
            res["frame_boxes"] = build_frame_boxes(
                frame_times=res.get("frame_times", []),
                tracks=res["tracks"],
                segments=segments,
            )
            res["vote_ratio"] = vote_ratio
            job["suspect_thr"] = suspect_thr
            job["high_thr"] = high_thr
            job["vote_ratio"] = vote_ratio
            view = _public_job_view(job)
        return JSONResponse(view, headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/{job_id}/reanalyze")
    def reanalyze_job(job_id: str, req: ReanalyzeRequest):
        with state.lock:
            job = state.jobs.get(job_id)
            if job is None or not job.get("video_path") or not Path(job["video_path"]).exists():
                raise HTTPException(status_code=404, detail="找不到目前的暫存影片，請重新上傳。")
            video_path = Path(job["video_path"])
            filename = job["filename"]
            video_hash = job["video_hash"]
            for p in state.seg_thumb_dir.glob("*"):
                p.unlink(missing_ok=True)
        view = _start_analysis_job(
            video_path=video_path,
            filename=filename,
            video_hash=video_hash,
            model_id=req.model_id,
            fps=req.fps,
            short_side=req.short_side,
            suspect_thr=req.suspect_thr,
            high_thr=req.high_thr,
            vote_ratio=req.vote_ratio,
        )
        return JSONResponse(view, headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/{job_id}/export")
    def export_job_report(job_id: str, req: FaceReportRequest, request: Request):
        origin = request.headers.get("origin")
        expected_origin = f"{request.url.scheme}://{request.url.netloc}"
        if (origin and origin != expected_origin) or request.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(status_code=403, detail="請從本機工具頁面操作此功能。")
        with state.lock:
            job = state.jobs.get(job_id)
            if job is None or job.get("status") != "done" or job.get("result") is None:
                raise HTTPException(status_code=404, detail="尚無可下載的比對結果，請先完成一次比對。")
            snapshot = dict(job)
            snapshot["result"] = dict(job["result"])
        suspect_thr = float(req.suspect_thr if req.suspect_thr is not None else snapshot["suspect_thr"])
        high_thr = max(float(req.high_thr if req.high_thr is not None else snapshot["high_thr"]), suspect_thr)
        vote_ratio = float(req.vote_ratio if req.vote_ratio is not None else snapshot["vote_ratio"])

        detect_boxes = None
        if req.include_frames:
            rec = state.get_recognizer(snapshot["model_id"])

            def detect_boxes(frame):
                # 只為了打馬賽克再找一次臉（放寬偵測，不影響比對結果）；特徵向量立即丟棄
                return [f.box for f in detect_video_faces(rec, frame, det_size=960, det_thresh=0.3)]

        try:
            # 只在記憶體中組 ZIP，伺服器不留副本
            data = build_face_report_zip_bytes(
                snapshot,
                suspect_thr=suspect_thr,
                high_thr=high_thr,
                vote_ratio=vote_ratio,
                include_frames=req.include_frames,
                include_filename=req.include_filename,
                detect_boxes=detect_boxes,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return Response(
            content=data,
            media_type="application/zip",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'attachment; filename="face_match_report_{stamp}.zip"',
            },
        )

    @app.get("/api/jobs/{job_id}/video")
    def stream_job_video(job_id: str):
        with state.lock:
            job = state.jobs.get(job_id)
            if job is None or not job.get("video_path"):
                raise HTTPException(status_code=404, detail="找不到暫存影片")
            preview = job.get("preview")
            video_path = preview.playback_path() if preview is not None else Path(job["video_path"])
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail="暫存影片已清除")
        media_type, _ = mimetypes.guess_type(video_path.name)
        return FileResponse(
            video_path,
            media_type=media_type or "video/mp4",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/jobs/{job_id}/thumb/{thumb_file}")
    def get_segment_thumb(job_id: str, thumb_file: str):
        with state.lock:
            if job_id not in state.jobs:
                raise HTTPException(status_code=404, detail="找不到比對工作")
        safe_name = Path(thumb_file).name
        path = state.seg_thumb_dir / safe_name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="找不到縮圖")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/video/clear")
    def clear_video():
        # 「清除暫存」只清除真正的暫存（影片與影格縮圖），不動永久保留的自我測試紀錄
        state.clear_video_temp()
        return JSONResponse({"cleared": True}, headers={"Cache-Control": "no-store"})

    # ---------------- 已知影像指紋（PDQ / vPDQ）API ----------------

    def _public_fp_list_locked() -> dict[str, Any]:
        hide = state.fp_hide_filenames
        items = []
        total_hashes = 0
        high_q_total = 0
        for idx, e in enumerate(state.fp_entries):
            total_hashes += int(e["fingerprint_count"])
            high_q_total += int(e.get("high_quality_count", 0))
            pdq_hex = e.get("pdq_hex") or ""
            items.append(
                {
                    "id": e["id"],
                    "index": idx + 1,
                    "label": f"匿名項目 #{idx + 1}" if hide else e["orig_filename"],
                    "media_type": e["media_type"],
                    "algorithm": e["algorithm"],
                    "signal_type": e["signal_type"],
                    "fingerprint_count": e["fingerprint_count"],
                    "region_count": e.get("region_count"),
                    "crop_region_count": e.get("crop_region_count"),
                    "debordered": bool(e.get("debordered", False)),
                    "has_orb2_features": bool(e.get("has_orb2_features", False)),
                    "orb2_point_count": int(e.get("orb2_point_count", 0)),
                    "high_quality_count": e.get("high_quality_count", 0),
                    "quality": e.get("quality", 0),
                    "quality_min": e.get("quality_min"),
                    "quality_max": e.get("quality_max"),
                    "duration_s": e.get("duration_s"),
                    "seconds_per_hash": e.get("seconds_per_hash"),
                    "pdq_preview": f"{pdq_hex[:16]}…" if pdq_hex else "",
                    "created_at": e.get("created_at"),
                }
            )
        return {
            "entries": items,
            "entry_count": len(items),
            "total_fingerprints": total_hashes,
            "high_quality_fingerprints": high_q_total,
            "hide_filenames": hide,
            "defaults": {
                "distance_threshold": META_DEFAULT_DISTANCE_THRESHOLD,
                "quality_threshold": META_DEFAULT_QUALITY_THRESHOLD,
                "seconds_per_hash": DEFAULT_SECONDS_PER_HASH,
                "video_sample_intervals": VIDEO_SAMPLE_INTERVALS,
                "check_dihedral": True,
                "min_video_match_frames": DEFAULT_MIN_VIDEO_MATCH_FRAMES,
                "region_mode": DEFAULT_REGION_MODE,
                "region_strict_threshold": DEFAULT_REGION_STRICT_THRESHOLD,
                "min_region_consensus": DEFAULT_REGION_CONSENSUS_MIN,
                "allow_small_rotation": DEFAULT_ALLOW_SMALL_ROTATION,
                "max_rotation_angle": DEFAULT_MAX_ROTATION_ANGLE,
                "rotation_max_angle_options": ROTATION_MAX_ANGLE_OPTIONS,
                "enable_stage2_orb": DEFAULT_ENABLE_STAGE2_ORB,
                "stage2_orb_min_inliers": DEFAULT_STAGE2_ORB_MIN_INLIERS,
            },
        }

    @app.get("/api/fingerprint/list")
    def fp_list():
        with state.lock:
            payload = _public_fp_list_locked()
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.post("/api/fingerprint/settings")
    def fp_settings(req: FingerprintSettingsRequest):
        with state.lock:
            state.fp_hide_filenames = bool(req.hide_filenames)
            payload = _public_fp_list_locked()
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.post("/api/fingerprint/add")
    def fp_add(
        files: list[UploadFile] = File(...),
        seconds_per_hash: float = Form(DEFAULT_SECONDS_PER_HASH),
        prune_distance: int = Form(0),
    ):
        seconds_per_hash = clamp_video_interval(seconds_per_hash)
        prune_distance = max(0, min(10, int(prune_distance)))

        added: list[dict[str, Any]] = []
        skipped: list[str] = []
        allowed_exts = FP_IMAGE_EXTS | FP_VIDEO_EXTS

        for uf in files:
            orig_name = Path(uf.filename or "未命名檔案").name
            ext = Path(orig_name).suffix.lower()
            if ext not in allowed_exts:
                skipped.append("格式不支援")
                uf.file.close()
                continue

            try:
                with _temporary_fingerprint_input(uf, state.fp_tmp_dir, ext) as tmp_path:
                    entry = build_fingerprint_entry(
                        file_path=tmp_path,
                        orig_filename=orig_name,
                        seconds_per_hash=seconds_per_hash,
                        prune_distance=prune_distance,
                        tmp_dir=state.fp_tmp_dir,
                    )
                added.append(entry)
            except VpdqUnavailableError as exc:
                skipped.append(str(exc))
            except Exception:
                skipped.append("無法讀取檔案中的影像")

        if not added:
            detail = "選的檔案都無法建立指紋。"
            if skipped:
                detail += f" 略過：{', '.join(skipped[:3])}"
            raise HTTPException(status_code=400, detail=detail)

        with state.lock:
            state.fp_entries.extend(added)
            payload = _public_fp_list_locked()

        payload["added_count"] = len(added)
        payload["added_fingerprints"] = sum(int(e["fingerprint_count"]) for e in added)
        payload["skipped"] = skipped
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.post("/api/fingerprint/import")
    async def fp_import(file: UploadFile = File(...)):
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="匯入檔案為空。")
        try:
            data = json.loads(raw.decode("utf-8"))
            imported = parse_imported_fingerprints_json(data)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="讀不懂這個指紋檔。請選擇本工具匯出的 JSON 檔。") from exc

        with state.lock:
            state.fp_entries.extend(imported)
            payload = _public_fp_list_locked()
        payload["imported_count"] = len(imported)
        payload["imported_fingerprints"] = sum(int(e["fingerprint_count"]) for e in imported)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.delete("/api/fingerprint/{entry_id}")
    def fp_delete(entry_id: str):
        with state.lock:
            before = len(state.fp_entries)
            state.fp_entries = [e for e in state.fp_entries if e["id"] != entry_id]
            if len(state.fp_entries) == before:
                raise HTTPException(status_code=404, detail="找不到指定的指紋項目")
            payload = _public_fp_list_locked()
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.post("/api/fingerprint/clear")
    def fp_clear():
        with state.lock:
            state.fp_entries.clear()
            state.last_fp_match = None
            payload = _public_fp_list_locked()
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/fingerprint/export")
    def fp_export(
        fmt: str = Query("json", alias="format"),
        hide_filenames: bool | None = Query(None),
        include_local_features: bool = Query(False),
    ):
        with state.lock:
            if not state.fp_entries:
                raise HTTPException(status_code=400, detail="清單還沒有指紋。請先加入照片或影片。")
            hide = state.fp_hide_filenames if hide_filenames is None else bool(hide_filenames)
            entries_copy = list(state.fp_entries)

        fmt_l = fmt.strip().lower()
        if fmt_l == "csv":
            csv_text = export_fingerprints_csv(entries_copy, hide_filenames=hide)
            return Response(
                content="\ufeff" + csv_text,  # UTF-8 BOM 方便 Excel 直接開繁中欄位
                media_type="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": 'attachment; filename="fingerprints_pdq_vpdq.csv"',
                    "Cache-Control": "no-store",
                },
            )
        if fmt_l == "json":
            obj = export_fingerprints_json(
                entries_copy, hide_filenames=hide, include_local_features=include_local_features,
            )
            filename = "fingerprints_pdq_vpdq_local_only.json" if include_local_features else "fingerprints_pdq_vpdq.json"
            return Response(
                content=json.dumps(obj, ensure_ascii=False, indent=2),
                media_type="application/json; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "Cache-Control": "no-store",
                },
            )
        raise HTTPException(status_code=400, detail="僅支援 format=json 或 format=csv")

    @app.post("/api/fingerprint/match")
    def fp_match(
        file: UploadFile = File(...),
        distance_threshold: int = Form(META_DEFAULT_DISTANCE_THRESHOLD),
        quality_threshold: int = Form(META_DEFAULT_QUALITY_THRESHOLD),
        check_dihedral: bool = Form(True),
        seconds_per_hash: float | None = Form(None),
        min_video_match_frames: int = Form(DEFAULT_MIN_VIDEO_MATCH_FRAMES),
        allow_small_rotation: bool = Form(DEFAULT_ALLOW_SMALL_ROTATION),
        max_rotation_angle: int = Form(DEFAULT_MAX_ROTATION_ANGLE),
        enable_stage2_orb: bool = Form(DEFAULT_ENABLE_STAGE2_ORB),
    ):
        with state.lock:
            if not state.fp_entries:
                raise HTTPException(status_code=400, detail="請先加入已知照片、影片或匯入指紋檔。")
            entries_copy = list(state.fp_entries)
            hide = state.fp_hide_filenames

        orig_name = Path(file.filename or "可疑檔案").name
        ext = Path(orig_name).suffix.lower()
        if ext not in (FP_IMAGE_EXTS | FP_VIDEO_EXTS):
            raise HTTPException(status_code=400, detail=f"不支援的可疑檔案格式：{ext}")

        distance_threshold = max(0, min(128, int(distance_threshold)))
        quality_threshold = max(0, min(100, int(quality_threshold)))
        min_video_match_frames = max(1, min(10, int(min_video_match_frames)))
        max_rotation_angle = clamp_max_rotation_angle(max_rotation_angle)

        try:
            with _temporary_fingerprint_input(file, state.fp_tmp_dir, ext) as tmp_path:
                result = match_suspicious_file(
                    file_path=tmp_path,
                    orig_filename=orig_name,
                    bank_entries=entries_copy,
                    distance_threshold=distance_threshold,
                    quality_threshold=quality_threshold,
                    check_dihedral=bool(check_dihedral),
                    seconds_per_hash=seconds_per_hash,
                    min_video_match_frames=min_video_match_frames,
                    allow_small_rotation=bool(allow_small_rotation),
                    max_rotation_angle=max_rotation_angle,
                    enable_stage2_orb=bool(enable_stage2_orb),
                    tmp_dir=state.fp_tmp_dir,
                )
        except VpdqUnavailableError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:
            raise HTTPException(status_code=400, detail="讀不到檔案裡的畫面。請確認檔案能正常開啟。")

        if hide:
            result["query"].pop("filename", None)
        label_map = {
            e["id"]: (f"匿名項目 #{idx + 1}" if hide else e["orig_filename"])
            for idx, e in enumerate(entries_copy)
        }
        algo_map = {e["id"]: e["algorithm"] for e in entries_copy}
        for comp in result["comparisons"]:
            comp["entry_label"] = label_map.get(comp["entry_id"], comp["entry_id"])
            comp["entry_algorithm"] = algo_map.get(comp["entry_id"], "PDQ")

        with state.lock:
            state.last_fp_match = result

        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    def _public_self_test_record(record_dir: Path, data: dict[str, Any]) -> dict[str, Any]:
        record_id = data["record_id"]
        base_url = f"/api/fingerprint/self-test/records/{record_id}"

        orig_info = dict(data.get("original_info") or {})
        orig_preview = orig_info.get("preview_file")
        if orig_preview:
            orig_info["preview_url"] = f"{base_url}/preview/{Path(orig_preview).name}"

        public_rows = []
        for row in data.get("rows") or []:
            pub_row = {k: v for k, v in row.items() if k != "artifact"}
            art = row.get("artifact")
            if isinstance(art, dict):
                pub_art = {
                    "filename": art.get("filename"),
                    "mime_type": art.get("mime_type"),
                    "width": art.get("width"),
                    "height": art.get("height"),
                    "file_size": art.get("file_size"),
                    "original_timestamp_s": art.get("original_timestamp_s"),
                    "variant_timestamp_s": art.get("variant_timestamp_s"),
                    "preview_url": (
                        f"{base_url}/preview/{Path(art['preview_file']).name}"
                        if art.get("preview_file")
                        else None
                    ),
                    "original_preview_url": (
                        f"{base_url}/preview/{Path(art['original_preview_file']).name}"
                        if art.get("original_preview_file")
                        else None
                    ),
                }
                if art.get("filename") and row.get("role") == "variant":
                    pub_art["variant_url"] = f"{base_url}/variant/{row['key']}"
                    pub_art["download_url"] = f"{base_url}/variant/{row['key']}?download=1"
                pub_row["artifact"] = pub_art
            public_rows.append(pub_row)

        return {
            **data,
            "record_id": record_id,
            "run_id": record_id,
            "folder_path": str(record_dir),
            "original_info": orig_info,
            "rows": public_rows,
            "download_all_url": f"{base_url}/download.zip",
            "reveal_url": f"{base_url}/reveal",
            "delete_url": base_url,
            "download_reminder": DOWNLOAD_PRIVACY_REMINDER,
        }

    @app.get("/api/fingerprint/self-test/settings")
    def fp_self_test_get_settings():
        with state.lock:
            settings = state.self_test_store.get_settings()
        return JSONResponse(settings, headers={"Cache-Control": "no-store"})

    @app.post("/api/fingerprint/self-test/settings")
    def fp_self_test_set_settings(req: SelfTestSettingsRequest):
        try:
            with state.lock:
                settings = state.self_test_store.set_records_dir(
                    req.records_dir, reset_default=bool(req.reset_default)
                )
                records = state.self_test_store.list_records()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"無法使用該資料夾路徑：{exc}")
        return JSONResponse(
            {**settings, "records": records},
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/fingerprint/self-test/records")
    def fp_self_test_list_records():
        with state.lock:
            records = state.self_test_store.list_records()
            settings = state.self_test_store.get_settings()
        return JSONResponse(
            {
                "records": records,
                "settings": settings,
                "download_reminder": DOWNLOAD_PRIVACY_REMINDER,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/fingerprint/self-test/records/{record_id}")
    def fp_self_test_get_record(record_id: str):
        with state.lock:
            loaded = state.self_test_store.load_record(record_id)
            settings = state.self_test_store.get_settings()
        if loaded is None:
            raise HTTPException(status_code=404, detail="找不到這筆測試紀錄。")
        record_dir, data = loaded
        payload = _public_self_test_record(record_dir, data)
        payload["settings"] = settings
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/fingerprint/self-test/progress")
    async def fp_self_test_progress():
        return JSONResponse(state.self_test_progress.snapshot(), headers={"Cache-Control": "no-store"})

    @app.post("/api/fingerprint/self-test")
    def fp_self_test(
        source: UploadFile = File(...),
        unrelated_photo: UploadFile | None = File(None),
        allow_small_rotation: bool = Form(DEFAULT_ALLOW_SMALL_ROTATION),
        max_rotation_angle: int = Form(DEFAULT_MAX_ROTATION_ANGLE),
        enable_stage2_orb: bool = Form(DEFAULT_ENABLE_STAGE2_ORB),
    ):
        source_ext = Path(source.filename or "").suffix.lower()
        if source_ext not in (FP_IMAGE_EXTS | FP_VIDEO_EXTS):
            raise HTTPException(status_code=400, detail="請選擇一張支援的照片或一部短片。")
        control_input = nullcontext(None)
        photo_ext: str | None = None
        if unrelated_photo is not None:
            photo_ext = Path(unrelated_photo.filename or "").suffix.lower()
            if photo_ext not in FP_IMAGE_EXTS:
                raise HTTPException(status_code=400, detail="請選一張格式支援的無關照片來做對照。")
            control_input = _self_test_input(unrelated_photo, state.fp_tmp_dir, photo_ext, ROLE_CONTROL)

        max_rotation_angle = clamp_max_rotation_angle(max_rotation_angle)
        try:
            with (
                _self_test_input(source, state.fp_tmp_dir, source_ext, ROLE_SOURCE) as source_path,
                control_input as photo_path,
            ):
                with state.lock:
                    state.self_test_progress.start()
                    try:
                        record_dir, result = state.self_test_store.create_record(
                            source=source_path,
                            source_ext=source_ext,
                            unrelated_photo=photo_path,
                            unrelated_ext=photo_ext,
                            tmp_dir=state.fp_tmp_dir,
                            allow_small_rotation=bool(allow_small_rotation),
                            max_rotation_angle=max_rotation_angle,
                            enable_stage2_orb=bool(enable_stage2_orb),
                            progress_cb=state.self_test_progress.update,
                        )
                    finally:
                        state.self_test_progress.finish()
                    records = state.self_test_store.list_records()
                    settings = state.self_test_store.get_settings()
        except SelfTestError as exc:
            _log_self_test_failure(exc)
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            _log_self_test_failure(exc)
            raise HTTPException(status_code=400, detail=str(SelfTestError(None, describe_failure(exc))))

        payload = _public_self_test_record(record_dir, result)
        payload["records"] = records
        payload["settings"] = settings
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/fingerprint/self-test/records/{record_id}/variant/{key}")
    def fp_self_test_variant(record_id: str, key: str, download: int = Query(0)):
        with state.lock:
            resolved = state.self_test_store.resolve_variant_file(record_id, key)
        if resolved is None:
            raise HTTPException(status_code=404, detail="找不到指定的變形檔案，該測試紀錄可能已刪除。")
        path, filename, mime_type = resolved
        headers = {"Cache-Control": "no-store"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return FileResponse(path, media_type=mime_type, headers=headers)

    @app.get("/api/fingerprint/self-test/records/{record_id}/preview/{filename}")
    def fp_self_test_preview(record_id: str, filename: str):
        with state.lock:
            resolved = state.self_test_store.resolve_preview_file(record_id, filename)
        if resolved is None:
            raise HTTPException(status_code=404, detail="找不到指定的預覽圖，該測試紀錄可能已刪除。")
        path, mime_type = resolved
        return FileResponse(path, media_type=mime_type, headers={"Cache-Control": "no-store"})

    @app.get("/api/fingerprint/self-test/records/{record_id}/download.zip")
    def fp_self_test_download_zip(record_id: str):
        with state.lock:
            packed = state.self_test_store.build_record_zip_bytes(record_id)
        if packed is None:
            raise HTTPException(status_code=404, detail="找不到這筆測試紀錄。")
        media_tag, zip_bytes = packed
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="fingerprint_selftest_{media_tag}_{record_id}.zip"',
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/fingerprint/self-test/records/{record_id}/reveal")
    def fp_self_test_reveal(record_id: str):
        with state.lock:
            loaded = state.self_test_store.load_record(record_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="找不到這筆測試紀錄。")
        record_dir, _ = loaded
        opened = False
        try:
            if sys.platform == "win32":
                os.startfile(str(record_dir))
                opened = True
            elif shutil.which("open"):
                subprocess.Popen(["open", str(record_dir)])
                opened = True
        except OSError:
            opened = False
        return JSONResponse(
            {"revealed": opened, "folder_path": str(record_dir)},
            headers={"Cache-Control": "no-store"},
        )

    @app.delete("/api/fingerprint/self-test/records/{record_id}")
    def fp_self_test_delete_record(record_id: str):
        with state.lock:
            deleted = state.self_test_store.delete_record(record_id)
            if not deleted:
                raise HTTPException(status_code=404, detail="找不到這筆測試紀錄。")
            records = state.self_test_store.list_records()
        return JSONResponse(
            {"deleted": True, "record_id": record_id, "records": records},
            headers={"Cache-Control": "no-store"},
        )

    @app.delete("/api/fingerprint/self-test/records")
    def fp_self_test_delete_all_records():
        with state.lock:
            count = state.self_test_store.delete_all_records()
            records = state.self_test_store.list_records()
        return JSONResponse(
            {"deleted_count": count, "records": records},
            headers={"Cache-Control": "no-store"},
        )

    # ---------------- 離線申訴包 API（不連網存取目標網頁、不用 LLM／第三方 API） ----------------

    def _current_face_job_locked() -> dict[str, Any] | None:
        if not state.current_job_id:
            return None
        job = state.jobs.get(state.current_job_id)
        if job is None:
            return None
        snapshot = dict(job)
        if job.get("result") is not None:
            snapshot["result"] = dict(job["result"])
        return snapshot

    @app.get("/api/complaint/summary")
    def complaint_summary():
        with state.lock:
            fp_count = len(state.fp_entries)
            fp_total_hashes = sum(int(e["fingerprint_count"]) for e in state.fp_entries)
            hide = state.fp_hide_filenames
            fp_match_sum = extract_safe_fp_match_summary(state.last_fp_match, hide_filenames=hide)
            face_sum = extract_safe_face_match_summary(_current_face_job_locked(), hide_filenames=hide)
        return JSONResponse(
            {
                "fingerprint_entry_count": fp_count,
                "fingerprint_total_hashes": fp_total_hashes,
                "fingerprint_match_hit_count": fp_match_sum["hit_count"] if fp_match_sum else 0,
                "face_match": face_sum,
                "default_hide_filenames": hide,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/complaint/dns-check")
    def complaint_dns_check(req: ComplaintDnsRequest):
        urls = parse_urls(req.urls)
        results = []
        seen_hosts: set[str] = set()
        for item in urls:
            host = item.get("hostname") or ""
            if host and host not in seen_hosts:
                seen_hosts.add(host)
                results.append(lookup_domain_dns_cdn(host))
        if not results:
            raise HTTPException(status_code=400, detail="請至少填一個完整的涉案網址，例如 https://example.com/page。")
        return JSONResponse({"results": results}, headers={"Cache-Control": "no-store"})

    @app.post("/api/complaint/preview")
    def complaint_preview(req: ComplaintPackRequest):
        with state.lock:
            entries_copy = list(state.fp_entries)
            last_match = state.last_fp_match
            face_job = _current_face_job_locked()
        pack = build_complaint_pack_data(
            raw_urls=req.urls,
            site_name=req.site_name,
            discovered_at=req.discovered_at,
            content_type=req.content_type,
            uploader_account=req.uploader_account,
            notes=req.notes,
            hide_filenames=req.hide_filenames,
            include_fingerprints=req.include_fingerprints,
            include_face_match=req.include_face_match,
            run_dns_lookup=req.run_dns_lookup,
            fp_entries=entries_copy,
            last_fp_match=last_match,
            current_face_job=face_job,
        )
        return JSONResponse(pack, headers={"Cache-Control": "no-store"})

    @app.post("/api/complaint/export")
    def complaint_export(req: ComplaintPackRequest):
        with state.lock:
            entries_copy = list(state.fp_entries)
            last_match = state.last_fp_match
            face_job = _current_face_job_locked()
        pack = build_complaint_pack_data(
            raw_urls=req.urls,
            site_name=req.site_name,
            discovered_at=req.discovered_at,
            content_type=req.content_type,
            uploader_account=req.uploader_account,
            notes=req.notes,
            hide_filenames=req.hide_filenames,
            include_fingerprints=req.include_fingerprints,
            include_face_match=req.include_face_match,
            run_dns_lookup=req.run_dns_lookup,
            fp_entries=entries_copy,
            last_fp_match=last_match,
            current_face_job=face_job,
        )
        zip_bytes = build_complaint_pack_zip_bytes(pack)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="offline_complaint_pack_{stamp}.zip"',
                "Cache-Control": "no-store",
            },
        )

    return app


def _pick_free_port(preferred: int = 8765, span: int = 35) -> int:
    for port in range(preferred, preferred + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # Windows 的 SO_REUSEADDR 會讓已被占用的連接埠也綁得上，只在其他系統設定
            if sys.platform != "win32":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"找不到可用的本機連接埠（{preferred}–{preferred + span - 1}）")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="啟動人臉比對本機網頁（僅綁定 127.0.0.1）")
    ap.add_argument("--port", type=int, default=8765, help="本機連接埠（預設 8765，若被佔用自動順延）")
    ap.add_argument("--photos-dir", type=Path, default=None, help="啟動時載入的參考照片資料夾（唯讀；沒指定就不載入任何照片）")
    ap.add_argument("--model-root", type=Path, default=None, help="InsightFace 模型根目錄")
    ap.add_argument("--self-test-dir", type=Path, default=None, help="自我測試紀錄保存資料夾（預設 ~/性影像追蹤_自我測試紀錄）")
    ap.add_argument("--cpu-only", action="store_true", help="強制僅使用 CPU 推論")
    ap.add_argument("--open-browser", action="store_true", help="啟動後自動開啟預設瀏覽器")
    return ap.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    port = _pick_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print("=" * 60, flush=True)
    print("人臉比對（本機研究工具｜溫和支持款）", flush=True)
    print(f"本機網址：{url}", flush=True)
    print("隱私提醒：僅綁定 127.0.0.1，所有影片與影格只存於系統暫存區，關閉即刪。", flush=True)
    print("停止方式：在此視窗按 Ctrl + C 即可安全結束並清除暫存。", flush=True)
    print("=" * 60, flush=True)

    if args.open_browser:
        def _open() -> None:
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    app = create_app(
        photos_dir=args.photos_dir,
        model_root=args.model_root,
        prefer_coreml=not args.cpu_only,
        self_test_dir=args.self_test_dir,
    )
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
