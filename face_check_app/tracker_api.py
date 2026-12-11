"""把下架追蹤簿接到僅限本機的網頁介面。"""

from __future__ import annotations

import json
import secrets
import subprocess
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

from cryptography.fernet import Fernet
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field, SecretStr

import tracker
from complaint_pack import build_complaint_pack_data
from fingerprint import IMAGE_EXTS, VIDEO_EXTS


SESSION_SECONDS = 15 * 60


class PasswordRequest(BaseModel):
    password: SecretStr = Field(min_length=1, max_length=256)


class ComplaintImportRequest(BaseModel):
    urls: str = Field("", max_length=4000)
    site_name: str = Field("", max_length=160)
    discovered_at: str = Field("", max_length=120)
    content_type: str = Field("ncii_adult", max_length=40)
    notes: str = Field("", max_length=2000)
    include_fingerprints: bool = True


class CaseRequest(BaseModel):
    url: str = Field(max_length=4000)
    site_name: str = Field("", max_length=160)
    discovered_at: str = Field("", max_length=60)
    content_type: Literal["ncii_adult", "deepfake_adult", "minor_suspected"] = "ncii_adult"
    notes: str = Field("", max_length=2000)
    related_case_id: str | None = Field(None, max_length=32)
    fingerprint_ids: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(default_factory=list)


class StatusRequest(BaseModel):
    status: str = Field(max_length=24)
    notes: str = Field("", max_length=2000)


class ReportRequest(BaseModel):
    recipient: str = Field(max_length=24)
    reported_at: str = Field(max_length=60)
    received_at: str = Field("", max_length=60)
    notes: str = Field("", max_length=2000)


def create_tracker_router(store, state, temporary_input):
    router = APIRouter(prefix="/api/tracker")
    sessions: dict[str, tuple[float, Fernet]] = {}
    lock = threading.Lock()

    def prune_sessions(now: float) -> None:
        for token, (expires, _) in list(sessions.items()):
            if expires <= now:
                del sessions[token]

    def new_session(key: Fernet) -> dict:
        token = secrets.token_urlsafe(32)
        with lock:
            now = time.monotonic()
            prune_sessions(now)
            sessions[token] = (now + SESSION_SECONDS, key)
        return {"token": token, "expires_in": SESSION_SECONDS}

    def require_key(authorization: str = Header("")) -> Fernet:
        token = authorization.removeprefix("Bearer ")
        with lock:
            now = time.monotonic()
            prune_sessions(now)
            entry = sessions.get(token)
            if entry is None:
                raise tracker.TrackerLocked("追蹤簿已鎖定，請重新解鎖。")
            key = entry[1]
            sessions[token] = (now + SESSION_SECONDS, key)
        return key

    @router.get("/setup")
    def setup_info():
        return {
            "exists": store.path.exists(), "password_min": tracker.PASSWORD_MIN,
            "statuses": tracker.STATUSES, "recipients": tracker.RECIPIENTS,
            "deadline_labels": tracker.DEADLINE_LABELS,
        }

    @router.post("/setup")
    def setup(req: PasswordRequest):
        return new_session(store.initialize(req.password.get_secret_value()))

    @router.post("/unlock")
    def unlock(req: PasswordRequest):
        return new_session(store.unlock(req.password.get_secret_value()))

    @router.post("/lock")
    def lock_session(authorization: str = Header("")):
        with lock:
            sessions.pop(authorization.removeprefix("Bearer "), None)
        return {"locked": True}

    @router.get("/cases")
    def cases(key: Fernet = Depends(require_key)):
        with store.transaction(key) as book:
            return {"cases": tracker.public_cases(book)}

    @router.post("/cases")
    def create_case(req: CaseRequest, key: Fernet = Depends(require_key)):
        values = req.model_dump()
        if not req.related_case_id:
            values.pop("fingerprint_ids")
        with store.transaction(key, write=True) as book:
            case = tracker.new_case(book["cases"], **values)
            return {"id": case["id"]}

    @router.post("/cases/{case_id}/status")
    def status(case_id: str, req: StatusRequest, key: Fernet = Depends(require_key)):
        with store.transaction(key, write=True) as book:
            tracker.set_status(tracker.get_case(book["cases"], case_id), req.status, req.notes)
        return {"saved": True}

    @router.post("/cases/{case_id}/reports")
    def report(case_id: str, req: ReportRequest, key: Fernet = Depends(require_key)):
        with store.transaction(key, write=True) as book:
            tracker.add_report(tracker.get_case(book["cases"], case_id), **req.model_dump())
        return {"saved": True}

    @router.get("/cases/{case_id}/reports/{report_id}/draft")
    def draft(case_id: str, report_id: str, key: Fernet = Depends(require_key)):
        with store.transaction(key) as book:
            return {"draft": tracker.overdue_draft(tracker.get_case(book["cases"], case_id), report_id)}

    @router.post("/import")
    def import_file(file: UploadFile = File(...), key: Fernet = Depends(require_key)):
        with file.file:
            pack = tracker.read_complaint_pack(file.file.read(tracker.MAX_IMPORT_BYTES + 1))
        with store.transaction(key, write=True) as book:
            return tracker.import_complaint(book, pack)

    @router.post("/import-current")
    def import_current(req: ComplaintImportRequest, key: Fernet = Depends(require_key)):
        with state.lock:
            entries = list(state.fp_entries) if req.include_fingerprints else []
        try:
            pack = build_complaint_pack_data(
                raw_urls=req.urls, site_name=req.site_name, discovered_at=req.discovered_at,
                content_type=req.content_type, notes=req.notes, include_fingerprints=False, include_face_match=False,
            )
        except ValueError:
            raise tracker.TrackerError("請確認申訴包填入的網址格式。") from None
        with store.transaction(key, write=True) as book:
            return tracker.import_complaint(book, pack, local_entries=entries)

    @router.post("/match")
    def match(file: UploadFile = File(...), key: Fernet = Depends(require_key)):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in IMAGE_EXTS | VIDEO_EXTS:
            raise tracker.TrackerError("請選擇支援的照片或影片。")
        with store.transaction(key) as snapshot:
            pass
        try:
            with temporary_input(file, state.fp_tmp_dir, ext) as path:
                return tracker.match_reupload(snapshot, path, state.fp_tmp_dir)
        except tracker.TrackerError:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, Image.DecompressionBombError):
            raise HTTPException(400, "無法讀取影像，請確認檔案可正常開啟。") from None

    @router.get("/export/{format}")
    def export(format: Literal["json", "html"], key: Fernet = Depends(require_key)):
        with store.transaction(key) as book:
            if format == "json":
                output = json.dumps(tracker.export_tracker_json(book), ensure_ascii=False, indent=2)
                media = "application/json"
            else:
                output = tracker.timeline_html(book)
                media = "text/html"
        return Response(
            output, media_type=media,
            headers={"Content-Disposition": f'attachment; filename="takedown_tracker.{format}"'},
        )

    return router
