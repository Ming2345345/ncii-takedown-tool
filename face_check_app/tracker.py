"""本機下架追蹤簿的案件、期限與加密存檔。"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import ipaddress
import json
import os
import re
import tempfile
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from complaint_pack import CONTENT_TYPE_LABELS
from fingerprint import (
    export_fingerprints_json,
    match_suspicious_file,
    parse_imported_fingerprints_json,
    sanitize_entry_for_export,
)


if os.name == "nt":
    _DATA_HOME = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
else:
    _DATA_HOME = Path.home() / "Library" / "Application Support"
DEFAULT_PATH = _DATA_HOME / "Face Check App" / "tracker.enc"
FILE_MAGIC = b"face-check-tracker/1\n"
SCHEMA = "local-takedown-tracker/1.0"
MAX_IMPORT_BYTES = 16 * 1024 * 1024
PASSWORD_MIN = 12
TAIPEI = ZoneInfo("Asia/Taipei")
RECIPIENTS = {
    "siarc": "衛福部性影像處理中心",
    "iwin": "iWIN",
    "tida": "TAKE IT DOWN 平台通知",
    "stopncii": "StopNCII",
    "other": "其他",
}
STATUSES = {
    "pending": "待通報",
    "reported": "已通報",
    "deindexed": "搜尋引擎已移除索引",
    "restricted": "來源已限制瀏覽",
    "removed": "來源已下架",
    "rejected": "被拒",
    "no_response": "無回應",
}
DEADLINE_LABELS = {
    "tida": "TAKE IT DOWN Act · 48 小時",
    "child": "兒少性剝削防制條例第 8 條 · 24 小時",
}


class TrackerError(ValueError):
    """可顯示於操作介面的追蹤簿錯誤。"""


class TrackerLocked(TrackerError):
    """無法以目前的密碼或工作階段開啟。"""


class TrackerConflict(TrackerError):
    """網址已存在或追蹤簿已建立。"""


def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def parse_time(value: str, label: str, *, allow_local: bool = False) -> datetime:
    try:
        value = value.strip().removesuffix("（本機時間）")
        result = datetime.fromisoformat(value)
        if result.tzinfo is None:
            if not allow_local or len(value) < 16:
                raise ValueError
            result = result.astimezone()
        return result.astimezone(timezone.utc).replace(microsecond=0)
    except (AttributeError, ValueError, OverflowError):
        raise TrackerError(f"{label}格式無效，請填入日期與時間。") from None


def _text(value: str, maximum: int) -> str:
    if not isinstance(value, str) or len(value) > maximum:
        raise TrackerError(f"文字欄位請使用 {maximum} 字以內的文字。")
    # 拒絕資料網址與二進位控制字元，避免把附件貼進欄位。
    if re.search(r"data:(?:image|video)/|[\x00-\x08\x0b\x0c\x0e-\x1f]", value, re.I):
        raise TrackerError("文字欄位請勿附加影像或影片資料。")
    return value.strip()


def _record_url(raw_url: str) -> tuple[str, str]:
    url = _text(raw_url, 4000)
    if not url or any(char.isspace() or char == "\\" for char in url):
        raise TrackerError("請輸入一個有效的 HTTP 或 HTTPS 網址。")
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
            raise ValueError
        host = parts.hostname.rstrip(".")
        if ":" in host:
            host = str(ipaddress.IPv6Address(host))
            netloc = f"[{host}]"
        else:
            host = host.encode("idna").decode("ascii").lower()
            labels = host.split(".")
            if len(labels) < 2 or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels):
                raise ValueError
            netloc = host
        port = parts.port
        if port is not None and (parts.scheme, port) not in {("http", 80), ("https", 443)}:
            netloc = f"{netloc}:{port}"
        return urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, parts.fragment)), host
    except (ValueError, UnicodeError):
        raise TrackerError("請輸入一個有效的 HTTP 或 HTTPS 網址。") from None


def new_case(
    cases: list[dict],
    *,
    url: str,
    site_name: str = "",
    discovered_at: str = "",
    content_type: str = "ncii_adult",
    notes: str = "",
    related_case_id: str | None = None,
    fingerprint_ids: list[str] | None = None,
    now: datetime | None = None,
) -> dict:
    now = now or now_utc()
    normalized, host = _record_url(url)
    content_type = _text(content_type, 40)
    if any(case["url"] == normalized for case in cases):
        raise TrackerConflict("這個網址已有案件紀錄。")
    case = {
        "id": uuid.uuid4().hex,
        "url": normalized,
        "hostname": host,
        "site_name": _text(site_name, 160) or host,
        "discovered_at": parse_time(discovered_at, "發現時間").isoformat() if discovered_at else now.isoformat(),
        "content_type": content_type if content_type in CONTENT_TYPE_LABELS else "ncii_adult",
        "notes": _text(notes, 2000),
        "status": "pending",
        "deindexed_at": None,
        "restricted_at": None,
        "removed_at": None,
        "reports": [],
        "history": [{"status": "pending", "at": now.isoformat(), "notes": ""}],
        "related_case_id": None,
        "fingerprint_ids": list(fingerprint_ids or []),
    }
    if related_case_id:
        parent = get_case(cases, related_case_id)
        if not parent["reports"] or not case["fingerprint_ids"] or not set(case["fingerprint_ids"]) <= set(parent["fingerprint_ids"]):
            raise TrackerError("請先選擇已通報且指紋比對命中的原案件。")
        case["related_case_id"] = parent["id"]
        case["content_type"] = parent["content_type"]
    cases.append(case)
    return case


def get_case(cases: list[dict], case_id: str) -> dict:
    case = next((case for case in cases if case["id"] == case_id), None)
    if case is None:
        raise TrackerError("找不到這筆案件。")
    return case


def set_status(case: dict, status: str, notes: str = "", *, now: datetime | None = None) -> None:
    notes = _text(notes, 2000)
    if status not in STATUSES or status == "pending":
        raise TrackerError("請選擇有效的案件狀態。")
    if status in {"reported", "rejected", "no_response"} and not case["reports"]:
        raise TrackerError("請先新增通報紀錄。")
    if status == case["status"] and not notes:
        return
    at = (now or now_utc()).isoformat()
    case["status"] = status
    if status in {"deindexed", "restricted", "removed"} and case[f"{status}_at"] is None:
        case[f"{status}_at"] = at
    case["history"].append({"status": status, "at": at, "notes": notes})


def add_report(
    case: dict, recipient: str, reported_at: str, received_at: str = "",
    notes: str = "", *, now: datetime | None = None,
) -> dict:
    now = now or now_utc()
    if recipient not in RECIPIENTS:
        raise TrackerError("請選擇通報對象。")
    sent = parse_time(reported_at, "通報時間")
    received = parse_time(received_at, "平台收到通知時間") if received_at else None
    if sent > now or (received is not None and not sent <= received <= now):
        raise TrackerError("通報時間須早於現在，平台收到通知時間須介於兩者之間。")
    notes = _text(notes, 2000)
    report = next((r for r in case["reports"] if r["recipient"] == recipient and r["reported_at"] == sent.isoformat()), None)
    if report is None:
        report = {
            "id": uuid.uuid4().hex,
            "recipient": recipient,
            "reported_at": sent.isoformat(),
            "received_at": None,
            "notes": notes,
        }
        case["reports"].append(report)
        case["status"] = "reported"
        case["history"].append({"status": "reported", "at": now.isoformat(), "notes": notes, "report_id": report["id"]})
    if received and report["received_at"] != received.isoformat():
        report["received_at"] = received.isoformat()
        case["history"].append({"kind": "receipt", "at": now.isoformat(), "received_at": report["received_at"], "report_id": report["id"], "notes": ""})
    return report


def deadlines(case: dict, *, now: datetime | None = None) -> list[dict]:
    now = now or now_utc()
    result = []
    for report in case["reports"]:
        recipient = report["recipient"]
        received = report["received_at"]
        if recipient == "tida":
            rule, hours = "tida", 48
            start = received or report["reported_at"]
            resolved = case["removed_at"]
        elif case["content_type"] == "minor_suspected" and received and recipient in {"siarc", "iwin", "other"}:
            rule, hours = "child", 24
            start = received
            resolved = case["restricted_at"] or case["removed_at"]
        else:
            continue
        due = datetime.fromisoformat(start) + timedelta(hours=hours)
        result.append({
            "report_id": report["id"],
            "rule": rule,
            "due_at": due.isoformat(),
            "estimated": not received,
            "resolved": bool(resolved),
            "overdue": not resolved and now >= due,
        })
    return result


def _local_time(value: str) -> str:
    return datetime.fromisoformat(value).astimezone(TAIPEI).strftime("%Y-%m-%d %H:%M:%S") + "（台灣時間）"


def overdue_draft(case: dict, report_id: str, *, now: datetime | None = None) -> str:
    deadline = next((item for item in deadlines(case, now=now) if item["report_id"] == report_id and item["overdue"]), None)
    if deadline is None:
        raise TrackerError("這筆通知目前沒有適用的逾期追蹤提醒。")
    report = next(item for item in case["reports"] if item["id"] == report_id)
    policy = DEADLINE_LABELS[deadline["rule"]]
    if deadline["rule"] == "tida":
        request = "請確認原通知的收件及受理時間，並告知移除進度及已知相同副本的處理結果。"
        english = (
            "\nSubject: Follow-up on a pending TAKE IT DOWN Act removal request\n"
            f"URL: {case['url']}\nSubmitted (ISO 8601): {report['reported_at']}\n"
            "Please confirm receipt of the original request and provide an update on removal "
            "and known identical copies.\nOriginal reference: [enter if available]\nSignature: [enter]\n"
        )
    else:
        request = "請協助查詢業者限制瀏覽或移除的進度，並告知後續處理方式。"
        english = ""
    estimate = "（依送出時間估算，請核對平台收件時間）" if deadline["estimated"] else ""
    received_at = _local_time(report["received_at"]) if report["received_at"] else "待確認"
    return (
        "草稿，送出前請確認（DRAFT — PLEASE REVIEW BEFORE SENDING）\n\n"
        "主旨：逾期未處理｜原通報案件進度查詢\n\n"
        f"{RECIPIENTS[report['recipient']]}承辦人您好：\n"
        f"我於 {_local_time(report['reported_at'])} 送出原通報。\n"
        f"平台／網域：{case['site_name']}（{case['hostname']}）\n網址：{case['url']}\n"
        f"平台收到通知時間：{received_at}\n追蹤依據：{policy}\n"
        f"追蹤期限：{_local_time(deadline['due_at'])}{estimate}\n"
        f"目前紀錄：{STATUSES[case['status']]}。{request}\n\n"
        "原通報編號：[如有請填寫]\n可聯絡方式與簽名：[送出前請填寫]\n"
        + english
    )


def read_complaint_pack(data: bytes) -> dict:
    if not data or len(data) > MAX_IMPORT_BYTES:
        raise TrackerError("申訴包檔案須小於或等於 16 MB。")
    try:
        stream = io.BytesIO(data)
        if zipfile.is_zipfile(stream):
            with zipfile.ZipFile(stream) as archive:
                entries = [info for info in archive.infolist() if info.filename == "complaint_pack.json"]
                if len(entries) != 1 or entries[0].file_size > MAX_IMPORT_BYTES:
                    raise ValueError
                with archive.open(entries[0]) as member:
                    data = member.read(MAX_IMPORT_BYTES + 1)
                if len(data) > MAX_IMPORT_BYTES:
                    raise ValueError
        pack = json.loads(data)
    except (ValueError, RuntimeError, OSError, zipfile.BadZipFile, NotImplementedError, RecursionError):
        raise TrackerError("請選擇本工具匯出的申訴包 ZIP 或 complaint_pack.json。") from None
    if not isinstance(pack, dict) or pack.get("schema_version") != "offline-complaint-pack/1.0":
        raise TrackerError("無法辨識申訴包版本，請選擇本工具匯出的申訴包。")
    return pack


def _without_local_features(item: dict) -> dict:
    cleaned = {key: value for key, value in item.items() if key != "local_features"}
    if cleaned.get("media_type") != "video" or "frames" not in cleaned:
        return cleaned
    return {**cleaned, "frames": [
        {key: value for key, value in frame.items() if key != "local_features"} for frame in cleaned["frames"]
    ]}


def _fingerprint_id(item: dict) -> str:
    return hashlib.sha256(json.dumps(_without_local_features(item), sort_keys=True).encode()).hexdigest()


def _safe_fingerprints(payload: dict | None, stored: dict[str, dict]) -> dict[str, dict]:
    if payload is None:
        return {}
    try:
        parsed = parse_imported_fingerprints_json(payload)
    except (AttributeError, TypeError, ValueError, OverflowError):
        raise TrackerError("申訴包的 PDQ／vPDQ 指紋格式無效。") from None
    # 以可分享雜湊辨識同一指紋，並保留舊版案件引用的識別碼。
    existing_ids = {_fingerprint_id(item): key for key, item in stored.items()}
    output = {}
    for index, entry in enumerate(parsed):
        # 照片第二關 ORB 特徵只留本機記憶體／個人備份，不寫入下架追蹤簿；影片偏移裁切沿用既有設計。
        include_video_local = entry.get("media_type") == "video"
        item = sanitize_entry_for_export(entry, index, include_local_features=include_video_local)
        item.pop("id")
        item.pop("label")
        item.pop("local_features", None)
        # 區塊名稱僅保留比對所需的固定名稱，排除匯入的任意文字。
        for region in item.get("regions", []):
            name = region["name"]
            if not re.fullmatch(r"full_(?:orig|deborder)|center_\d{2,3}|g[23]_[0-2]{2}", name):
                region["name"] = region["kind"]
        public_id = _fingerprint_id(item)
        key = existing_ids.get(public_id, public_id)
        previous = output.get(key) or stored.get(key)
        if previous and "frames" in item:
            for frame, stored_frame in zip(item["frames"], previous["frames"], strict=True):
                if "local_features" in stored_frame:
                    frame.setdefault("local_features", stored_frame["local_features"])
        output[key] = item
    return output


def import_complaint(book: dict, pack: dict, *, local_entries: list[dict] | None = None) -> dict:
    incident = pack.get("incident")
    if not isinstance(incident, dict) or not isinstance(incident.get("urls"), list):
        raise TrackerError("申訴包缺少涉案網址。")
    payload = (export_fingerprints_json(local_entries, include_local_features=True)
               if local_entries else pack.get("fingerprints"))
    stored = book["fingerprints"]
    fingerprints = _safe_fingerprints(payload, stored)
    enriched = {key for key, item in fingerprints.items() if key in stored and item != stored[key]}
    raw_time = _text(incident.get("discovered_at") or "", 120)
    discovered = ""
    if raw_time:
        try:
            discovered = parse_time(raw_time, "申訴包發現時間", allow_local=True).isoformat()
        except TrackerError:
            # 舊版申訴包允許填入無法轉成時間戳記的自由文字。
            pass
    case_by_url = {case["url"]: case for case in book["cases"]}
    counts = {"created": 0, "updated": 0, "skipped": 0, "invalid": 0}
    for item in incident["urls"]:
        try:
            url, _ = _record_url(item.get("url") if isinstance(item, dict) else "")
        except TrackerError:
            counts["invalid"] += 1
            continue
        if url in case_by_url:
            case = case_by_url[url]
            additions = sorted(fingerprints.keys() - set(case["fingerprint_ids"]))
            case["fingerprint_ids"].extend(additions)
            counts["updated" if additions or enriched.intersection(case["fingerprint_ids"]) else "skipped"] += 1
        else:
            case = new_case(
                book["cases"], url=url, site_name=incident.get("site_name") or "",
                discovered_at=discovered, content_type=incident.get("content_type") or "ncii_adult",
                notes=incident.get("notes") or "", fingerprint_ids=list(fingerprints),
            )
            if raw_time and not discovered:
                case["discovered_at"] = None
                case["discovered_at_text"] = raw_time
            case_by_url[url] = case
            counts["created"] += 1
    if not counts["created"] and not counts["updated"] and not counts["skipped"]:
        raise TrackerError("申訴包中沒有可匯入的 HTTP 或 HTTPS 網址。")
    stored.update(fingerprints)
    return counts


def match_reupload(book: dict, path: Path, tmp_dir: Path) -> dict:
    reported = [case for case in book["cases"] if case["reports"] and case["fingerprint_ids"]]
    keys = list(dict.fromkeys(key for case in reported for key in case["fingerprint_ids"]))
    if not keys:
        raise TrackerError("請先匯入含指紋的申訴包，並替至少一筆案件新增通報紀錄。")
    # 比對函式的預設門檻與指紋自我測試共用同一組常數。
    entries = parse_imported_fingerprints_json({"items": [book["fingerprints"][key] for key in keys]})
    for key, entry in zip(keys, entries, strict=True):
        entry["id"] = key
    result = match_suspicious_file(path, "", entries, tmp_dir=tmp_dir)
    scores = {row["entry_id"]: row for row in result["comparisons"] if row["matched"]}
    hits = []
    for case in reported:
        matched = [key for key in case["fingerprint_ids"] if key in scores]
        if matched:
            best = min((scores[key] for key in matched), key=lambda row: ("distance_bits" in row, row["min_distance"]))
            hits.append({
                "case_id": case["id"], "url": case["url"], "site_name": case["site_name"],
                "fingerprint_ids": matched, "distance": best["min_distance"],
                **({"distance_bits": best["distance_bits"]} if "distance_bits" in best else {}),
            })
    return {"hits": sorted(hits, key=lambda hit: ("distance_bits" in hit, hit["distance"])),
            "checked_entries": len(keys)}


def public_cases(book: dict) -> list[dict]:
    return [
        {
            **case, "deadlines": deadlines(case), "fingerprint_count": len(case["fingerprint_ids"]),
            "fingerprint_algorithms": sorted({book["fingerprints"][key]["algorithm"] for key in case["fingerprint_ids"]}),
        }
        for case in reversed(book["cases"])
    ]


def export_tracker_json(book: dict) -> dict:
    """匯出可分享的追蹤紀錄，局部特徵僅保存在加密檔。"""
    return {
        **book,
        "fingerprints": {key: _without_local_features(item) for key, item in book["fingerprints"].items()},
        "exported_at": now_utc().isoformat(),
    }


def timeline_html(book: dict) -> str:
    escape = html.escape
    sections = []
    by_id = {case["id"]: case["url"] for case in book["cases"]}
    for case in public_cases(book):
        reports = {report["id"]: report for report in case["reports"]}
        events = []
        if case["discovered_at"]:
            events.append((_local_time(case["discovered_at"]), "發現網址"))
        for event in case["history"]:
            report = reports.get(event.get("report_id"))
            if event.get("kind") == "receipt":
                events.append((_local_time(event["received_at"]), f"{RECIPIENTS[report['recipient']]}｜平台收到通知"))
                continue
            if report:
                events.append((_local_time(report["reported_at"]), f"送出通報｜{RECIPIENTS[report['recipient']]}"))
            notes = f"｜{event['notes']}" if event["notes"] else ""
            event_label = "登錄通報紀錄" if report else STATUSES[event["status"]]
            events.append((_local_time(event["at"]), event_label + notes))
        for item in case["deadlines"]:
            label = DEADLINE_LABELS[item["rule"]] + ("（依送出時間估算）" if item["estimated"] else "")
            label += "｜已記錄處置" if item["resolved"] else "｜逾期" if item["overdue"] else ""
            events.append((_local_time(item["due_at"]), f"追蹤期限｜{label}"))
        timeline = "".join(f"<li><time>{escape(at)}</time> {escape(label)}</li>" for at, label in sorted(events, key=lambda event: event[0]))
        outcomes = " · ".join(STATUSES[key] for key in ("deindexed", "restricted", "removed") if case[f"{key}_at"])
        linked = by_id.get(case["related_case_id"])
        relation = f"<p>關聯原案件｜{escape(linked)}</p>" if linked else ""
        discovery = case.get("discovered_at_text")
        discovery_text = f"<p>原申訴包的發現時間｜{escape(discovery)}</p>" if discovery else ""
        algorithms = "／".join(case["fingerprint_algorithms"])
        hashes = f"{case['fingerprint_count']} 筆關聯指紋" + (f"（{algorithms}）" if algorithms else "")
        sections.append(
            f"<article><h2>{escape(case['site_name'])}</h2><p>{escape(case['url'])}</p>"
            f"<p>{STATUSES[case['status']]} · {hashes}</p>"
            + (f"<p>已記錄的處置｜{escape(outcomes)}</p>" if outcomes else "")
            + relation + discovery_text + f"<p>{escape(case['notes'])}</p><ol>{timeline}</ol></article>"
        )
    cards = "".join(sections) or "<p>目前沒有案件。</p>"
    return f"""<!doctype html>
<html lang="zh-Hant-TW"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>下架追蹤簿｜案件時間線</title>
<style>
body{{font:16px/1.6 system-ui,sans-serif;color:#19362f;background:#f5f8f5;max-width:58rem;margin:2rem auto;padding:0 1rem}}
article{{padding:1rem 1.5rem;border:1px solid #ccdbd2;border-radius:12px;background:white;margin-bottom:1rem;break-inside:avoid}}
h2{{margin:0}} p,li{{overflow-wrap:anywhere;white-space:pre-wrap}} time{{font-variant-numeric:tabular-nums;color:#48685b}}
@media print{{body{{background:white;margin:0}} article{{border-radius:0}}}}
</style></head><body><main><h1>下架追蹤簿｜案件時間線</h1>
<p>匯出時間 {_local_time(now_utc().isoformat())} · {len(sections)} 筆案件</p>
{cards}</main></body></html>"""


class TrackerStore:
    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = path

    @contextmanager
    def _lock(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(".lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "rb") as lock:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
                yield
                return
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

    @staticmethod
    def _derive(password: str, salt: bytes) -> Fernet:
        kdf = Scrypt(salt=salt, length=32, n=2**17, r=8, p=1)
        return Fernet(base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8"))))

    def _read(self) -> tuple[bytes, bytes]:
        raw = self.path.read_bytes()
        header_len = len(FILE_MAGIC) + 16
        if not raw.startswith(FILE_MAGIC) or len(raw) <= header_len:
            raise TrackerLocked("追蹤簿格式無效或檔案已損毀。")
        return raw[len(FILE_MAGIC):header_len], raw[header_len:]

    @staticmethod
    def _decrypt(key: Fernet, token: bytes) -> dict:
        try:
            return json.loads(key.decrypt(token))
        except (InvalidToken, ValueError):
            raise TrackerLocked("密碼不正確，或追蹤簿檔案已損毀。") from None

    def _write(self, key: Fernet, salt: bytes, book: dict) -> None:
        payload = json.dumps(book, ensure_ascii=False, allow_nan=False).encode("utf-8")
        encrypted = FILE_MAGIC + salt + key.encrypt(payload)
        # 暫存檔與加密檔位於同一資料夾，原子替換可避免寫到一半破壞舊檔。
        path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as target:
                path = Path(target.name)
                target.write(encrypted)
                target.flush()
                os.fsync(target.fileno())
            os.replace(path, self.path)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    def initialize(self, password: str) -> Fernet:
        if len(password) < PASSWORD_MIN:
            raise TrackerError(f"請使用至少 {PASSWORD_MIN} 個字元的密碼。")
        with self._lock():
            if self.path.exists():
                raise TrackerConflict("追蹤簿已建立，請改用解鎖。")
            salt = os.urandom(16)
            key = self._derive(password, salt)
            self._write(key, salt, {"schema_version": SCHEMA, "cases": [], "fingerprints": {}})
            return key

    def unlock(self, password: str) -> Fernet:
        with self._lock():
            if not self.path.exists():
                raise TrackerError("請先建立加密追蹤簿。")
            salt, token = self._read()
            key = self._derive(password, salt)
            self._decrypt(key, token)
            return key

    @contextmanager
    def transaction(self, key: Fernet, *, write: bool = False):
        with self._lock():
            salt, token = self._read()
            book = self._decrypt(key, token)
            yield book
            if write:
                self._write(key, salt, book)
