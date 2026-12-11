"""人臉比對詳細結果匯出：在記憶體中組成本機 ZIP（report.html、CSV、result.json）。

隱私原則：
- ZIP 不含臉部特徵向量、參考照片、原始影片；影片檔名預設不放。
- 代表畫面把沒被比中的臉打馬賽克；也可以完全不放畫面。
- 只在記憶體中組檔，不在磁碟留下副本。
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import zipfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from engine import (
    DEFAULT_MIN_SEGMENT_S,
    DEFAULT_MIN_TRACK_LEN,
    DEFAULT_SEGMENT_MERGE_GAP_S,
    MIN_OWNER_COS,
    REVIEW_THRESHOLD,
    _iou,
    compute_hit_and_review_segments,
    pixelate_boxes,
    resize_short_side,
)
from face_exclusions import bands_for_segments, classify_segments

MAX_REPORT_FRAMES = 60

SEGMENT_FIELDS = (
    "id", "start_s", "end_s", "peak_s", "level_label", "max_sim", "median_sim",
    "frame_count", "hit_frame_count", "hit_ratio", "high_frame_count", "high_ratio",
)
FRAME_FIELDS = ("t_s", "has_face", "face_count", "max_sim", "over_suspect", "over_high", "in_segment")

DISCLAIMER = "相似度不等於證據，需要人工確認。"


def _read_frames(video_path: Path, indices: set[int]) -> dict[int, np.ndarray]:
    """依序解碼取出指定影格，影格編號與比對時完全一致（不用跳轉，避免對錯畫面）。"""
    frames: dict[int, np.ndarray] = {}
    if not indices:
        return frames
    cap = cv2.VideoCapture(str(video_path))
    try:
        last = max(indices)
        idx = 0
        while idx <= last and cap.grab():
            if idx in indices:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    frames[idx] = frame
            idx += 1
    finally:
        cap.release()
    return frames


def render_evidence_frame(
    frame: np.ndarray,
    matched_boxes: list[Any],
    other_boxes: list[Any],
    detect_boxes: Callable[[np.ndarray], list[Any]] | None = None,
) -> np.ndarray:
    """沒被比中的臉打馬賽克，比中的臉畫框。"""
    hidden = list(other_boxes)
    if detect_boxes is not None:
        for box in detect_boxes(frame):
            if not any(_iou(box, m) >= 0.5 for m in matched_boxes):
                hidden.append(box)
    out = pixelate_boxes(frame, hidden)
    # 馬賽克的外圍留白不要蓋掉比中的臉；但其他臉的偵測框範圍一律維持馬賽克
    h, w = frame.shape[:2]

    def area(box: Any) -> tuple[slice, slice]:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        return slice(max(0, int(y1)), min(h, max(0, int(y2) + 1))), slice(max(0, int(x1)), min(w, max(0, int(x2) + 1)))

    keep = np.zeros((h, w), dtype=bool)
    for box in matched_boxes:
        keep[area(box)] = True
    for box in hidden:
        keep[area(box)] = False
    out[keep] = frame[keep]
    thickness = max(2, min(out.shape[:2]) // 240)
    for box in matched_boxes:
        x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (60, 200, 90), thickness)
    return out


def _segment_images(
    video_path: Path,
    tracks: list[list[dict[str, Any]]],
    segments: list[dict[str, Any]],
    suspect_thr: float,
    short_side: int,
    detect_boxes: Callable[[np.ndarray], list[Any]] | None,
    excluded_segments: list[dict[str, Any]],
) -> dict[str, str]:
    chosen = sorted(segments, key=lambda s: -s["max_sim"])[:MAX_REPORT_FRAMES]
    if not chosen:
        return {}
    frames = _read_frames(video_path, {s["peak_frame_idx"] for s in chosen})
    hit_tracks = {s["track_id"] for s in segments if s["level"] in ("high", "suspect")}
    images: dict[str, str] = {}
    for seg in chosen:
        frame = frames.get(seg["peak_frame_idx"])
        if frame is None:
            continue
        resized, _ = resize_short_side(frame, short_side)
        matched, others = [], []
        excluded_tracks = _excluded_tracks_at(excluded_segments, seg["peak_s"])
        for track_id, track in enumerate(tracks):
            for obs in track:
                if obs["frame_idx"] != seg["peak_frame_idx"]:
                    continue
                is_match = track_id not in excluded_tracks and (
                    (track_id in hit_tracks and obs["sim"] >= suspect_thr)
                    or (track_id == seg["track_id"] and seg["level"] in ("confirmed", "review"))
                )
                (matched if is_match else others).append(obs["box"])
        out = render_evidence_frame(resized, matched, others, detect_boxes)
        h, w = out.shape[:2]
        scale = min(1.0, 960 / max(h, w))
        if scale < 1.0:
            out = cv2.resize(out, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            images[seg["id"]] = base64.b64encode(buf.tobytes()).decode("ascii")
    return images


def _excluded_tracks_at(segments: list[dict[str, Any]], time_s: float) -> set[int]:
    return {s["track_id"] for s in segments if s["start_s"] <= time_s < s["end_s"]}


def _video_size(video_path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()


def _clock(sec: float) -> str:
    hours, remainder = divmod(int(sec + 0.5), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}小時{minutes}分{seconds}秒"
    if minutes:
        return f"{minutes}分{seconds}秒"
    return f"{seconds}秒"


def _chart_svg(
    curve: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    duration_s: float,
    suspect_thr: float,
    high_thr: float,
) -> str:
    width, height, left, right, top, bottom = 960, 300, 48, 16, 16, 34
    plot_w, plot_h = width - left - right, height - top - bottom
    sims = [p["sim"] for p in curve if p.get("has_face")]
    y_min = min([0.0, *sims])
    y_max = max([high_thr + 0.08, 0.40, *sims]) + 0.02
    dur = max(float(duration_s), 0.001)

    def x(t: float) -> float:
        return left + plot_w * min(max(t / dur, 0.0), 1.0)

    def y(v: float) -> float:
        return top + plot_h * (1.0 - (v - y_min) / (y_max - y_min))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="整支影片相似度隨時間的折線圖" '
        'style="width:100%;height:auto;font:12px sans-serif">'
    ]
    for seg in segments:
        color = "#9fd3bd" if seg["level"] == "high" else "#f3dca6"
        parts.append(
            f'<rect class="hit-band" x="{x(seg["start_s"]):.1f}" y="{top}" '
            f'width="{max(1.5, x(seg["end_s"]) - x(seg["start_s"])):.1f}" height="{plot_h}" fill="{color}"/>'
        )
    parts.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#999"/>')
    suspect_label_y = y(suspect_thr) + (12 if y(suspect_thr) - y(high_thr) < 14 else -4)
    for value, color, label, label_y in (
        (suspect_thr, "#a86b00", "疑似本人", suspect_label_y),
        (high_thr, "#17634d", "高度疑似", y(high_thr) - 4),
    ):
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(value):.1f}" y2="{y(value):.1f}" '
            f'stroke="{color}" stroke-dasharray="6 4"/>'
            f'<text x="{width - right - 4}" y="{label_y:.1f}" text-anchor="end" fill="{color}">'
            f"{label}門檻 {value}</text>"
        )
    for value in sorted({y_min, 0.0, y_max}):
        parts.append(f'<text x="{left - 6}" y="{y(value) + 4:.1f}" text-anchor="end">{value:.2f}</text>')
    last_second = int(dur + 0.5)
    middle_ticks = {int(dur * i / 5 + 0.5) for i in range(1, 5)} - {0, last_second}
    ticks = [0, *sorted(middle_ticks)]
    if last_second:
        ticks.append(dur)
    for t in ticks:
        anchor = "end" if t == dur else "middle"
        parts.append(f'<text x="{x(t):.1f}" y="{height - 12}" text-anchor="{anchor}">{_clock(t)}</text>')

    # 沒偵測到臉的時間點讓線斷開，不畫成 0 分
    runs: list[list[str]] = [[]]
    for point in curve:
        if point.get("has_face"):
            runs[-1].append(f'{x(point["t"]):.1f},{y(point["sim"]):.1f}')
        elif runs[-1]:
            runs.append([])
    for run in runs:
        if len(run) == 1:
            cx, cy = run[0].split(",")
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="1.6" fill="#1d3b30"/>')
        elif run:
            parts.append(f'<polyline points="{" ".join(run)}" fill="none" stroke="#1d3b30" stroke-width="1.3"/>')
    parts.append("</svg>")
    return "".join(parts)


def _report_html(data: dict[str, Any], chart: str, images: dict[str, str]) -> str:
    video, settings, refs = data["video"], data["settings"], data["reference_photos"]
    segments = data["segments"]
    used_count = html.escape(str(refs.get("used_count", 0)))

    def table(rows: list[tuple[str, Any]]) -> str:
        return "<table>" + "".join(
            f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in rows
        ) + "</table>"

    video_rows: list[tuple[str, Any]] = []
    if "filename" in video:
        video_rows.append(("影片檔名", video["filename"]))
    video_rows += [
        ("影片長度", _clock(video["duration_s"])),
        ("畫面大小", f'{video["width"]} × {video["height"]}'),
        ("檢查方式", f'平均每秒擷取 {settings["sampled_fps"]:g} 張畫面來檢查'),
        ("實際檢查的畫面數", video["sampled_frames"]),
        ("偵測到臉的次數（同一人每個畫面各算一次）", video["total_faces_detected"]),
        ("整支影片最高相似度", f'{video["max_sim_overall"]:.2f}'),
    ]
    suspect_thr, high_thr = settings["suspect_thr"], settings["high_thr"]
    ratio_pct = (Decimal(str(settings["vote_ratio"])) * 100).normalize()
    ref_rows = [
        ("提供的照片", f'{refs.get("total_count", 0)} 張'),
        ("實際用上", f'{refs.get("used_count", 0)} 張'),
        ("找不到臉或讀不了", f'{refs.get("skipped_no_face", 0)} 張'),
        ("臉不像主要的人而沒用", f'{refs.get("skipped_mismatch", 0)} 張'),
    ]

    def segment_blocks(items):
        blocks = []
        for number, seg in enumerate(items, start=1):
            rows = [
                ("起訖時間", f'{_clock(seg["start_s"])} – {_clock(seg["end_s"])}'),
                ("判定", seg["level_label"]),
                ("最像的一刻有多像", f'{seg["max_sim"]:.2f} 分（{_clock(seg["peak_s"])}）'),
                (
                    f"這張臉達到「疑似本人」門檻（{suspect_thr} 分）的畫面比例"
                    if seg["level_label"] in ("疑似本人", "高度疑似")
                    else f"這張臉達到複核下限（{REVIEW_THRESHOLD} 分）的畫面比例",
                    f'{seg["hit_ratio"] * 100:.0f}%（{seg["frame_count"]} 張中有 {seg["hit_frame_count"]} 張）',
                ),
            ]
            picture = ""
            if data["frames_included"]:
                if seg["id"] in images:
                    picture = (
                        "<details><summary>點擊查看縮圖</summary>"
                        f'<img alt="片段縮圖" src="data:image/jpeg;base64,{images[seg["id"]]}"></details>'
                    )
                else:
                    picture = "<p>這一段沒有附縮圖。</p>"
            blocks.append(f"<section><h3>片段 {number}</h3>{table(rows)}{picture}</section>")
        return "".join(blocks)

    reviews = data["review_segments"]
    blocks = segment_blocks(segments)
    if not blocks:
        blocks = "<p>在目前的門檻下沒有可列出的疑似片段。影片裡仍可能有本人。</p>"
    review_section = ""
    if suspect_thr > REVIEW_THRESHOLD:
        review_section = (
            f"<h2>待人工複核（{len(reviews)} 段）</h2>"
            f"<p>同一張臉的畫面通過 {REVIEW_THRESHOLD} 分的複核下限，還未達到疑似本人的門檻。"
            "這些片段尚未計入命中。</p>"
            + segment_blocks(reviews)
        )

    if images:
        frame_note = (
            "縮圖可能讓人不舒服。綠框標出命中或待查看的臉，程式有找到的其他臉會打馬賽克。"
            "程式可能漏掉一些臉，身體、文字和背景也會留在畫面裡。分享前請逐張檢查。"
        )
    elif data["frames_included"]:
        frame_note = "這份報告沒有附縮圖。"
    else:
        frame_note = "這份報告依你的選擇沒有放任何影片畫面，只有數字與圖表。"

    generated = datetime.fromisoformat(data["generated_at"])
    return f"""<!doctype html>
<html lang="zh-Hant-TW">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>人臉比對詳細結果</title>
<style>
body{{font-family:-apple-system,"PingFang TC",sans-serif;max-width:1000px;margin:0 auto;padding:20px 16px;color:#22332b;line-height:1.6}}
table{{border-collapse:collapse;margin:8px 0}}th,td{{border:1px solid #ccd6d0;padding:4px 10px;text-align:left;font-weight:400}}
th{{background:#eef4f0}}img{{max-width:100%;height:auto;display:block;margin-top:8px}}
.warn{{border:2px solid #a86b00;background:#fff7e6;padding:10px 14px;border-radius:8px}}
</style>
</head>
<body>
<h1>人臉比對詳細結果</h1>
<div class="warn">用 {used_count} 張參考照片比對這支影片，找到 {len(segments)} 段疑似片段。
<strong>結果不能當證據，請自己確認。</strong></div>
<p>已排除 {data["excluded_segment_count"]} 段片段。</p>
<p>這份報告含敏感資訊，請只分享給你信任的人。{frame_note}</p>
<p>產生時間（當地時間）　{generated:%Y年%m月%d日 %H時%M分%S秒}</p>
<h2>怎麼看這份報告</h2>
<p>程式從影片抽出一些畫面，把找到的臉和參考照片比對。分數越高，表示看起來越像。這個分數不是機率。</p>
<h2>影片基本資料</h2>{table(video_rows)}
<h2>怎麼判定疑似片段</h2>
<ul>
<li>「疑似本人」看同一張臉出現的畫面。至少 {ratio_pct:f}% 的畫面有 {suspect_thr} 分以上，才列出達標的時段。</li>
<li>「高度疑似」再看這個片段裡同一張臉的畫面。至少 {ratio_pct:f}% 的畫面有 {high_thr} 分以上，就標成「高度疑似」。</li>
</ul>
<h2>參考照片</h2>{table(ref_rows)}
<h2>相似度隨時間變化</h2>
<p>深色線是每個畫面中最像的那張臉的分數，線斷開表示當時沒偵測到臉。虛線是門檻。
黃色底是疑似片段，綠色底是高度疑似片段。</p>
{chart}
<h2>疑似片段（{len(segments)} 段）</h2>
{blocks}
{review_section}
</body>
</html>
"""


def _csv_bytes(fields: tuple[str, ...], rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def build_face_report_zip_bytes(
    job: dict[str, Any],
    suspect_thr: float,
    high_thr: float,
    vote_ratio: float,
    include_frames: bool = True,
    include_filename: bool = False,
    detect_boxes: Callable[[np.ndarray], list[Any]] | None = None,
) -> bytes:
    """依指定門檻重新判定片段並組成 ZIP bytes（不改動原本的比對結果）。

    輸出內容逐欄挑選，不整包轉存 job，避免把特徵向量、路徑或檔名帶出去。
    """
    res = job["result"]
    video_path = Path(job["video_path"])
    if not video_path.is_file():
        raise RuntimeError("暫存影片已清除，請重新上傳影片再比對一次。")
    high_thr = max(high_thr, suspect_thr)
    min_track_len = res.get("min_track_len", DEFAULT_MIN_TRACK_LEN)
    segments, reviews, bands = compute_hit_and_review_segments(
        tracks=res["tracks"],
        duration_s=res["duration_s"],
        fps=res["sampled_fps"],
        suspect_thr=suspect_thr,
        high_thr=high_thr,
        vote_ratio=vote_ratio,
        min_track_len=min_track_len,
    )

    segments, reviews, excluded_segments = classify_segments(job, segments, reviews)
    if any(seg["level"] != "review" for seg in excluded_segments) or any(
        seg["level"] == "confirmed" for seg in segments
    ):
        bands = bands_for_segments(segments)

    frame_boxes = res.get("frame_boxes", [])
    report_curve = []
    frames = []
    for pos, point in enumerate(res["curve"]):
        t = point["t"]
        excluded_tracks = _excluded_tracks_at(excluded_segments, t)
        faces = frame_boxes[pos]["faces"] if pos < len(frame_boxes) else []
        if excluded_tracks:
            faces = [face for face in faces if face["track_id"] not in excluded_tracks]
            point = {"t": t, "sim": max((face["sim"] for face in faces), default=0.0), "has_face": bool(faces)}
        report_curve.append(point)
        has_face = bool(point["has_face"])
        frames.append(
            {
                "t_s": t,
                "has_face": int(has_face),
                "face_count": len(faces) if pos < len(frame_boxes) else "",
                "max_sim": point["sim"] if has_face else None,
                "over_suspect": int(has_face and point["sim"] >= suspect_thr),
                "over_high": int(has_face and point["sim"] >= high_thr),
                "in_segment": int(any(s["start_s"] <= t <= s["end_s"] for s in segments)),
            }
        )

    width, height = _video_size(video_path)
    video: dict[str, Any] = {
        "duration_s": res["duration_s"],
        "width": width,
        "height": height,
        "source_fps": res["source_fps"],
        "sampled_frames": res["sampled_frames"],
        "total_faces_detected": res["total_faces_detected"],
        "max_sim_overall": res["max_sim_overall"],
    }
    if excluded_segments:
        video["total_faces_detected"] = sum(f["face_count"] for f in frames if f["face_count"] != "")
        video["max_sim_overall"] = max((p["sim"] for p in report_curve if p["has_face"]), default=0.0)
    if include_filename:
        video["filename"] = job["filename"]

    images: dict[str, str] = {}
    if include_frames:
        try:
            images = _segment_images(
                video_path, res["tracks"], segments + reviews, suspect_thr, res["short_side"], detect_boxes, excluded_segments
            )
        except Exception as exc:
            # 遮不了其他臉就整份不產生，不退而放出沒遮的畫面
            raise RuntimeError("代表畫面處理失敗。可勾選「不放任何畫面」再下載一次。") from exc

    data = {
        "schema": "face-match-report/1.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "frames_included": include_frames,
        "video": video,
        "settings": {
            "model_id": job["model_id"],
            "suspect_thr": suspect_thr,
            "review_thr": REVIEW_THRESHOLD,
            "high_thr": high_thr,
            "vote_ratio": vote_ratio,
            "min_track_len": min_track_len,
            "sampled_fps": res["sampled_fps"],
            "short_side": res["short_side"],
            "merge_gap_s": DEFAULT_SEGMENT_MERGE_GAP_S,
            "min_segment_s": DEFAULT_MIN_SEGMENT_S,
            "reference_min_similarity": MIN_OWNER_COS,
        },
        "reference_photos": dict(job.get("reference_summary") or {}),
        "excluded_segment_count": len(excluded_segments),
        "segments": [{k: seg[k] for k in SEGMENT_FIELDS} for seg in segments],
        "review_segments": [{k: seg[k] for k in SEGMENT_FIELDS} for seg in reviews],
        "bands": bands,
        "frames": frames,
    }
    chart = _chart_svg(report_curve, segments, res["duration_s"], suspect_thr, high_thr)

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.html", _report_html(data, chart, images))
        zf.writestr("segments.csv", _csv_bytes(SEGMENT_FIELDS, data["segments"]))
        zf.writestr("frames.csv", _csv_bytes(FRAME_FIELDS, frames))
        zf.writestr("result.json", json.dumps(data, ensure_ascii=False, indent=2))
    return out.getvalue()
