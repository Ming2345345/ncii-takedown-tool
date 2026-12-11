"""離線申訴包核心模組（純本機運作、不連網存取目標網站、不使用任何 LLM 或第三方 API）。

隱私與法律邊界：
- 嚴格不含任何原始影像、縮圖或人臉特徵向量（embedding）；預設隱藏本機檔名。
- 指紋只附 PDQ／vPDQ 雜湊與比對摘要，局部 ORB 描述值與座標留在本機。
- 可選的 DNS／CDN 查詢僅透過本機作業系統 DNS 解析輸入網址之網域，對照公開 CDN IP 網段與 CNAME／NS
  判斷是否經由 Cloudflare 等 CDN 代理，並提供官方 Abuse 表單連結；絕不連線存取涉案網頁，亦不做任何
  「穿透」或猜測源站 IP 之行為。
- 制式法律範本（繁中＋英文）嚴格依據專案 `docs/privacy_architecture.md` 第六、七章已查證法規與官方資訊
  撰寫，並醒目標示「草稿，送出前請確認」。
"""

from __future__ import annotations

import html
import io
import ipaddress
import json
import re
import shutil
import socket
import subprocess
import zipfile
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from face_exclusions import classify_segments
from fingerprint import export_fingerprints_json


CLOUDFLARE_ABUSE_URL = "https://abuse.cloudflare.com/"
MOHW_SIARC_URL = "https://siarc.mohw.gov.tw/"
IWIN_URL = "https://i.win.org.tw/"
STOPNCII_CREATE_URL = "https://stopncii.org/create-your-case/"
STOPNCII_FAQ_URL = "https://stopncii.org/faq/"
NCMEC_TAKEITDOWN_URL = "https://takeitdown.ncmec.org/"

# Cloudflare 官方公開 IPv4 / IPv6 網段（https://www.cloudflare.com/ips/，離線靜態對照，不連線查詢）
_CLOUDFLARE_CIDRS = (
    "173.245.48.0/20",
    "103.21.244.0/22",
    "103.22.200.0/22",
    "103.31.4.0/22",
    "141.101.64.0/18",
    "108.162.192.0/18",
    "190.93.240.0/20",
    "188.114.96.0/20",
    "197.234.240.0/22",
    "198.41.128.0/17",
    "162.158.0.0/15",
    "104.16.0.0/13",
    "104.24.0.0/14",
    "172.64.0.0/13",
    "131.0.72.0/22",
    "2400:cb00::/32",
    "2606:4700::/32",
    "2803:f800::/32",
    "2405:b500::/32",
    "2405:8100::/32",
    "2a06:98c0::/29",
    "2c0f:f248::/32",
)
_CLOUDFLARE_NETS = tuple(ipaddress.ip_network(c) for c in _CLOUDFLARE_CIDRS)

# Fastly 常見公開網段（離線靜態對照）
_FASTLY_NETS = tuple(
    ipaddress.ip_network(c)
    for c in (
        "23.235.32.0/20",
        "43.249.72.0/22",
        "103.244.50.0/24",
        "104.156.80.0/20",
        "146.75.0.0/17",
        "151.101.0.0/16",
        "157.52.64.0/18",
        "167.82.0.0/17",
        "172.111.64.0/18",
        "185.31.16.0/22",
        "199.27.72.0/21",
        "199.232.0.0/16",
        "2a04:4e40::/32",
        "2a04:4e42::/32",
    )
)

_CDN_NAME_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("Cloudflare", (".cloudflare.net", ".cloudflare.com", ".ns.cloudflare.com", ".cdn.cloudflare.net")),
    ("Fastly", (".fastly.net", ".fastlylb.net")),
    ("Amazon CloudFront", (".cloudfront.net",)),
    ("Akamai", (".akamai.net", ".akamaiedge.net", ".edgekey.net", ".edgesuite.net", ".akamaitechnologies.com")),
    ("Google Cloud CDN", (".googleusercontent.com", ".ghs.googlehosted.com")),
    ("BunnyCDN", (".b-cdn.net",)),
]

CONTENT_TYPE_LABELS: dict[str, tuple[str, str]] = {
    "ncii_adult": ("成人非自願性影像散布", "Non-consensual intimate imagery (adult)"),
    "deepfake_adult": ("AI 深偽／不實性影像（換臉或合成）", "Synthetic / deepfake intimate visual depiction (adult)"),
    "minor_suspected": ("疑似涉及未滿 18 歲兒少性影像（優先通報法定保護窗口）", "Suspected minor-involved sexual imagery (statutory child-protection priority)"),
}


def parse_urls(raw_urls: list[str] | str) -> list[dict[str, str]]:
    """清理使用者輸入的涉案網址，提取網域名稱（不連線）。"""
    if isinstance(raw_urls, str):
        lines = [ln.strip() for ln in raw_urls.splitlines()]
    else:
        lines = [str(u).strip() for u in raw_urls]
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for line in lines:
        if not line:
            continue
        candidate = line if "://" in line else f"https://{line}"
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host or "." not in host or not re.fullmatch(r"[a-z0-9.-]{1,253}", host):
            # 保留使用者原始輸入供紀錄，但標記無法解析為合法公開網域
            if line not in seen:
                seen.add(line)
                out.append({"url": line, "hostname": "", "valid_domain": "false"})
            continue
        if line in seen:
            continue
        seen.add(line)
        out.append({"url": line, "hostname": host, "valid_domain": "true"})
    return out[:30]


def _run_system_dig(hostname: str, rtype: str) -> list[str]:
    """透過系統 dig 唯讀查詢 CNAME／NS 紀錄（僅用作業系統本機 DNS 設定，不連線涉案網站）。"""
    dig_bin = shutil.which("dig")
    if not dig_bin:
        return []
    try:
        res = subprocess.run(
            [dig_bin, "+short", "+time=2", "+tries=1", rtype, hostname],
            capture_output=True,
            text=True,
            timeout=3.5,
        )
        if res.returncode != 0:
            return []
        vals = []
        for ln in res.stdout.splitlines():
            s = ln.strip().rstrip(".").lower()
            if s and not s.startswith(";"):
                vals.append(s)
        return vals[:12]
    except Exception:
        return []


def _classify_cdn(ips: list[str], cnames: list[str], nss: list[str]) -> tuple[str | None, list[str]]:
    """依靜態公開 IP 網段與 CNAME／NS 紀錄辨識常見 CDN（不做源站穿透）。"""
    evidence: list[str] = []
    detected: str | None = None

    for ip_str in ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if any(ip_obj in net for net in _CLOUDFLARE_NETS):
            detected = "Cloudflare"
            evidence.append(f"IP {ip_str} 屬於 Cloudflare 官方公開代理網段")
            break
        if any(ip_obj in net for net in _FASTLY_NETS):
            detected = "Fastly"
            evidence.append(f"IP {ip_str} 屬於 Fastly 公開 CDN 網段")
            break

    names_to_check = [(rec, "CNAME") for rec in cnames] + [(rec, "NS") for rec in nss]
    for rec, kind in names_to_check:
        rec_dot = f".{rec}" if not rec.startswith(".") else rec
        for cdn_name, suffixes in _CDN_NAME_PATTERNS:
            if any(rec_dot.endswith(suf) for suf in suffixes):
                if detected is None:
                    detected = cdn_name
                evidence.append(f"{kind} 紀錄 {rec} 符合 {cdn_name}")
                break

    return detected, evidence


def lookup_domain_dns_cdn(hostname: str) -> dict[str, Any]:
    """使用作業系統本機 DNS 解析單一網域並判斷是否為 Cloudflare 等 CDN（不連線目標網站、不做穿透）。"""
    host = hostname.strip().lower().rstrip(".")
    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    base: dict[str, Any] = {
        "hostname": host,
        "checked_at": checked_at,
        "method": "系統本機 DNS 解析（socket.getaddrinfo + 本機 dig CNAME/NS；未連線目標網站、未做穿透）",
        "ips": [],
        "cnames": [],
        "nameservers": [],
        "cdn_detected": None,
        "is_cloudflare": False,
        "evidence": [],
        "cloudflare_abuse_url": CLOUDFLARE_ABUSE_URL,
        "note": "",
        "error": None,
    }
    if not host or host in ("localhost", "127.0.0.1", "::1") or "." not in host:
        base["error"] = "非公開網域名稱，已略過本機 DNS 解析。"
        return base

    # 1) 系統標準 DNS 解析 A / AAAA
    ips: list[str] = []
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        seen_ip: set[str] = set()
        for _fam, _type, _proto, _canon, sockaddr in infos:
            ip_s = str(sockaddr[0])
            if ip_s not in seen_ip:
                seen_ip.add(ip_s)
                ips.append(ip_s)
    except OSError as exc:
        base["error"] = f"本機 DNS 無法解析此網域（可能離線或網域無紀錄）：{exc}"

    # 檢查私有/保留 IP（不對本機內網做 CDN 誤判）
    public_ips: list[str] = []
    for ip_s in ips:
        try:
            ip_obj = ipaddress.ip_address(ip_s)
            if not (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local):
                public_ips.append(ip_s)
        except ValueError:
            pass

    cnames = _run_system_dig(host, "CNAME")
    # 針對根網域或輸入網域查詢 NS（若子網域無 NS，查最後兩段）
    nss = _run_system_dig(host, "NS")
    if not nss and host.count(".") >= 2:
        apex = ".".join(host.split(".")[-2:])
        nss = _run_system_dig(apex, "NS")

    cdn_name, evidence = _classify_cdn(public_ips, cnames, nss)
    base["ips"] = ips
    base["cnames"] = cnames
    base["nameservers"] = nss
    base["cdn_detected"] = cdn_name
    base["is_cloudflare"] = cdn_name == "Cloudflare"
    base["evidence"] = evidence

    if base["is_cloudflare"]:
        base["note"] = (
            "此網域目前解析至 Cloudflare 反向代理／CDN。依 Cloudflare 官方說明，其絕大多數服務屬 "
            "pass-through 代理而非底層主機商，無法直接刪除來源伺服器檔案（除非託管於 Cloudflare 自有產品）；"
            "不存在合法且可靠的「自動穿透」技術，請改透過 Cloudflare 官方 Abuse 表單（https://abuse.cloudflare.com/）"
            "提交檢舉，由其依類別轉知網站管理者及／或實際底層主機商（針對經確認專門散布兒少性剝削內容之網站，"
            "Cloudflare 承諾立即自其網路移除）。"
        )
    elif cdn_name:
        base["note"] = (
            f"此網域解析結果顯示使用 {cdn_name} 服務。本工具僅做公開 DNS 辨識，不做任何穿透或猜測源站 IP；"
            "請向該 CDN／託管商之官方濫用檢舉窗口，並同步向台灣衛福部性影像處理中心（或涉兒少時向 iWIN／警方）通報。"
        )
    elif ips:
        base["note"] = (
            "未於靜態公開區段中辨識出 Cloudflare／Fastly／CloudFront／Akamai 等常見 CDN。"
            "解析到的 IP 僅供法定窗口或平台查證參考；本工具未連線存取該網頁，亦未對主機商發送任何請求。"
        )
    else:
        base["note"] = (
            "未能取得公開 DNS 解析紀錄（本機可能處於完全離線模式，或該網域已下線／不存在）。"
            "若仍需申訴，可直接以涉案網址向法定窗口通報；若後續發現經由 Cloudflare 代理，可使用官方表單 "
            f"{CLOUDFLARE_ABUSE_URL}。"
        )
    return base


def extract_safe_face_match_summary(
    job: dict[str, Any] | None,
    hide_filenames: bool = True,
) -> dict[str, Any] | None:
    """從人臉比對工作提取「純文字與數值」的命中時間段與相似度（嚴格排除縮圖、影像路徑與特徵向量）。"""
    if not job or job.get("status") != "done" or not job.get("result"):
        return None
    res = job["result"]
    segments, pending, excluded = classify_segments(job, res.get("segments") or [], res.get("review_segments") or [])
    safe_segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments, start=1):
        safe_segments.append(
            {
                "index": idx,
                "start_s": round(float(seg["start_s"]), 2),
                "end_s": round(float(seg["end_s"]), 2),
                "peak_s": round(float(seg["peak_s"]), 2),
                "max_similarity": round(float(seg["max_sim"]), 4),
                "median_similarity": round(float(seg["median_sim"]), 4),
                "frame_count": int(seg["frame_count"]),
                "hit_frame_count": int(seg["hit_frame_count"]),
                "hit_ratio": round(float(seg["hit_ratio"]), 3),
                "level": str(seg["level"]),
                "level_label": str(seg["level_label"]),
            }
        )
    return {
        "source_label": "已隱藏（本機待確認影片）" if hide_filenames else str(job.get("filename") or "待確認影片"),
        "model_id": str(job.get("model_id") or "arcface"),
        "duration_s": round(float(res.get("duration_s") or 0.0), 2),
        "sampled_fps": round(float(res.get("sampled_fps") or 0.0), 2),
        "thresholds": {
            "suspect_thr": round(float(job.get("suspect_thr", 0.26)), 3),
            "high_thr": round(float(job.get("high_thr", 0.31)), 3),
            "vote_ratio": round(float(job.get("vote_ratio", 0.10)), 3),
        },
        "segment_count": len(safe_segments),
        "excluded_segment_count": len(excluded),
        "pending_review_count": len(pending),
        "segments": safe_segments,
        "disclaimer": "人臉相似度僅為本機輔助篩選與時間點標記，不等於單獨法律證據，送出申訴前請由當事人或法定人員確認。",
    }


def extract_safe_fp_match_summary(
    last_match: dict[str, Any] | None,
    hide_filenames: bool = True,
) -> dict[str, Any] | None:
    """從最近一次指紋比對結果提取純雜湊與距離摘要（不含任何影像或原始路徑）。"""
    if not last_match:
        return None
    query = last_match.get("query") or {}
    hits = [c for c in (last_match.get("comparisons") or []) if c.get("matched")]
    segment_fields = (
        "query_start_s", "query_end_s", "target_start_s", "target_end_s",
        "frame_count", "min_distance", "avg_distance", "best_orientation", "best_orientation_label",
    )
    param_fields = (
        "distance_threshold", "quality_threshold", "check_dihedral", "seconds_per_hash", "sample_intervals",
        "min_video_match_frames", "region_mode", "region_strict_threshold", "min_region_consensus",
        "enable_stage2_orb", "stage2_orb_min_inliers",
    )
    params = last_match.get("params") or {}
    safe_hits: list[dict[str, Any]] = []
    for c in hits:
        safe_hits.append(
            {
                "entry_id": c.get("entry_id"),
                "entry_label": c.get("entry_label") if not hide_filenames else f"匿名項目（{c.get('entry_id')}）",
                "entry_media_type": c.get("entry_media_type"),
                "min_distance": c.get("min_distance"),
                **({"distance_bits": c["distance_bits"]} if c.get("distance_bits") else {}),
                **({"local_inliers": c["local_inliers"]} if "local_inliers" in c else {}),
                **({"orb2_inliers": c["orb2_inliers"]} if c.get("orb2_inliers") is not None else {}),
                **({"orb2_threshold": c["orb2_threshold"]} if c.get("orb2_threshold") is not None else {}),
                "match_source": c.get("match_source"),
                "match_detail": c.get("match_detail"),
                "matched_segments": [
                    {field: segment[field] for field in segment_fields if field in segment}
                    for segment in c.get("matched_segments") or []
                ],
            }
        )
    return {
        "query_label": "已隱藏（本機可疑檔案）" if hide_filenames else str(query.get("filename") or "已隱藏"),
        "query_media_type": query.get("media_type"),
        "query_algorithm": query.get("algorithm"),
        "query_pdq_hex": query.get("pdq_hex"),
        "query_quality": query.get("quality"),
        "any_match": bool(last_match.get("any_match")),
        "hit_count": len(safe_hits),
        "params": {field: params[field] for field in param_fields if field in params},
        "hits": safe_hits,
    }


def _fmt_sec(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _format_evidence_blocks(
    urls: list[dict[str, str]],
    site_name: str,
    discovered_at: str,
    content_type: str,
    uploader_account: str,
    notes: str,
    fp_export: dict[str, Any] | None,
    fp_match: dict[str, Any] | None,
    face_summary: dict[str, Any] | None,
    dns_results: list[dict[str, Any]],
) -> tuple[str, str]:
    """產生繁中與英文兩份精簡線索摘要區塊，供各範本共用。"""
    zh_type, en_type = CONTENT_TYPE_LABELS.get(content_type, CONTENT_TYPE_LABELS["ncii_adult"])
    url_lines_zh = "\n".join(f"  - {u['url']}" for u in urls) if urls else "  - [送出前請填入涉案網頁／性影像完整網址]"
    url_lines_en = "\n".join(f"  - {u['url']}" for u in urls) if urls else "  - [Please insert exact infringing URL(s) before sending]"

    # 指紋區塊
    zh_fp_lines: list[str] = []
    en_fp_lines: list[str] = []
    if fp_export and fp_export.get("items"):
        zh_fp_lines.append(f"  共 {fp_export['summary']['entry_count']} 筆本機指紋項目（PDQ／vPDQ 雜湊）：")
        en_fp_lines.append(f"  {fp_export['summary']['entry_count']} local fingerprint item(s) (PDQ/vPDQ hashes):")
        for item in fp_export["items"]:
            if item["media_type"] == "image":
                zh_fp_lines.append(f"  - {item['label']}（PDQ 256-bit，品質 {item['quality']}）：{item['pdq_hex']}")
                en_fp_lines.append(f"  - {item['label']} (PDQ 256-bit, quality {item['quality']}): {item['pdq_hex']}")
            else:
                frames = item.get("frames") or []
                zh_fp_lines.append(
                    f"  - {item['label']}（vPDQ，共 {len(frames)} 枚影格指紋，時長 {item.get('duration_s')} 秒；完整影格列表見附檔 complaint_pack.json）"
                )
                en_fp_lines.append(
                    f"  - {item['label']} (vPDQ, {len(frames)} sampled frame hashes, duration {item.get('duration_s')}s; full frame list in complaint_pack.json)"
                )
    if fp_match and fp_match.get("hits"):
        zh_fp_lines.append("  最近一次本機指紋比對命中摘要（僅供參考，需人工確認）：")
        en_fp_lines.append("  Latest local perceptual hash match summary (for human verification):")
        for h in fp_match["hits"]:
            bits = h.get("distance_bits")
            zh_label = "局部 ORB 距離中位數" if bits else "最近漢明距離"
            en_label = "median local ORB distance" if bits else "min Hamming distance"
            en_inliers = f", {h['local_inliers']} aligned points" if "local_inliers" in h else ""
            zh_fp_lines.append(f"  - {h['entry_label']}：{zh_label} {h['min_distance']} / {bits or 256}（{h.get('match_detail') or '命中'}）")
            en_fp_lines.append(f"  - {h['entry_label']}: {en_label} {h['min_distance']} / {bits or 256}{en_inliers}")
    if not zh_fp_lines:
        zh_fp_lines.append("  （本次未附本機 PDQ／vPDQ 指紋）")
        en_fp_lines.append("  (No local PDQ/vPDQ hashes attached in this pack)")

    # 人臉比對時間段區塊
    zh_face_lines: list[str] = []
    en_face_lines: list[str] = []
    if face_summary and face_summary.get("segments"):
        zh_face_lines.append(
            f"  來源：{face_summary['source_label']}（時長 {face_summary['duration_s']} 秒；共標記 {face_summary['segment_count']} 段，相似度不等於單獨法律證據）："
        )
        en_face_lines.append(
            f"  Source: {face_summary['source_label']} (duration {face_summary['duration_s']}s; {face_summary['segment_count']} flagged segment(s); similarity scores are screening aids, not standalone legal proof):"
        )
        for seg in face_summary["segments"]:
            zh_face_lines.append(
                f"  - 片段 #{seg['index']}：{_fmt_sec(seg['start_s'])} – {_fmt_sec(seg['end_s'])}（峰值 {_fmt_sec(seg['peak_s'])}，"
                f"最高相似度 {seg['max_similarity']:.3f}，中位相似度 {seg['median_similarity']:.3f}，等級：{seg['level_label']}）"
            )
            en_face_lines.append(
                f"  - Segment #{seg['index']}: {_fmt_sec(seg['start_s'])} - {_fmt_sec(seg['end_s'])} (peak {_fmt_sec(seg['peak_s'])}, "
                f"max cosine {seg['max_similarity']:.3f}, median {seg['median_similarity']:.3f}, level: {seg['level']})"
            )
    else:
        zh_face_lines.append("  （本次未附人臉比對時間段）")
        en_face_lines.append("  (No local face-screening timestamps attached)")
    if face_summary:
        excluded_count = face_summary.get("excluded_segment_count", 0)
        zh_face_lines.append(f"  已排除 {excluded_count} 段片段。")
        en_face_lines.append(f"  Excluded {excluded_count} segment(s).")

    # 本機 DNS／CDN 區塊
    zh_dns_lines: list[str] = []
    en_dns_lines: list[str] = []
    if dns_results:
        for d in dns_results:
            ips_s = ", ".join(d["ips"]) if d["ips"] else "無解析紀錄"
            cdn_s = d["cdn_detected"] or "未辨識為常見 CDN"
            zh_dns_lines.append(f"  - 網域 {d['hostname']}：IP [{ips_s}]；CDN 辨識：{cdn_s}")
            en_dns_lines.append(
                f"  - Domain {d['hostname']}: IP [{', '.join(d['ips']) if d['ips'] else 'unresolved'}]; CDN: {d['cdn_detected'] or 'not matched to listed CDNs'}"
            )
            if d.get("is_cloudflare"):
                zh_dns_lines.append(f"    ※ Cloudflare 官方濫用檢舉表單：{CLOUDFLARE_ABUSE_URL}（Cloudflare 為反向代理，不做穿透，請透過官方表單由其轉知底層主機商）")
                en_dns_lines.append(f"    * Cloudflare official abuse form: {CLOUDFLARE_ABUSE_URL} (pass-through proxy; submit via official form for forwarding to hosting provider)")
    else:
        zh_dns_lines.append("  （使用者選擇不執行本機 DNS／CDN 查詢，全程完全離線）")
        en_dns_lines.append("  (Local DNS/CDN lookup not requested; generated fully offline)")

    zh_block = (
        f"【涉案網站與內容資訊】\n"
        f"- 網站／平台名稱：{site_name or '[送出前請填入網站名稱]'}\n"
        f"- 涉案網址：\n{url_lines_zh}\n"
        f"- 發現時間：{discovered_at}\n"
        f"- 內容性質：{zh_type}\n"
        f"- 行為人帳號／發布者代號（若有）：{uploader_account or '[若無或未知請填不詳]'}\n"
        f"- 補充說明：{notes or '無'}\n\n"
        f"【本機產出之不可還原指紋（PDQ／vPDQ，不含影像）】\n" + "\n".join(zh_fp_lines) + "\n\n"
        f"【本機人臉比對命中時間段與相似度（不含縮圖與臉部特徵）】\n" + "\n".join(zh_face_lines) + "\n\n"
        f"【本機系統 DNS／CDN 紀錄（不做穿透）】\n" + "\n".join(zh_dns_lines)
    )

    en_block = (
        f"[Reported URLs & Incident Details]\n"
        f"- Website / Platform Name: {site_name or '[Please fill in website/platform name]'}\n"
        f"- Reported URL(s):\n{url_lines_en}\n"
        f"- Time Discovered: {discovered_at}\n"
        f"- Content Category: {en_type}\n"
        f"- Uploader / Account Handle (if known): {uploader_account or '[Unknown / N/A]'}\n"
        f"- Additional Notes: {notes or 'None'}\n\n"
        f"[Locally Generated Irreversible Perceptual Hashes (PDQ/vPDQ, No Raw Media)]\n" + "\n".join(en_fp_lines) + "\n\n"
        f"[Local Face-Screening Timestamps & Scores (No Thumbnails or Biometric Vectors)]\n" + "\n".join(en_face_lines) + "\n\n"
        f"[Optional Local System DNS / CDN Check (No Origin Bypass)]\n" + "\n".join(en_dns_lines)
    )
    return zh_block, en_block


def generate_templates(
    urls: list[dict[str, str]],
    site_name: str,
    discovered_at: str,
    content_type: str,
    uploader_account: str,
    notes: str,
    fp_export: dict[str, Any] | None,
    fp_match: dict[str, Any] | None,
    face_summary: dict[str, Any] | None,
    dns_results: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """產生四份依據已查證法規之繁中＋英文申訴草稿（全數標示「草稿，送出前請確認」）。"""
    zh_ev, en_ev = _format_evidence_blocks(
        urls, site_name, discovered_at, content_type, uploader_account, notes,
        fp_export, fp_match, face_summary, dns_results,
    )
    is_minor = content_type == "minor_suspected"
    is_deepfake = content_type == "deepfake_adult"

    minor_callout_zh = (
        "\n【重要分流提醒：疑似涉及未滿 18 歲兒少】\n"
        "本案勾選疑似涉及未成年人，除通報衛福部性影像處理中心與 iWIN 外，請優先聯繫警政機關（110／113）"
        "依《兒童及少年性剝削防制條例》第 8 條請求 24 小時內限制瀏覽或移除並保留資料 180 日；跨國平台可同步使用 "
        f"NCMEC Take It Down（{NCMEC_TAKEITDOWN_URL}）。\n"
        if is_minor
        else ""
    )

    # 1. 衛福部性影像處理中心
    tpl_mohw = f"""====================================================================
【草稿，送出前請確認｜DRAFT — PLEASE REVIEW BEFORE SENDING】
====================================================================
申訴窗口：衛生福利部「性影像處理中心」（官方網站：{MOHW_SIARC_URL}）
文件用途：性影像／不實性影像下架與證據保全申訴說明草稿（繁體中文＋英文摘要）

【法定效力重要說明（請先閱讀）】
依《性侵害犯罪防治法》第 13 條第 1 項規定，網際網路平臺提供者、網際網路應用服務提供者及網際網路接取服務提供者，係「透過網路內容防護機構、主管機關、警察機關或其他機關」知有性侵害犯罪嫌疑情事時，負有先行限制瀏覽或移除相關網頁資料，並依第 13 條第 2 項保留網頁資料、嫌疑人個人資料及網路使用紀錄 180 日供司法與警察機關調查之法定義務；無正當理由不履行者，始依第 46 條由目的事業主管機關處新臺幣 6 萬元以上 60 萬元以下罰鍰，得按次處罰並得令限制接取。
換言之，個人或民間單位直接寄信給平台並不直接觸發第 46 條公權力裁罰；必須透過衛福部性影像處理中心、iWIN 或警察機關正式通知，方具法定強制移除效力。{minor_callout_zh}

一、申訴人資料（送出前請自行於官方表單填寫，本工具不保存您的真實個資）
- 申訴人姓名／稱謂：[送出前請填入]
- 聯絡電話／電子郵件：[送出前請填入]
- 與被害人關係：[本人／法定代理人／委任代理人]
- 是否已向警察機關報案：[是，報案三聯單案號：____ ／ 否，擬併請協助]

二、請求事項與法源依據
本人發現下列網頁未經同意散布涉案{"AI 深偽不實性影像" if is_deepfake else "性影像"}，謹請貴中心協助核實並依法通知網際網路平臺／應用服務／接取服務提供者先行限制瀏覽或移除相關網頁資料，並保留相關網頁資料、嫌疑人個資與網路使用紀錄 180 日以供後續司法調查：
1. 《中華民國刑法》第 28 章之 1 第 319 條之 1 至第 319 條之 4（妨害性隱私及不實性影像罪章，含第 319 條之 4 不實性影像／深偽）。
2. 《性侵害犯罪防治法》第 7 條第 2 項（明定刑法第 319 條之 1 至第 319 條之 4 準用第 13 條）、第 13 條（限制瀏覽／移除與保留資料 180 日）及第 46 條（罰鍰與限制接取）。
{"3. 若涉及未滿 18 歲兒少，並請併依《兒童及少年性剝削防制條例》第 8 條（24 小時內限制瀏覽或移除、保留資料 180 日）辦理。" if is_minor else "3. （若經查涉有未滿 18 歲兒少，另適用《兒童及少年性剝削防制條例》第 8 條。）"}

三、檢附線索摘要（全程由本機工具產出，本申訴包不含原始影像、縮圖或人臉特徵向量）
{zh_ev}

四、送出前確認事項
[ ] 已確認涉案網址可對應欲下架之目標頁面，並自行留存完整網頁截圖／錄影證據（本工具未自動截圖或下載目標網頁）。
[ ] 已填妥官方表單所需之本人身分與聯絡資訊。
[ ] 瞭解本申訴包內之指紋與相似度僅為輔助定位線索，不等於單獨法律證據。

--------------------------------------------------------------------
English Summary (DRAFT — PLEASE REVIEW BEFORE SENDING)
--------------------------------------------------------------------
Recipient: Taiwan Ministry of Health and Welfare — Sexual Image Removal Center (SIARC, {MOHW_SIARC_URL})
Legal Basis (Taiwan):
- Criminal Code of the R.O.C., Articles 319-1 to 319-4 (Non-consensual intimate imagery and synthetic/deepfake sexual imagery).
- Sexual Assault Crime Prevention Act, Article 7(2) (extending Article 13 to Criminal Code Arts. 319-1 to 319-4), Article 13 (platform restriction/removal and 180-day evidence preservation upon official notice from a competent authority, content-protection agency such as iWIN, or police), and Article 46 (administrative fines of NTD 60,000–600,000 and access restriction for non-compliance).
Note on Statutory Effect: Under Article 13, binding statutory takedown enforcement requires formal notice through the competent authority (MOHW SIARC), iWIN, or police; direct individual notices do not independently trigger Article 46 sanctions.

{en_ev}
"""

    # 2. iWIN 申訴
    tpl_iwin = f"""====================================================================
【草稿，送出前請確認｜DRAFT — PLEASE REVIEW BEFORE SENDING】
====================================================================
申訴窗口：iWIN 網路內容防護機構（官方網站：{IWIN_URL}）
機構法定定位：依《兒童及少年福利與權益保障法》第 46 條委託成立，專責兒少網路有害內容防護與申訴協調（若案件屬成人性影像外流，請同步或優先向衛福部性影像處理中心 {MOHW_SIARC_URL} 提出申訴；涉兒少性影像時，iWIN／主管機關／警察機關得依《兒童及少年性剝削防制條例》第 8 條通知業者於 24 小時內限制瀏覽或移除並保留資料 180 日）。

一、依《兒童及少年性剝削防制條例》第 8 條第 5 項整理之法定必要欄位草稿
- 網站名稱與網址：{site_name or '[送出前請填入網站名稱]'}
- 涉案性影像網頁網址：
{chr(10).join(f'  - {u["url"]}' for u in urls) if urls else '  - [送出前請填入涉案性影像完整網址]'}
- 行為人帳號或網路位址（若知悉）：{uploader_account or '[不詳／待主管機關調閱]'}
- 通知機關與聯絡人：[由受理機關填具；申訴人聯絡方式請於官方表單自行填寫]
- 發現時間：{discovered_at}

二、申訴事實與請求
本人於上述時間發現上述網址疑似散布未經同意之{"涉及兒少之" if is_minor else ""}{"不實／深偽" if is_deepfake else ""}性影像內容，謹請貴機構協助受理、轉介衛福部性影像處理中心或警政單位，並依法通知網際網路平臺／應用服務／接取服務提供者限期限制瀏覽或移除，同時依法保留相關網頁資料、嫌疑人個資及網路使用紀錄 180 日。
（註：如遇 iWIN 官網頁面維護，請依頁面公告之聯繫管道，或直接透過衛福部性影像處理中心 {MOHW_SIARC_URL} 與 110／113 專線通報。）

三、檢附本機線索摘要（不含任何原始影像、縮圖或臉部特徵向量）
{zh_ev}

--------------------------------------------------------------------
English Summary (DRAFT — PLEASE REVIEW BEFORE SENDING)
--------------------------------------------------------------------
Recipient: iWIN (Institute of Watch Internet Network, Taiwan — {IWIN_URL})
Statutory Context:
- Established pursuant to Article 46 of Taiwan's Protection of Children and Youths Welfare and Rights Act for online child safety and harmful content complaint coordination.
- Where minor-involved sexual imagery is suspected, Article 8 of Taiwan's Child and Youth Sexual Exploitation Prevention Act mandates platform restriction/removal within 24 hours and 180-day record retention upon official agency/iWIN/police notice, with Article 8(5) specifying required fields (website name & URL, sexual imagery URL, offender account/IP if known, notifying authority & contact). For adult cases, please file with MOHW SIARC ({MOHW_SIARC_URL}).

{en_ev}
"""

    # 3. 美國 TAKE IT DOWN Act (Public Law 119-12)
    cf_hosts = [d["hostname"] for d in dns_results if d.get("is_cloudflare")]
    cf_note_en = (
        f"\n[Cloudflare CDN Notice]\nLocal DNS lookup indicated that {', '.join(cf_hosts)} resolves to Cloudflare proxy ranges. "
        f"Cloudflare operates primarily as a pass-through security/CDN reverse proxy rather than the origin host. "
        f"Submit a parallel abuse report via Cloudflare's official form ({CLOUDFLARE_ABUSE_URL}) so Cloudflare can forward the complaint to the website operator and/or underlying hosting provider (or act immediately for confirmed child exploitation material).\n"
        if cf_hosts
        else f"\n[Optional CDN Intermediary Note]\nIf the site sits behind Cloudflare, submit an abuse report via {CLOUDFLARE_ABUSE_URL} (pass-through proxy; do not attempt origin-IP bypass).\n"
    )

    tpl_takeitdown = f"""====================================================================
DRAFT — PLEASE REVIEW BEFORE SENDING｜草稿，送出前請確認
====================================================================
Subject: Notice and Takedown Request Pursuant to the U.S. TAKE IT DOWN Act (Public Law 119-12) — Non-Consensual {"Synthetic/Deepfake " if is_deepfake else ""}Intimate Visual Depiction

To: Trust & Safety / Legal / Designated Takedown Agent of {site_name or "[Platform / Website Name]"}

Dear Sir or Madam,

I am submitting this notice as the identifiable individual depicted (or authorized representative acting on behalf of the identifiable individual) to request the immediate removal of non-consensual intimate visual depiction(s){" (including computer-generated / AI deepfake visual depiction)" if is_deepfake else ""} published on your platform without consent, pursuant to the U.S. federal TAKE IT DOWN Act (Public Law 119-12, enacted May 19, 2025).

1. Statutory Request (TAKE IT DOWN Act, Public Law 119-12)
Under the TAKE IT DOWN Act (PL 119-12), covered platforms are required to remove reported non-consensual intimate visual depictions (including authentic imagery and digital forgeries/deepfakes) as soon as possible, and no later than 48 hours after receiving a valid notice, and to make reasonable efforts to remove identical copies of the reported depiction.

2. Identification of the Reported Material
{en_ev}

3. Good-Faith Statement & Contact Information (Complete Before Sending)
- Statement: I state in good faith that the intimate visual depiction(s) identified above depict me (or the individual I am authorized to represent) and were published without consent.
- Full Name of Identifiable Individual / Authorized Representative: [Fill in before sending]
- Physical or Electronic Signature: [Fill in before sending]
- Contact Information (Email / Mailing Address / Phone): [Fill in before sending]
- Date: [Fill in before sending]

[Legal Note on DMCA vs. TAKE IT DOWN Act — Please Review Before Sending]
This notice invokes the TAKE IT DOWN Act (PL 119-12) rather than relying solely on the DMCA (17 U.S.C. § 512), because DMCA applies only to copyright holders (typically limited to self-taken photos/videos) and generally does not cover hidden-camera recordings or AI deepfake swaps where the victim does not hold copyright. If you are also the copyright owner of a self-taken original work, you may optionally submit a separate DMCA notice.
{cf_note_en}
--------------------------------------------------------------------
繁體中文對照說明（草稿，送出前請確認）
--------------------------------------------------------------------
- 法源說明：美國聯邦《TAKE IT DOWN Act》（Public Law 119-12，2025 年 5 月 19 日正式立法施行）要求涵蓋平台在接獲被害人或授權代表之合規通知後，須於 48 小時內移除非自願私密影像（含真實性影像與 AI 深偽換臉影像），並採取合理措施移除已知相同副本。
- 為何優先援引本法而非一律套用 DMCA（17 U.S.C. § 512）：DMCA 為著作權法，僅限著作權人發動（多僅適用自拍外流）；偷拍或 AI 深偽換臉多無法適用 DMCA，應優先依 TAKE IT DOWN Act 通知平台（僅自拍原創案可視需要另附 DMCA 聲明）。
- 若平台位於 Cloudflare 後方，請另透過官方濫用表單 {CLOUDFLARE_ABUSE_URL} 通報（由 Cloudflare 依規定轉知底層主機商，不做穿透）。
- 送出前請於上述英文區段填入真實姓名、電子簽名與聯絡方式，並再次核對網址。
"""

    # 4. StopNCII（與未滿 18 歲 NCMEC Take It Down）指引
    tpl_stopncii = f"""====================================================================
【草稿與操作指引，送出前請確認｜GUIDE & CHECKLIST — REVIEW BEFORE USE】
====================================================================
一、StopNCII.org 操作指引（適用年滿 18 歲、手中仍持有該外流原檔之被害人）
- 官方營運單位：英國 SWGfL（South West Grid for Learning）
- 官方申請入口：{STOPNCII_CREATE_URL}
- 官方常見問題：{STOPNCII_FAQ_URL}
- 核心機制（已查證）：
  1. 在您的裝置瀏覽器內本機計算感知雜湊值，原始照片或影片不會離開您的裝置。
  2. 產生的雜湊值將交由參與合作平台比對並阻擋該影像再次上傳。
  3. 官網列明合作夥伴包含：Meta（Facebook、Instagram、Threads）、TikTok、Reddit、Snap、Microsoft、OnlyFans、Pornhub、xVideos、xHamster、REDGIFS、FetLife 等。
- 重要相容性提醒：
  - StopNCII.org 目前公開申請介面不支援匯入本工具產出的外部 JSON／CSV 指紋檔（其照片使用 PDQ／PhotoDNA，影片使用 MD5，與本工具 vPDQ 格式不同）。
  - 請直接開啟 {STOPNCII_CREATE_URL}，依照頁面指引在您的裝置上選取原始照片或影片建立案件，並妥善保存 StopNCII 給您的案件編號（Case Number）與 PIN 碼，以便日後查詢或撤回。
- 能力邊界：
  - StopNCII 針對「被害人手中已持有原檔」之已知外流或已知深偽檔在大型合作平台上防堵再散布；無法涵蓋未加入之中小型非法網站，也無法偵測被害人未持有之全新換臉影片（此類請搭配台灣衛福部性影像處理中心與本工具人臉比對檢核）。

二、未滿 18 歲分流指引：NCMEC Take It Down（跨國皆可使用，不限美國）
- 官方入口：{NCMEC_TAKEITDOWN_URL}
- 適用對象：影像拍攝時未滿 18 歲之兒童或青少年。
- 核心機制：於裝置端本機產生雜湊值，原檔永不離機、不需提交個人身分資料；官網列明參與平台包含 Meta（Facebook、Instagram、Threads）、TikTok、OnlyFans、Pornhub、Yubo 等。
- 若本案疑似涉及未成年人，請勿將兒少影像交由任何民間或非授權系統處理，請優先走 NCMEC Take It Down 並通報台灣衛福部性影像處理中心（{MOHW_SIARC_URL}）、iWIN（{IWIN_URL}）或警方（110／113）。

三、本申訴包目前整理之本機指紋與線索（供留存對照，不含原始影像）
{zh_ev}

--------------------------------------------------------------------
English Guide (REVIEW BEFORE USE)
--------------------------------------------------------------------
1. StopNCII.org (Adults 18+ who possess the intimate image/video):
   - Portal: {STOPNCII_CREATE_URL} (FAQ: {STOPNCII_FAQ_URL}), operated by SWGfL (UK).
   - How it works: Generates perceptual hashes locally on your device without uploading the original image/video, sharing only hashes with participating industry partners (including Meta [Facebook, Instagram, Threads], TikTok, Reddit, Snap, Microsoft, OnlyFans, Pornhub, xVideos, xHamster, REDGIFS, FetLife, etc.).
   - Compatibility note: StopNCII's public portal requires selecting the original file directly in its own browser flow (it uses PDQ/PhotoDNA for images and MD5 for videos) and does not accept imported external JSON/CSV files from this tool. Save your Case Number and PIN securely.
   - Limitations: Covers participating platforms for files you already hold; does not cover non-participating rogue sites or unknown newly generated deepfakes.

2. Minors (Under 18 at the time depicted) — NCMEC Take It Down:
   - Portal: {NCMEC_TAKEITDOWN_URL} (available internationally).
   - Generates hashes locally without uploading the image/video or requiring personal identity information; participating platforms include Meta, TikTok, OnlyFans, Pornhub, Yubo, etc. Also report to statutory child-protection authorities.
"""

    return [
        {
            "id": "tw_mohw_siarc",
            "filename": "01_tw_mohw_siarc_zh_en.txt",
            "title": "衛福部性影像處理中心申訴草稿（繁中＋英文）",
            "short_title": "衛福部性影像處理中心",
            "badge": "草稿，送出前請確認",
            "portal_url": MOHW_SIARC_URL,
            "content": tpl_mohw.strip() + "\n",
        },
        {
            "id": "tw_iwin",
            "filename": "02_tw_iwin_zh_en.txt",
            "title": "iWIN 網路內容防護機構申訴草稿（繁中＋英文）",
            "short_title": "iWIN 申訴",
            "badge": "草稿，送出前請確認",
            "portal_url": IWIN_URL,
            "content": tpl_iwin.strip() + "\n",
        },
        {
            "id": "us_take_it_down",
            "filename": "03_us_take_it_down_en_zh.txt",
            "title": "美國 TAKE IT DOWN Act（PL 119-12）平台通知草稿（英文＋繁中）",
            "short_title": "美國 TAKE IT DOWN Act",
            "badge": "草稿，送出前請確認",
            "portal_url": CLOUDFLARE_ABUSE_URL,
            "content": tpl_takeitdown.strip() + "\n",
        },
        {
            "id": "stopncii_guide",
            "filename": "04_stopncii_and_takeitdown_guide_zh_en.txt",
            "title": "StopNCII.org（與兒少 Take It Down）操作指引（繁中＋英文）",
            "short_title": "StopNCII 指引",
            "badge": "草稿與指引，送出前請確認",
            "portal_url": STOPNCII_CREATE_URL,
            "content": tpl_stopncii.strip() + "\n",
        },
    ]


def build_complaint_pack_data(
    *,
    raw_urls: list[str] | str,
    site_name: str = "",
    discovered_at: str = "",
    content_type: str = "ncii_adult",
    uploader_account: str = "",
    notes: str = "",
    hide_filenames: bool = True,
    include_fingerprints: bool = True,
    include_face_match: bool = True,
    run_dns_lookup: bool = False,
    fp_entries: list[dict[str, Any]] | None = None,
    last_fp_match: dict[str, Any] | None = None,
    current_face_job: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """組裝離線申訴包完整資料結構（嚴格零影像、零縮圖、零臉部特徵向量）。"""
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    discovered_clean = discovered_at.strip() or datetime.now().strftime("%Y-%m-%d %H:%M") + "（本機時間）"
    site_clean = site_name.strip()[:160]
    uploader_clean = uploader_account.strip()[:160]
    notes_clean = notes.strip()[:2000]
    if content_type not in CONTENT_TYPE_LABELS:
        content_type = "ncii_adult"

    urls = parse_urls(raw_urls)

    # 可選本機系統 DNS／CDN 查詢（只查唯一合法網域，不連線涉案網頁、不做穿透）
    dns_results: list[dict[str, Any]] = []
    if run_dns_lookup:
        seen_hosts: set[str] = set()
        for item in urls:
            host = item.get("hostname") or ""
            if host and host not in seen_hosts:
                seen_hosts.add(host)
                dns_results.append(lookup_domain_dns_cdn(host))

    fp_export = (
        export_fingerprints_json(fp_entries, hide_filenames=hide_filenames, include_local_features=False)
        if (include_fingerprints and fp_entries)
        else None
    )
    fp_match_summary = (
        extract_safe_fp_match_summary(last_fp_match, hide_filenames=hide_filenames)
        if include_fingerprints
        else None
    )
    face_summary = (
        extract_safe_face_match_summary(current_face_job, hide_filenames=hide_filenames)
        if include_face_match
        else None
    )

    templates = generate_templates(
        urls=urls,
        site_name=site_clean,
        discovered_at=discovered_clean,
        content_type=content_type,
        uploader_account=uploader_clean,
        notes=notes_clean,
        fp_export=fp_export,
        fp_match=fp_match_summary,
        face_summary=face_summary,
        dns_results=dns_results,
    )

    return {
        "schema_version": "offline-complaint-pack/1.0",
        "draft_notice": "草稿，送出前請確認（DRAFT — PLEASE REVIEW BEFORE SENDING）",
        "generated_at": generated_at,
        "privacy_guarantees": {
            "offline_generation": True,
            "uses_llm_or_third_party_api": False,
            "contains_raw_images_or_videos": False,
            "contains_thumbnails": False,
            "contains_face_embeddings": False,
            "filenames_hidden": bool(hide_filenames),
            "dns_lookup_performed": bool(run_dns_lookup),
            "origin_bypass_attempted": False,
        },
        "incident": {
            "site_name": site_clean,
            "urls": urls,
            "discovered_at": discovered_clean,
            "content_type": content_type,
            "content_type_label_zh": CONTENT_TYPE_LABELS[content_type][0],
            "content_type_label_en": CONTENT_TYPE_LABELS[content_type][1],
            "uploader_account": uploader_clean,
            "notes": notes_clean,
        },
        "fingerprints": fp_export,
        "fingerprint_match": fp_match_summary,
        "face_match": face_summary,
        "dns_cdn_checks": dns_results,
        "official_links": {
            "mohw_siarc": MOHW_SIARC_URL,
            "iwin": IWIN_URL,
            "stopncii_create": STOPNCII_CREATE_URL,
            "stopncii_faq": STOPNCII_FAQ_URL,
            "ncmec_takeitdown": NCMEC_TAKEITDOWN_URL,
            "cloudflare_abuse": CLOUDFLARE_ABUSE_URL,
        },
        "templates": templates,
    }


def render_complaint_pack_html(pack: dict[str, Any]) -> str:
    """產出自包含離線 HTML 檢視與列印頁（沿用 D 款溫和支持風格，不載入任何外部資源）。"""
    esc = html.escape
    inc = pack["incident"]
    priv = pack["privacy_guarantees"]
    urls = inc["urls"]
    fp_data = pack.get("fingerprints")
    face_data = pack.get("face_match")
    dns_list = pack.get("dns_cdn_checks") or []

    url_items_html = (
        "".join(f"<li><code>{esc(u['url'])}</code></li>" for u in urls)
        if urls
        else "<li><em>未填寫（送出前請自行補上涉案網址）</em></li>"
    )

    if fp_data and fp_data.get("items"):
        fp_rows = []
        for it in fp_data["items"]:
            if it["media_type"] == "image":
                fp_rows.append(
                    f"<tr><td>{esc(it['label'])}</td><td>PDQ</td><td>{it['quality']}</td>"
                    f"<td><code>{esc(it['pdq_hex'])}</code></td></tr>"
                )
            else:
                frames = it.get("frames") or []
                fp_rows.append(
                    f"<tr><td>{esc(it['label'])}</td><td>vPDQ（{len(frames)} 幀）</td><td>{it['quality']}</td>"
                    f"<td><code>{esc(frames[0]['pdq_hex']) if frames else ''}</code> …（完整序列見 JSON）</td></tr>"
                )
        fp_html = (
            "<table><thead><tr><th>項目</th><th>演算法</th><th>品質</th><th>雜湊摘要（256-bit hex）</th></tr></thead>"
            f"<tbody>{''.join(fp_rows)}</tbody></table>"
        )
    else:
        fp_html = "<p class='muted'>未附本機指紋資料。</p>"

    if face_data and face_data.get("segments"):
        seg_rows = []
        for seg in face_data["segments"]:
            seg_rows.append(
                f"<tr><td>#{seg['index']}</td><td>{esc(_fmt_sec(seg['start_s']))} – {esc(_fmt_sec(seg['end_s']))}</td>"
                f"<td>{esc(_fmt_sec(seg['peak_s']))}</td><td>{seg['max_similarity']:.3f}</td>"
                f"<td>{seg['median_similarity']:.3f}</td><td>{esc(seg['level_label'])}</td></tr>"
            )
        face_html = (
            f"<p class='muted'>來源：{esc(face_data['source_label'])} · 時長 {face_data['duration_s']} 秒 · "
            f"{esc(face_data['disclaimer'])}</p>"
            "<table><thead><tr><th>片段</th><th>起訖時間</th><th>峰值</th><th>最高相似度</th><th>中位相似度</th><th>等級</th></tr></thead>"
            f"<tbody>{''.join(seg_rows)}</tbody></table>"
        )
    else:
        face_html = "<p class='muted'>未附人臉比對時間段。</p>"
    if face_data:
        face_html = f"<p class='muted'>已排除 {face_data.get('excluded_segment_count', 0)} 段片段。</p>" + face_html

    if dns_list:
        dns_rows = []
        for d in dns_list:
            ips = ", ".join(d["ips"]) if d["ips"] else "無解析紀錄"
            cdn = d["cdn_detected"] or "未辨識為常見 CDN"
            cf_link = (
                f"<br/><a href='{CLOUDFLARE_ABUSE_URL}' target='_blank' rel='noopener noreferrer'>Cloudflare 官方 Abuse 表單</a>"
                if d.get("is_cloudflare")
                else ""
            )
            dns_rows.append(
                f"<tr><td><code>{esc(d['hostname'])}</code></td><td><code>{esc(ips)}</code></td>"
                f"<td>{esc(cdn)}{cf_link}</td><td>{esc(d.get('note') or d.get('error') or '')}</td></tr>"
            )
        dns_html = (
            "<table><thead><tr><th>網域</th><th>系統 DNS 解析 IP</th><th>CDN 辨識</th><th>說明（不做穿透）</th></tr></thead>"
            f"<tbody>{''.join(dns_rows)}</tbody></table>"
        )
    else:
        dns_html = "<p class='muted'>未執行本機 DNS／CDN 查詢（完全離線產生）。</p>"

    tpl_sections = []
    for tpl in pack["templates"]:
        tpl_sections.append(
            f"<section class='card'>"
            f"<div class='card-head'><h2>{esc(tpl['title'])}</h2>"
            f"<span class='draft-pill'>{esc(tpl['badge'])}</span></div>"
            f"<p class='muted'>官方入口：<a href='{esc(tpl['portal_url'])}' target='_blank' rel='noopener noreferrer'>{esc(tpl['portal_url'])}</a> · 純文字檔：<code>templates/{esc(tpl['filename'])}</code></p>"
            f"<pre>{esc(tpl['content'])}</pre>"
            f"</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-Hant-TW">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>離線申訴包｜草稿，送出前請確認</title>
  <style>
    :root {{
      --bg-page: #F8F6F0; --bg-card: #FFFEFA; --bg-hero: #E8EFE5;
      --border-hero: #D8E3D6; --border: #DEDCD2; --accent: #236350;
      --text-main: #263C33; --text-body: #40584B; --text-muted: #52685C;
      --suspect-bg: #F6E9CD; --suspect-fg: #785218;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px 18px 48px; background: var(--bg-page); color: var(--text-main);
      font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Noto Sans TC", "Microsoft JhengHei", sans-serif;
      line-height: 1.6;
    }}
    main {{ max-width: 1020px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
    .hero {{
      background: var(--bg-hero); border: 1px solid var(--border-hero); border-radius: 20px; padding: 22px 26px;
    }}
    .hero h1 {{ margin: 0 0 8px; font-size: 28px; }}
    .draft-pill {{
      display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 12px; font-weight: 700;
      background: var(--suspect-bg); color: var(--suspect-fg);
    }}
    .card {{
      background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px; padding: 20px 22px;
    }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }}
    h2 {{ margin: 0; font-size: 18px; color: var(--text-main); }}
    .muted {{ color: var(--text-muted); font-size: 13px; margin: 4px 0 12px; }}
    a {{ color: var(--accent); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-top: 1px solid var(--border); vertical-align: top; word-break: break-word; }}
    th {{ background: #F7F7EF; font-weight: 700; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; background: #F4F5EE; padding: 1px 5px; border-radius: 4px; }}
    pre {{
      white-space: pre-wrap; word-break: break-word; background: #F7F7EF; border: 1px solid var(--border);
      border-radius: 10px; padding: 14px 16px; font-size: 12.5px; line-height: 1.55; margin: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, "PingFang TC", monospace;
    }}
    .kv {{ display: grid; grid-template-columns: 160px 1fr; gap: 6px 12px; font-size: 13.5px; }}
    .kv dt {{ color: var(--text-muted); font-weight: 600; }}
    .kv dd {{ margin: 0; }}
    @media print {{
      body {{ background: #fff; padding: 0; }}
      .card {{ break-inside: avoid; border-color: #ccc; }}
    }}
  </style>
</head>
<body>
  <main>
    <header class="hero">
      <span class="draft-pill">{esc(pack['draft_notice'])}</span>
      <h1>離線申訴包（本機研究與通報輔助）</h1>
      <p class="muted">產生時間（UTC）：{esc(pack['generated_at'])} · 不含任何原始影像、縮圖或人臉特徵向量 · 檔名隱藏：{"是" if priv['filenames_hidden'] else "否"} · 未使用任何 LLM 或第三方 API</p>
      <p class="muted">提示：可直接以瀏覽器列印功能（⌘P）存成 PDF，或開啟壓縮檔內 <code>templates/</code> 資料夾複製純文字草稿。</p>
    </header>

    <section class="card">
      <div class="card-head"><h2>案件與發現紀錄</h2></div>
      <dl class="kv">
        <dt>網站／平台名稱</dt><dd>{esc(inc['site_name'] or '未填寫')}</dd>
        <dt>發現時間</dt><dd>{esc(inc['discovered_at'])}</dd>
        <dt>內容類型</dt><dd>{esc(inc['content_type_label_zh'])}（{esc(inc['content_type_label_en'])}）</dd>
        <dt>發布者帳號／代號</dt><dd>{esc(inc['uploader_account'] or '未填寫')}</dd>
        <dt>補充說明</dt><dd>{esc(inc['notes'] or '無')}</dd>
        <dt>涉案網址</dt><dd><ul style="margin:0;padding-left:18px;">{url_items_html}</ul></dd>
      </dl>
    </section>

    <section class="card">
      <div class="card-head"><h2>本機指紋（PDQ／vPDQ）</h2></div>
      {fp_html}
    </section>

    <section class="card">
      <div class="card-head"><h2>本機人臉比對時間段與相似度</h2></div>
      {face_html}
    </section>

    <section class="card">
      <div class="card-head"><h2>本機系統 DNS／CDN 查詢結果</h2></div>
      {dns_html}
    </section>

    {''.join(tpl_sections)}
  </main>
</body>
</html>
"""


_FORBIDDEN_LOCAL_FEATURE_KEYS = {"local_features", "photo_orb_features", "orb_local_features"}


def _contains_local_features(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(_FORBIDDEN_LOCAL_FEATURE_KEYS & value.keys()) or any(
            _contains_local_features(item) for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_local_features(item) for item in value)
    return False


def build_complaint_pack_zip_bytes(pack: dict[str, Any]) -> bytes:
    """將離線申訴包打包為 ZIP 位元組（僅含 HTML、JSON 與純文字範本，絕不含任何影像或縮圖）。"""
    if _contains_local_features(pack):
        raise ValueError("申訴包只能包含 PDQ／vPDQ 雜湊與命中摘要，局部特徵須留在本機。")
    buf = io.BytesIO()
    priv = pack["privacy_guarantees"]
    checklist = (
        "離線申訴包隱私檢核聲明\n"
        "========================\n"
        f"產生時間（UTC）：{pack['generated_at']}\n"
        f"草稿提醒：{pack['draft_notice']}\n"
        f"- 原始影像／影片：無（false）\n"
        f"- 縮圖：無（false）\n"
        f"- 人臉特徵向量（embedding）：無（false）\n"
        "- 局部 ORB 描述值與座標只留本機，不隨申訴包外傳。指紋僅附 PDQ／vPDQ 雜湊與命中摘要。\n"
        f"- 本機檔名隱藏：{'是' if priv['filenames_hidden'] else '否'}\n"
        f"- 使用第三方 LLM／外部 API：否（false）\n"
        f"- 本機系統 DNS／CDN 解析：{'是（未連線網頁、未做穿透）' if priv['dns_lookup_performed'] else '否（完全離線）'}\n\n"
        "檔案清單：\n"
        "- index.html：自包含離線檢視與列印頁（可用瀏覽器列印存成 PDF）\n"
        "- complaint_pack.json：完整結構化申訴資料\n"
        "- templates/*.txt：四份繁中＋英文申訴草稿與 StopNCII 指引\n"
        "- fingerprints_pdq_vpdq.json（若有）：純雜湊指紋 JSON\n"
    )
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("index.html", render_complaint_pack_html(pack).encode("utf-8"))
        zf.writestr("complaint_pack.json", json.dumps(pack, ensure_ascii=False, indent=2).encode("utf-8"))
        zf.writestr("PRIVACY_CHECKLIST.txt", checklist.encode("utf-8"))
        if pack.get("fingerprints"):
            zf.writestr(
                "fingerprints_pdq_vpdq.json",
                json.dumps(pack["fingerprints"], ensure_ascii=False, indent=2).encode("utf-8"),
            )
        for tpl in pack["templates"]:
            zf.writestr(f"templates/{tpl['filename']}", tpl["content"].encode("utf-8"))
    return buf.getvalue()
