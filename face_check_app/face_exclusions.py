"""本機人臉比對的排除與確認紀錄，以及片段分區。"""

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine import _merge_spans


@dataclass(frozen=True)
class SegmentDecision:
    kind: str
    start_s: float
    end_s: float
    photo_hashes: frozenset[str]


class SegmentDecisionStore:
    def __init__(self, path: Path):
        self.path = path

    @staticmethod
    def _read(
        connection: sqlite3.Connection, video_hash: str, photo_hashes: frozenset[str]
    ) -> tuple[SegmentDecision, ...]:
        rows = connection.execute(
            "SELECT kind, start_s, end_s, photos FROM decisions WHERE video = ?", (video_hash,)
        )
        decisions = [
            SegmentDecision(kind, start, end, frozenset(json.loads(photos)))
            for kind, start, end, photos in rows
        ]
        return tuple(mark for mark in decisions if mark.photo_hashes & photo_hashes)

    def read(self, video_hash: str, photo_hashes: frozenset[str]) -> tuple[SegmentDecision, ...]:
        if not photo_hashes or not self.path.exists():
            return ()
        with closing(sqlite3.connect(self.path)) as connection:
            return self._read(connection, video_hash, photo_hashes)

    def update(
        self,
        video_hash: str,
        photo_hashes: frozenset[str],
        additions: set[SegmentDecision],
        removals: set[SegmentDecision],
    ) -> tuple[SegmentDecision, ...]:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))

        def row(mark: SegmentDecision) -> tuple:
            return (video_hash, mark.kind, mark.start_s, mark.end_s, json.dumps(sorted(mark.photo_hashes)))

        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS decisions (
                    video TEXT, kind TEXT, start_s REAL, end_s REAL, photos TEXT,
                    PRIMARY KEY (video, kind, start_s, end_s, photos)
                )
            """)
            connection.executemany(
                "DELETE FROM decisions WHERE video = ? AND kind = ? AND start_s = ? AND end_s = ? AND photos = ?",
                map(row, removals),
            )
            connection.executemany("INSERT OR IGNORE INTO decisions VALUES (?, ?, ?, ?, ?)", map(row, additions))
            return self._read(connection, video_hash, photo_hashes)


def segment_key(segment: dict[str, Any]) -> str:
    # seg_001 這類顯示編號會在門檻變動時重編，不能拿來保存排除標記。
    return f"{segment['track_id']}:{segment['start_s']}:{segment['end_s']}"


def decision_matches(job: dict[str, Any], mark: SegmentDecision, segment: dict[str, Any]) -> bool:
    tracks = job.get("decision_tracks", {}).get(mark)
    if tracks is not None and segment["track_id"] not in tracks:
        return False
    start, end = segment["start_s"], segment["end_s"]
    overlap = min(end, mark.end_s) - max(start, mark.start_s)
    # 只容許浮點運算誤差。80% 以這次片段的長度為分母。
    return overlap > 0 and overlap + 1e-9 >= 0.8 * (end - start)


def partition_segments(
    job: dict[str, Any],
    segments: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    marked = job.get("excluded_segment_keys", ())
    exclusions = [mark for mark in job.get("segment_decisions", ()) if mark.kind == "exclude"]
    kept, excluded = [], []
    for segment in segments:
        is_excluded = segment_key(segment) in marked or any(
            decision_matches(job, mark, segment) for mark in exclusions
        )
        (excluded if is_excluded else kept).append(segment)
    return kept, excluded


def classify_segments(
    job: dict[str, Any], hits: list[dict[str, Any]], reviews: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    kept, excluded = partition_segments(job, hits + reviews)
    confirmations = [mark for mark in job.get("segment_decisions", ()) if mark.kind == "confirm"]
    # 重開後只靠時間比對。多條待複核軌跡同時符合時，留待人工確認。
    confirmed = set()
    for mark in confirmations:
        candidates = [seg for seg in reviews if decision_matches(job, mark, seg)]
        if mark in job.get("decision_tracks", {}) or len({seg["track_id"] for seg in candidates}) == 1:
            confirmed.update(segment_key(seg) for seg in candidates)
    visible_hits, pending = [], []
    for segment in kept:
        if segment_key(segment) in confirmed:
            segment = {**segment, "level": "confirmed", "level_label": "已確認是我"}
        (pending if segment["level"] == "review" else visible_hits).append(segment)
    visible_hits.sort(key=lambda seg: (seg["start_s"], -seg["max_sim"]))
    return visible_hits, pending, excluded


def bands_for_segments(segments: list[dict[str, Any]]) -> dict[str, list[dict[str, float]]]:
    return {
        "suspect": _merge_spans([(s["start_s"], s["end_s"]) for s in segments]),
        "high": _merge_spans([(s["start_s"], s["end_s"]) for s in segments if s["level"] == "high"]),
    }
