"""瀏覽器播放用的 H.264 預覽檔。

4K／HEVC 原檔在瀏覽器裡拖曳時間軸常常很慢，所以另做一份較小、關鍵影格很密的
預覽檔給播放器用。分析、匯出一律仍用原檔。預覽檔放在影片暫存資料夾，
跟原檔一起被刪除。臉框座標是 0–1 的比例值，預覽只等比縮小，所以對得上。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

PREVIEW_LONG_SIDE = 1280


def _tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for folder in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = Path(folder) / name
        if candidate.is_file():
            return str(candidate)
    return None


class PreviewTask:
    """一支影片的預覽狀態。status：preparing｜ready｜none（原檔即可）｜failed。"""

    def __init__(self, source: Path) -> None:
        self.source = source
        self.output = source.with_name(f"preview_{source.stem}.mp4")
        self.status = "preparing"
        self.progress = 0
        self.elapsed_s: float | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._cancelled = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="face-check-preview")
        self._thread.start()

    def public(self) -> dict[str, Any]:
        return {"status": self.status, "progress": self.progress, "elapsed_s": self.elapsed_s}

    def playback_path(self) -> Path:
        return self.output if self.status == "ready" else self.source

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        try:
            self.status = self._make()
        except Exception as exc:  # 預覽失敗不影響比對，播放器退回原檔
            print(f"預覽檔製作失敗：{type(exc).__name__}", flush=True)
            self.status = "failed"
        finally:
            if self.status != "ready":
                self.output.with_suffix(".part.mp4").unlink(missing_ok=True)

    def _make(self) -> str:
        ffmpeg, ffprobe = _tool("ffmpeg"), _tool("ffprobe")
        if not ffmpeg or not ffprobe:
            return "failed"
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height,pix_fmt:format=duration", "-of", "json", str(self.source)],
            capture_output=True, text=True, timeout=60, check=True,
        )
        info = json.loads(probe.stdout)
        stream = info["streams"][0]
        if (
            self.source.suffix.lower() in {".mp4", ".m4v", ".mov"}
            and stream.get("codec_name") == "h264"
            and stream.get("pix_fmt") in {"yuv420p", "yuvj420p"}
            and max(int(stream.get("width", 0)), int(stream.get("height", 0))) <= PREVIEW_LONG_SIDE
        ):
            return "none"
        duration = float(info.get("format", {}).get("duration") or 0.0)
        side = PREVIEW_LONG_SIDE
        scale = (
            f"scale=w='if(gte(iw,ih),min({side},iw),-2)':h='if(gte(iw,ih),-2,min({side},ih))',"
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"
        )
        part = self.output.with_suffix(".part.mp4")
        started = time.monotonic()
        # Mac 先用硬體編解碼；不行或其他系統就用軟體編碼
        mac = sys.platform == "darwin"
        encoders = [["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]]
        if mac:
            encoders.insert(0, ["-c:v", "h264_videotoolbox", "-b:v", "5M"])
        hwaccel = ["-hwaccel", "videotoolbox"] if mac else []
        for encoder in encoders:
            cmd = [
                ffmpeg, "-nostdin", "-v", "quiet", "-y", *hwaccel, "-i", str(self.source),
                "-map", "0:v:0", "-map", "0:a:0?", "-vf", scale, "-fps_mode", "passthrough",
                *encoder, "-g", "15", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(part),
            ]
            with self._lock:
                if self._cancelled:
                    return "failed"
                self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for line in self._proc.stdout:
                key, _, value = line.strip().partition("=")
                if key == "out_time_us" and duration > 0 and value.isdigit():
                    self.progress = max(self.progress, min(99, int(int(value) / 10000 / duration)))
            if self._proc.wait() == 0 and not self._cancelled:
                os.chmod(part, 0o600)
                part.replace(self.output)
                self.progress = 100
                self.elapsed_s = round(time.monotonic() - started, 1)
                return "ready"
        return "failed"
