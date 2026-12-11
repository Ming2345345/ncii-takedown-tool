"""用 PyAV 解影格、pdqhash 算指紋；由 fingerprint.py 開子行程執行。

PyAV 和 OpenCV 各自內附一份 FFmpeg，放在同一個行程會互相干擾，所以本檔不載入 cv2。

取樣、縮放與時間點的算法比照 Meta vpdq 0.2.5 的 filehasher.cpp，
讓以前存下的影片指紋可以繼續比對：
- 依解碼順序每 int(間隔 × 平均幀率) 幀取一幀，時間點＝幀號 ÷ 幀率。
- 原尺寸轉 RGB24（SWS_AREA、BT.601），不套用影片的旋轉資訊。

用法：python video_hash.py 影片路徑 取樣間隔秒數 → 在標準輸出印出 JSON。
"""
from __future__ import annotations

import json
import sys

import av
import numpy as np
import pdqhash

# 只開本機的一般影片容器，擋掉可能引用遠端媒體的播放清單
OPEN_OPTIONS = {"protocol_whitelist": "file", "format_whitelist": "mov,matroska,webm,avi"}


def hash_video(path: str, seconds_per_hash: float) -> dict:
    with av.open(path, options=OPEN_OPTIONS, metadata_errors="replace") as container:
        if not container.streams.video:
            raise ValueError("找不到影片影格。")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.base_rate or 0)
        if fps <= 0:
            raise ValueError("讀不到影片幀率。")
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            duration = None

        stream.codec_context.thread_count = 0
        stream.codec_context.thread_type = "SLICE"
        step = int(seconds_per_hash * fps) or 1
        frames = []
        for number, frame in enumerate(container.decode(stream)):
            if number % step:
                continue
            rgb = frame.reformat(
                format="rgb24", interpolation="AREA",
                src_colorspace="ITU601", dst_colorspace="ITU601",
            ).to_ndarray()
            bits, quality = pdqhash.compute(np.ascontiguousarray(rgb))
            frames.append({
                "frame_number": number,
                "timestamp_s": round(float(np.float32(number) / np.float32(fps)), 3),
                "quality": int(quality),
                "pdq_hex": np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes().hex(),
            })
    return {"fps": fps, "duration": duration, "frames": frames}


if __name__ == "__main__":
    print(json.dumps(hash_video(sys.argv[1], float(sys.argv[2]))))
