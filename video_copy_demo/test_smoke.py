"""課堂 Demo 的最小煙霧測試，不需要任何私密影片。"""
import tempfile
from pathlib import Path
import cv2
import numpy as np
from app import create_variant, read_video, extract_features, pairwise_similarity, temporal_match


def create_sample(output, different=False):
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240))
    if not writer.isOpened():
        raise RuntimeError("無法建立測試影片；請確認系統有 MP4 編碼器。")
    for k in range(225):
        randomizer = np.random.default_rng(k // 15 + 12)
        frame = randomizer.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        frame = cv2.GaussianBlur(frame, (39, 39), 0)
        x = int(30 + k / 225 * 220)
        y = int(70 + 30 * np.sin(k / 13))
        if different:
            frame = 255 - frame
            x = int(270 - k / 225 * 220)
        color = (255, 255, 255) if not different else (50, 50, 50)
        cv2.rectangle(frame, (x, y), (x + 35, y + 40), color, -1)
        cv2.putText(frame, str(k // 15), (14, 225), cv2.FONT_HERSHEY_SIMPLEX,
                    2, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()


def compare(reference, query):
    ref_times, ref_frames, _ = read_video(str(reference))
    query_times, query_frames, _ = read_video(str(query))
    ref_f = extract_features(ref_frames, "pHash")
    query_f = extract_features(query_frames, "pHash")
    similarity = pairwise_similarity(ref_f, query_f, "pHash")
    return temporal_match(ref_times, query_times, similarity, 0.82, 1.0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        reference = root / "reference.mp4"
        unrelated = root / "unrelated.mp4"
        create_sample(reference)
        create_sample(unrelated, different=True)
        for version in ["強力壓縮", "降低解析度", "截取中間 5 秒"]:
            generated = create_variant(str(reference), version)
            result = compare(reference, generated)
            assert result is not None, f"未辨識到：{version}"
            print(f"通過：{version}，連續匹配 {len(result['pairs'])} 幀，相似度 {result['mean']:.3f}")
        assert compare(reference, unrelated) is None, "不相關影片出現誤判"
        print("通過：不相關影片未被誤判")
