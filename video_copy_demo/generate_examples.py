"""產生可隨 Demo 分發的合成照片與 H.264 影片，不含真實人物。"""
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def scene(second, unrelated=False):
    pixels = np.random.default_rng(100 + second).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    image = Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(12))
    draw = ImageDraw.Draw(image)
    x = 20 + second * 25
    draw.rectangle((x, 30, x + 45, 100), fill=(240, 50, 50))
    draw.ellipse((220 - second * 20, 130, 280 - second * 20, 200), fill=(20, 220, 240))
    draw.text((12, 220), f"SYNTHETIC DEMO - {second}s", fill="white")
    return ImageOps.invert(image) if unrelated else image


def main():
    root = Path(__file__).resolve().parent / "examples"
    root.mkdir(exist_ok=True)
    scene(0).save(root / "reference.png")
    scene(0).save(root / "compressed.jpg", quality=12)
    scene(0, True).save(root / "unrelated.png")
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    for name, unrelated, crf in (("reference.mp4", False, "18"),
                                 ("compressed.mp4", False, "38"),
                                 ("unrelated.mp4", True, "18")):
        output = root / name
        if output.is_file():
            continue
        payload = b"".join(np.asarray(scene(k // 15, unrelated)).tobytes() for k in range(120))
        subprocess.run([executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x240", "-r", "15",
                        "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", crf,
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
                       input=payload, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Save the decoded frame, so the example tests image/video matching rather than rendering differences.
    import cv2
    capture = cv2.VideoCapture(str(root / "reference.mp4"))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, 3000)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("無法讀取合成範例的第 3 秒影格。")
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(root / "snapshot.png")
    finally:
        capture.release()
    print(f"合成範例已準備：{root}")


if __name__ == "__main__":
    main()
