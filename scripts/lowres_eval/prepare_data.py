#!/usr/bin/env python3
"""從 DFDC part_00 抽出少量影片並製作 480p／360p 降畫質測試集（含標準與小臉兩組）。

用法：
    /Users/ming/Desktop/性影像追蹤/face_check_app/.venv/bin/python scripts/lowres_eval/prepare_data.py

規則：
- 不整包解壓 dfdc_train_part_00.zip，只取出需要的 24 支到系統暫存區轉檔後刪暫存原檔。
- 降畫質成品一律存到專案外 ~/Desktop/性影像追蹤_測試/lowres_preprocess_20261213/，各組獨立子資料夾，保留不刪。
- 不讀取任何本人照片；替身樣板來自 DFDC 獨立 720p 影片（uprwuohbwx.mp4）與 err_eval 既有的 100 個 LFW 替身樣板。
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ZIP_PATH = Path.home() / "Downloads" / "dfdc_train_part_00.zip"
ZIP_PREFIX = "dfdc_train_part_0/"
ERR_CACHE = Path.home() / "Datasets" / "err_eval_cache" / "dfdc"
OUT_ROOT = Path.home() / "Desktop" / "性影像追蹤_測試" / "lowres_preprocess_20261213"
SCRIPT_DIR = Path(__file__).resolve().parent

TEMPLATE_VIDEO = "uprwuohbwx.mp4"
N_REAL = 16
N_FAKE = 8


def build_actor_template() -> np.ndarray:
    d = np.load(ERR_CACHE / f"{Path(TEMPLATE_VIDEO).stem}_720.npz")
    emb = d["emb"].astype(np.float32)
    idx = np.linspace(0, len(emb) - 1, 6, dtype=int)
    tmpl = emb[idx].mean(axis=0)
    tmpl /= max(float(np.linalg.norm(tmpl)), 1e-12)
    return tmpl.astype(np.float32)


def select_videos(tmpl: np.ndarray) -> list[dict]:
    with zipfile.ZipFile(ZIP_PATH) as zf:
        meta = json.loads(zf.read(ZIP_PREFIX + "metadata.json"))

    reals = []
    fakes = []
    for name, info in sorted(meta.items()):
        if not name.endswith(".mp4") or name == TEMPLATE_VIDEO:
            continue
        p = ERR_CACHE / f"{Path(name).stem}_720.npz"
        if not p.exists():
            continue
        d = np.load(p)
        emb = d["emb"].astype(np.float32)
        box = d["box"].astype(np.float32)
        tid = d["tid"]
        if len(emb) == 0:
            continue
        bw = float(np.median(box[:, 2] - box[:, 0]))
        sims = emb @ tmpl
        best_vote = -1.0
        for t in np.unique(tid):
            m = tid == t
            if m.sum() >= 3:
                s = np.sort(sims[m])
                k = int(np.ceil(0.10 * len(s) - 1e-12))
                best_vote = max(best_vote, float(s[-k]))
        lbl = info.get("label", "")
        rec = {
            "video": name,
            "stem": Path(name).stem,
            "dfdc_label": lbl,
            "median_bw_720": round(bw, 2),
            "vote_sim_720": round(best_vote, 4),
        }
        if lbl == "REAL":
            reals.append(rec)
        elif lbl == "FAKE" and 0.30 <= best_vote <= 0.45:
            fakes.append(rec)

    # 取 720p 臉最小的 16 支 REAL 與臉最小的 8 支中度相似 FAKE
    reals.sort(key=lambda r: (r["median_bw_720"], r["video"]))
    fakes.sort(key=lambda r: (r["median_bw_720"], r["vote_sim_720"], r["video"]))
    selected = reals[:N_REAL] + fakes[:N_FAKE]
    for i, item in enumerate(selected):
        # 給小臉組固定的畫面位置偏移（避免全部正中央，能測切塊邊界）
        pos_grid = [
            (0.25, 0.25), (0.50, 0.25), (0.75, 0.25),
            (0.25, 0.50), (0.50, 0.50), (0.75, 0.50),
            (0.25, 0.75), (0.50, 0.75), (0.75, 0.75),
        ]
        px, py = pos_grid[i % len(pos_grid)]
        item["smallface_rel_pos"] = [px, py]
    return selected


def run_ffmpeg(args: list[str]) -> None:
    res = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg 失敗：{res.stderr.strip()}")


def transcode_one(src: Path, item: dict) -> None:
    stem = item["stem"]
    px, py = item["smallface_rel_pos"]

    # 1. std_480p: 480p CRF 28
    out_std480 = OUT_ROOT / "std_480p" / f"{stem}.mp4"
    if not out_std480.exists():
        run_ffmpeg([
            "-i", str(src),
            "-vf", "scale='if(gte(iw,ih),-2,480)':'if(gte(iw,ih),480,-2)'",
            "-c:v", "libx264", "-crf", "28", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-an", str(out_std480),
        ])

    # 2. std_360p: 360p CRF 35
    out_std360 = OUT_ROOT / "std_360p" / f"{stem}.mp4"
    if not out_std360.exists():
        run_ffmpeg([
            "-i", str(src),
            "-vf", "scale='if(gte(iw,ih),-2,360)':'if(gte(iw,ih),360,-2)'",
            "-c:v", "libx264", "-crf", "35", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-an", str(out_std360),
        ])

    # 3. smallface_480p: 人物縮小到原 480p 的 0.45 倍（臉寬約 19-25px），置於 854x480 畫面，CRF 28
    out_sf480 = OUT_ROOT / "smallface_480p" / f"{stem}.mp4"
    if not out_sf480.exists():
        vf = (
            f"scale=384:216:force_original_aspect_ratio=decrease,"
            f"pad=854:480:(ow-iw)*{px:.2f}:(oh-ih)*{py:.2f}:color=0x181818"
        )
        run_ffmpeg([
            "-i", str(src), "-vf", vf,
            "-c:v", "libx264", "-crf", "28", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-an", str(out_sf480),
        ])

    # 4. smallface_360p: 人物縮小到原 360p 的 0.45 倍（臉寬約 14-19px），置於 640x360 畫面，CRF 35
    out_sf360 = OUT_ROOT / "smallface_360p" / f"{stem}.mp4"
    if not out_sf360.exists():
        vf = (
            f"scale=288:162:force_original_aspect_ratio=decrease,"
            f"pad=640:360:(ow-iw)*{px:.2f}:(oh-ih)*{py:.2f}:color=0x181818"
        )
        run_ffmpeg([
            "-i", str(src), "-vf", vf,
            "-c:v", "libx264", "-crf", "35", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-an", str(out_sf360),
        ])


def main() -> None:
    for sub in ("std_480p", "std_360p", "smallface_480p", "smallface_360p"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    tmpl = build_actor_template()
    selected = select_videos(tmpl)
    manifest = {
        "source_zip": str(ZIP_PATH),
        "template_video": TEMPLATE_VIDEO,
        "out_root": str(OUT_ROOT),
        "n_videos": len(selected),
        "n_real": sum(1 for x in selected if x["dfdc_label"] == "REAL"),
        "n_fake": sum(1 for x in selected if x["dfdc_label"] == "FAKE"),
        "subsets": {
            "std_480p": "480p H.264 CRF 28（原構圖）",
            "std_360p": "360p H.264 CRF 35（原構圖）",
            "smallface_480p": "854x480 H.264 CRF 28（0.45x 小臉遠景模擬，臉寬約 19-25px）",
            "smallface_360p": "640x360 H.264 CRF 35（0.45x 小臉遠景模擬，臉寬約 14-19px）",
        },
        "videos": selected,
    }

    with tempfile.TemporaryDirectory(prefix="lowres_eval_src_") as tmp_str:
        tmp = Path(tmp_str)
        extracted: list[tuple[Path, dict]] = []
        with zipfile.ZipFile(ZIP_PATH) as zf:
            for item in selected:
                src = tmp / item["video"]
                with zf.open(ZIP_PREFIX + item["video"]) as fin, open(src, "wb") as fout:
                    while True:
                        buf = fin.read(1 << 20)
                        if not buf:
                            break
                        fout.write(buf)
                extracted.append((src, item))

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(transcode_one, src, item) for src, item in extracted]
            for f in futs:
                f.result()

    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (OUT_ROOT / "manifest.json").write_text(text, encoding="utf-8")
    (SCRIPT_DIR / "manifest.json").write_text(text, encoding="utf-8")
    print(f"完成：{len(selected)} 支影片 × 4 組降畫質，存於 {OUT_ROOT}")


if __name__ == "__main__":
    main()
