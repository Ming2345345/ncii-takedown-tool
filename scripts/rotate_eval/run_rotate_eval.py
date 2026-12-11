"""小角度歪斜補救驗證：各角度命中率、無關照片／影片誤命中前後對照、耗時前後對照。

用法（在專案根目錄）：
    face_check_app/.venv/bin/python scripts/rotate_eval/run_rotate_eval.py

- 「改動前」：face_check_app/.backup_rotate/fingerprint.py（備份的舊版程式）。
- 「改動後（關閉）」：新版 allow_small_rotation=False。
- 「改動後（開啟）」：新版預設（容許小角度歪斜，上限 12°）。
- 已知指紋庫一律用「舊版程式」建立，驗證舊 JSON 不需重建即可使用。
- FairFace 照片直接從 zip 讀進記憶體；因比對 API 需要檔案路徑，處理時暫存到系統暫存資料夾，結束即刪除。
- 不使用 ~/Desktop/本人照片/。
"""

from __future__ import annotations

import importlib.util
import io
import json
import random
import statistics
import sys
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import local_config
APP = ROOT / "face_check_app"
sys.path.insert(0, str(APP))

import fingerprint as new_fp  # noqa: E402

spec = importlib.util.spec_from_file_location("fingerprint_old", APP / ".backup_rotate" / "fingerprint.py")
old_fp = importlib.util.module_from_spec(spec)
sys.modules["fingerprint_old"] = old_fp
spec.loader.exec_module(old_fp)

FAIRFACE_ZIP = Path.home() / "Datasets/fairface/fairface-img-margin125-trainval.zip"
OUT = ROOT / "results" / "rotate_validation"
MV_SOURCE = local_config.get_path("PUBLIC_MV_PATH", "~/Downloads/public_mv.mp4")
ANGLES = (2, 3, 5, 7, 8, 10, 12, 15)
SEED = 20261203


def rotate_pil(img: Image.Image, angle: float) -> Image.Image:
    # 與自我測試 _rotate_small 相同：不擴張畫布，角落填深色
    return img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(24, 24, 24))


def load_fairface(n_total: int) -> list[tuple[str, Image.Image]]:
    rng = random.Random(SEED)
    with zipfile.ZipFile(FAIRFACE_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith("val/") and n.endswith(".jpg"))
        picked = rng.sample(names, n_total)
        out = []
        for name in picked:
            img = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
            img.load()
            out.append((name, img))
    return out


def synthetic_negative(seed: int, border: bool) -> Image.Image:
    rng = random.Random(seed)
    w, h = rng.choice([(640, 480), (480, 640), (800, 450), (512, 512)])
    arr = np.random.default_rng(seed).integers(0, 255, (h // 16, w // 16, 3), dtype=np.uint8)
    base = Image.fromarray(arr).resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(3))
    draw = ImageDraw.Draw(base)
    for i in range(rng.randrange(10, 40)):
        x, y = rng.randrange(w), rng.randrange(h)
        color = tuple(rng.randrange(256) for _ in range(3))
        bw, bh = rng.randrange(10, w // 3), rng.randrange(10, h // 3)
        shape = i % 3
        if shape == 0:
            draw.ellipse((x, y, x + bw, y + bh), fill=color)
        elif shape == 1:
            draw.rectangle((x, y, x + bw, y + bh), fill=color)
        else:
            draw.line((x, y, x + bw, y + bh), fill=color, width=rng.randrange(2, 12))
    if border:
        pad = rng.randrange(20, 70)
        canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (0, 0, 0))
        canvas.paste(base, (pad, pad))
        base = canvas
    return base


def synthetic_video(path: Path, seed: int) -> None:
    rng = random.Random(seed)
    w, h, fps = 480, 270, 12
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    shapes = [(rng.randrange(w), rng.randrange(h), rng.randrange(-8, 9), rng.randrange(-8, 9),
               tuple(rng.randrange(256) for _ in range(3)), rng.randrange(15, 60)) for _ in range(8)]
    bgs = [tuple(rng.randrange(256) for _ in range(3)) for _ in range(3)]
    for f in range(fps * 3):
        frame = np.zeros((h, w, 3), np.uint8)
        frame[:] = bgs[(f // fps) % len(bgs)]
        for x, y, dx, dy, c, r in shapes:
            cx, cy = (x + dx * f) % w, (y + dy * f) % h
            cv2.circle(frame, (cx, cy), r, c, -1)
            cv2.rectangle(frame, (cx - r, cy + r), (cx + r // 2, cy + 2 * r), c[::-1], -1)
        vw.write(frame)
    vw.release()


def rotate_video(src: Path, dst: Path, angle: float) -> None:
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw = dst.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vw.write(cv2.warpAffine(frame, mat, (w, h), borderValue=(24, 24, 24)))
    cap.release()
    vw.release()
    # 再以 H.264 重新壓縮，模擬轉傳後的畫質損失
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-crf", "26",
                    "-pix_fmt", "yuv420p", str(dst)], check=True)
    raw.unlink()


def run_new(path: Path, bank, rotation: bool):
    t0 = time.perf_counter()
    res = new_fp.match_suspicious_file(path, path.name, bank, allow_small_rotation=rotation)
    return res, time.perf_counter() - t0


def run_old(path: Path, bank):
    t0 = time.perf_counter()
    res = old_fp.match_suspicious_file(path, path.name, bank)
    return res, time.perf_counter() - t0


ID2NAME: dict[str, str] = {}


def hit_names(res) -> list[str]:
    return [ID2NAME.get(c["entry_id"], "?") for c in res["comparisons"] if c["matched"]]


def matched_entry(res, name: str):
    for c in res["comparisons"]:
        if c["matched"] and ID2NAME.get(c["entry_id"]) == name:
            return c
    return None


def summarize_times(xs: list[float]) -> dict:
    if not xs:
        return {}
    xs_sorted = sorted(xs)
    return {
        "n": len(xs),
        "mean_s": round(statistics.mean(xs), 3),
        "median_s": round(statistics.median(xs), 3),
        "p95_s": round(xs_sorted[min(len(xs) - 1, int(0.95 * len(xs)))], 3),
        "max_s": round(max(xs), 3),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"angles": list(ANGLES)}
    faces = load_fairface(20 + 20 + 60)
    pos_faces = faces[:20]
    lib_faces = faces[20:40]
    neg_faces = faces[40:]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ---------- 已知指紋庫（舊版程式建立） ----------
        bank = []
        pos_items: list[tuple[str, Image.Image]] = []
        for i, (name, img) in enumerate(pos_faces):
            if i % 2 == 1:  # 一半裁成 3:4 直式，涵蓋非正方形長寬比
                w, h = img.size
                cw = int(h * 3 / 4)
                img = img.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
            fname = f"pos_{i:02d}.jpg"
            p = tmp / fname
            img.save(p, quality=95)
            pos_items.append((fname, img))
            bank.append(old_fp.build_fingerprint_entry(p, fname))
        for i in range(4):  # 合成橫式圖
            img = synthetic_negative(9000 + i, border=False).resize((640, 400))
            fname = f"pos_syn_{i}.png"
            p = tmp / fname
            img.save(p)
            pos_items.append((fname, img))
            bank.append(old_fp.build_fingerprint_entry(p, fname))
        for i, (name, img) in enumerate(lib_faces):
            fname = f"lib_{i:02d}.jpg"
            p = tmp / fname
            img.save(p, quality=95)
            bank.append(old_fp.build_fingerprint_entry(p, fname))
        # 參考影片：公開 MV 第 60–100 秒片段（demo 的 reference.mp4 畫面太單調、品質不足，無法判定，不適合測歪斜）
        ref_video = tmp / "reference.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", "60", "-t", "40", "-i", str(MV_SOURCE), "-an",
             "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(ref_video)],
            check=True,
        )
        t0 = time.perf_counter()
        bank.append(old_fp.build_fingerprint_entry(ref_video, "reference.mp4"))
        report["reference_video"] = {
            "source": MV_SOURCE.name, "clip": "60s-100s", "build_s": round(time.perf_counter() - t0, 2),
            "fingerprint_count": bank[-1].get("fingerprint_count"), "quality": bank[-1].get("quality"),
        }
        # 舊 JSON 往返
        names = [e["orig_filename"] for e in bank]
        payload = old_fp.export_fingerprints_json(bank, hide_filenames=False)
        bank = new_fp.parse_imported_fingerprints_json(json.loads(json.dumps(payload, ensure_ascii=False)))
        assert len(bank) == len(names)
        ID2NAME.update({e["id"]: n for e, n in zip(bank, names)})
        report["bank"] = {"photos": len(bank) - 1, "videos": 1}
        print(f"bank: {len(bank)} entries", flush=True)

        # ---------- 各角度命中率 ----------
        per_angle = {}
        tilt_err = []
        pos_times_on = []
        pos_times_off = []
        for angle in (0,) + ANGLES:
            row = {}
            for sign in ((1,) if angle == 0 else (1, -1)):
                a = angle * sign
                for fname, img in pos_items:
                    q = tmp / f"q_{a:+d}_{fname.rsplit('.', 1)[0]}.png"
                    rotate_pil(img, a).save(q)
                    r_off, t_off = run_new(q, bank, False)
                    r_on, t_on = run_new(q, bank, True)
                    pos_times_off.append(t_off)
                    pos_times_on.append(t_on)
                    c_off = matched_entry(r_off, fname)
                    c_on = matched_entry(r_on, fname)
                    wrong_on = [n for n in hit_names(r_on) if n != fname]
                    group = "fairface" if fname.startswith("pos_") and not fname.startswith("pos_syn") else "synthetic"
                    key = (group,)
                    d = row.setdefault(group, {"n": 0, "off": 0, "on": 0, "rot_hits": 0, "wrong": 0, "dist": []})
                    d["n"] += 1
                    d["off"] += c_off is not None
                    d["on"] += c_on is not None
                    d["wrong"] += len(wrong_on)
                    if c_on is not None:
                        d["dist"].append(c_on["min_distance"])
                        if c_on.get("rotation_matched"):
                            d["rot_hits"] += 1
                            tilt_err.append(abs(abs(c_on["rotation_angle"]) - angle))
                    q.unlink()
            for d in row.values():
                d["median_dist"] = statistics.median(d["dist"]) if d["dist"] else None
                del d["dist"]
            per_angle[angle] = row
            print(angle, row, flush=True)
        report["per_angle"] = per_angle
        report["tilt_error_deg"] = {
            "mean": round(statistics.mean(tilt_err), 2) if tilt_err else None,
            "max": max(tilt_err) if tilt_err else None,
        }
        report["positive_photo_times"] = {"off": summarize_times(pos_times_off), "on": summarize_times(pos_times_on)}

        # ---------- 負樣本：無關照片 ----------
        neg_paths = []
        for i, (name, img) in enumerate(neg_faces):
            p = tmp / f"neg_face_{i:02d}.jpg"
            img.save(p, quality=90)
            neg_paths.append(p)
        for i in range(60):
            p = tmp / f"neg_syn_{i:02d}.jpg"
            synthetic_negative(5000 + i, border=i < 15).save(p, quality=88)
            neg_paths.append(p)
        neg_paths.append(ROOT / "video_copy_demo/examples/unrelated.png")
        neg = {"old": [], "off": [], "on": []}
        neg_t = {"old": [], "off": [], "on": []}
        neg_min_dist = {"old": [], "on_rot": []}
        for p in neg_paths:
            r, t = run_old(p, bank)
            neg["old"].append(hit_names(r)); neg_t["old"].append(t)
            r, t = run_new(p, bank, False)
            neg["off"].append(hit_names(r)); neg_t["off"].append(t)
            r, t = run_new(p, bank, True)
            neg["on"].append(hit_names(r)); neg_t["on"].append(t)
            if r["best_distance"] is not None:
                neg_min_dist["on_rot"].append(r["best_distance"])
        report["negative_photos"] = {
            "count": len(neg_paths),
            "pairs": len(neg_paths) * len(bank),
            "false_hits": {k: sum(1 for h in v if h) for k, v in neg.items()},
            "false_hit_files": {k: [(neg_paths[i].name, h) for i, h in enumerate(v) if h] for k, v in neg.items()},
            "times": {k: summarize_times(v) for k, v in neg_t.items()},
            "closest_best_distance": min(neg_min_dist["on_rot"]) if neg_min_dist["on_rot"] else None,
        }
        print("neg photos", report["negative_photos"]["false_hits"], flush=True)

        # ---------- 負樣本：無關影片 ----------
        vid_paths = []
        for i in range(6):
            p = tmp / f"neg_video_{i}.mp4"
            synthetic_video(p, 7000 + i)
            vid_paths.append(p)
        vid_paths.append(ROOT / "video_copy_demo/examples/unrelated.mp4")
        vneg = {"old": [], "off": [], "on": []}
        vneg_t = {"old": [], "off": [], "on": []}
        for p in vid_paths:
            r, t = run_old(p, bank)
            vneg["old"].append(hit_names(r)); vneg_t["old"].append(t)
            r, t = run_new(p, bank, False)
            vneg["off"].append(hit_names(r)); vneg_t["off"].append(t)
            r, t = run_new(p, bank, True)
            vneg["on"].append(hit_names(r)); vneg_t["on"].append(t)
        report["negative_videos"] = {
            "count": len(vid_paths),
            "false_hits": {k: sum(1 for h in v if h) for k, v in vneg.items()},
            "times": {k: summarize_times(v) for k, v in vneg_t.items()},
            "per_video_s": {k: [round(x, 2) for x in v] for k, v in vneg_t.items()},
        }
        print("neg videos", report["negative_videos"]["false_hits"], flush=True)

        # ---------- 可疑影片：歪斜影片與歪斜截圖 ----------
        vids = {}
        for a in (0, 3, 5, 10, 15):
            p = tmp / f"ref_rot{a}.mp4"
            rotate_video(ref_video, p, a)
            r_old, t_old = run_old(p, bank)
            r_off, t_off = run_new(p, bank, False)
            r_on, t_on = run_new(p, bank, True)
            c = matched_entry(r_on, "reference.mp4")
            vids[a] = {
                "old": matched_entry(r_old, "reference.mp4") is not None,
                "off": matched_entry(r_off, "reference.mp4") is not None,
                "on": c is not None,
                "on_detail": c.get("match_detail") if c else None,
                "t_old": round(t_old, 2), "t_off": round(t_off, 2), "t_on": round(t_on, 2),
                "wrong_on": [n for n in hit_names(r_on) if n != "reference.mp4"],
            }
            print("video", a, vids[a], flush=True)
        report["rotated_videos"] = vids
        cap = cv2.VideoCapture(str(ref_video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        shots = {}
        for a in (0, 3, 5, 10, 15):
            ok_off = ok_on = 0
            times = []
            for k, fi in enumerate(np.linspace(n * 0.1, n * 0.9, 8).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, frame = cap.read()
                if not ok:
                    continue
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                q = tmp / f"shot_{a}_{k}.png"
                rotate_pil(img, a).save(q)
                r_off, _ = run_new(q, bank, False)
                r_on, t = run_new(q, bank, True)
                times.append(t)
                ok_off += matched_entry(r_off, "reference.mp4") is not None
                ok_on += matched_entry(r_on, "reference.mp4") is not None
            shots[a] = {"n": len(times), "off": ok_off, "on": ok_on, "mean_s": round(statistics.mean(times), 3)}
            print("shot", a, shots[a], flush=True)
        cap.release()
        report["rotated_screenshots"] = shots

        # ---------- 仍做不到：透視變形（模擬翻拍） ----------
        persp = {"n": 0, "off": 0, "on": 0}
        for fname, img in pos_items[:20]:
            arr = np.array(img)
            h, w = arr.shape[:2]
            d = 0.10
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            dst = np.float32([[w * d, h * d * 0.5], [w * (1 - d * 0.3), 0], [w, h], [0, h * (1 - d * 0.3)]])
            warped = cv2.warpPerspective(arr, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(24, 24, 24))
            q = tmp / f"persp_{fname}.png"
            Image.fromarray(warped).save(q)
            r_off, _ = run_new(q, bank, False)
            r_on, _ = run_new(q, bank, True)
            persp["n"] += 1
            persp["off"] += matched_entry(r_off, fname) is not None
            persp["on"] += matched_entry(r_on, fname) is not None
        report["perspective"] = persp
        print("persp", persp, flush=True)

    (OUT / "rotate_eval_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
