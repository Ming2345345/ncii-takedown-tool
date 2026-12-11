"""本機影片／照片副本比對 Demo，支援 CPU、CUDA 與 Apple MPS。"""

from collections import defaultdict
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import cv2
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps

os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / "models"))

# ResNet18 會在選擇深度模型時才載入，pHash 模式不需要下載權重。
_MODEL = None
_TRANSFORM = None
_DEVICE = None
_MODEL_LOCK = threading.Lock()


def read_video(path, interval=1.0, max_seconds=90, min_frames=3):
    """以固定時間間隔抽取 RGB 影格與時間戳記。"""
    if not path or not Path(path).is_file():
        raise ValueError("請上傳有效的 MP4 影片。")
    if interval <= 0 or max_seconds <= 0:
        raise ValueError("取樣間隔與分析秒數必須大於 0。")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("無法開啟影片，請改用 H.264 編碼的 MP4。")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not fps or fps <= 0 or not total or total <= 0:
        cap.release()
        raise ValueError("影片無法讀取長度或 FPS。")
    duration = total / fps
    end = min(duration, max_seconds)
    times, frames = [], []
    for sec in np.arange(0, end, interval):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(sec) * 1000)
        ok, frame = cap.read()
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
            times.append(float(sec))
    cap.release()
    if len(frames) < min_frames:
        raise ValueError(f"至少需要 {min_frames} 個取樣影格，請增加影片長度或縮短取樣間隔。")
    return np.asarray(times), frames, duration


def phash_feature(img):
    """64 位元 DCT 感知雜湊；回傳布林向量。"""
    gray = np.array(img.convert("L"))
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))
    block = dct[:8, :8]
    median = np.median(block.ravel()[1:])
    return (block > median).reshape(-1)


def get_resnet():
    """取得 ImageNet 預訓練 ResNet18 的 512 維特徵抽取器。"""
    global _MODEL, _TRANSFORM, _DEVICE
    with _MODEL_LOCK:
        if _MODEL is None:
            try:
                import torch
                from torchvision.models import resnet18, ResNet18_Weights
            except ImportError as exc:
                raise RuntimeError("尚未安裝深度模型，請執行 install.py，或先選 pHash。") from exc
            requested = os.environ.get("DEMO_DEVICE", "auto")
            if requested not in {"auto", "cpu", "cuda", "mps"}:
                raise ValueError("DEMO_DEVICE 必須是 auto、cpu、cuda 或 mps。")
            device = requested
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else (
                    "mps" if torch.backends.mps.is_available() else "cpu"
                )
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("此環境無可用的 CUDA，請改用 auto 或 cpu。")
            if device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("此環境無可用的 Apple MPS，請改用 auto 或 cpu。")
            weights = ResNet18_Weights.DEFAULT
            network = resnet18(weights=weights)
            network.fc = torch.nn.Identity()
            network = network.eval().to(device)
            _TRANSFORM, _DEVICE, _MODEL = weights.transforms(), device, network
    return _MODEL, _TRANSFORM, _DEVICE


def extract_features(frames, method):
    if method not in {"pHash", "ResNet18"}:
        raise ValueError("未知的辨識方法。")
    if method == "pHash":
        return np.stack([phash_feature(im) for im in frames])
    model, transform, device = get_resnet()
    import torch
    results = []
    with torch.inference_mode():
        for begin in range(0, len(frames), 12):
            batch = torch.stack([transform(im) for im in frames[begin:begin + 12]])
            emb = model(batch.to(device)).cpu().numpy()
            results.append(emb)
    vectors = np.concatenate(results).astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    return vectors


def pairwise_similarity(a, b, method):
    """列為待比對影片，欄為原始影片；分數愈高愈相似。"""
    if method == "pHash":
        distance = np.count_nonzero(a[None, :, :] != b[:, None, :], axis=2)
        return 1.0 - distance / 64.0
    return np.clip(b @ a.T, -1.0, 1.0)


def temporal_match(ref_times, query_times, sim, threshold, interval, min_samples=3):
    """依時間偏移分組，搜尋指定最短連續取樣點數的最佳配對。"""
    positions = np.argwhere(sim >= threshold)
    bins = defaultdict(dict)
    for qi, ri in positions:
        offset = int(round((ref_times[ri] - query_times[qi]) / interval))
        key = int(qi)
        score = float(sim[qi, ri])
        if key not in bins[offset] or score > bins[offset][key][1]:
            bins[offset][key] = (int(ri), score)

    best = None
    for offset, matches in bins.items():
        ordered = sorted((qi, ri, score) for qi, (ri, score) in matches.items())
        runs = []
        current = []
        for point in ordered:
            if not current or (
                point[0] == current[-1][0] + 1
                and current[-1][1] <= point[1] <= current[-1][1] + 2
            ):
                current.append(point)
            else:
                runs.append(current)
                current = [point]
        if current:
            runs.append(current)
        for run in runs:
            if len(run) < min_samples:
                continue
            average = float(np.mean([x[2] for x in run]))
            rank = (len(run), average)
            if best is None or rank > best["rank"]:
                best = {"rank": rank, "offset": offset, "pairs": run, "mean": average}
    return best


def make_heatmap(ref_times, query_times, matrix, match):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(
        matrix, origin="lower", aspect="auto", interpolation="nearest",
        extent=[ref_times[0], ref_times[-1] + 1, query_times[0], query_times[-1] + 1],
        vmin=0, vmax=1, cmap="viridis"
    )
    if match:
        q = [query_times[x[0]] for x in match["pairs"]]
        r = [ref_times[x[1]] for x in match["pairs"]]
        ax.plot(r, q, "r.-", linewidth=2, markersize=6, label="Matched frames")
        ax.legend(loc="upper right")
    ax.set_xlabel("Reference time (seconds)")
    ax.set_ylabel("Query time (seconds)")
    ax.set_title("Frame similarity and temporal alignment")
    fig.colorbar(im, ax=ax, label="Similarity (not probability)")
    fig.tight_layout()
    return fig


def analyze(reference, query, method, threshold, interval, progress=gr.Progress()):
    if not reference or not query:
        raise gr.Error("請上傳原始參考影片及待比對影片。")
    try:
        tic = time.perf_counter()
        progress(0.10, desc="抽取參考影片影格")
        rt, rf, rd = read_video(reference, interval)
        progress(0.25, desc="抽取待比對影片影格")
        qt, qf, qd = read_video(query, interval)
        progress(0.40, desc="計算影像特徵（首次使用 ResNet18 會下載權重）")
        ref_features = extract_features(rf, method)
        progress(0.65, desc="計算待比對影片特徵")
        query_features = extract_features(qf, method)
        progress(0.85, desc="計算影格相似度及時間序列對齊")
        sim = pairwise_similarity(ref_features, query_features, method)
        match = temporal_match(rt, qt, sim, threshold, interval)
        fig = make_heatmap(rt, qt, sim, match)
        elapsed = time.perf_counter() - tic

        gallery = []
        if match:
            pairs = match["pairs"]
            chosen = sorted(set([0, len(pairs) // 2, len(pairs) - 1]))
            for index in chosen:
                qi, ri, sc = pairs[index]
                gallery.append((rf[ri], f"參考影片 {rt[ri]:.1f}s"))
                gallery.append((qf[qi], f"待比對影片 {qt[qi]:.1f}s｜{sc:.2f}"))
            q0, r0, _ = pairs[0]
            q1, r1, _ = pairs[-1]
            result = (
                "### ✅ 偵測到相符片段\n"
                f"**相似度：{match['mean']:.1%}**（特徵相似度，不是機率）  \n"
                f"**參考影片區間：{rt[r0]:.1f}–{rt[r1] + interval:.1f} 秒**  \n"
                f"**待比對影片區間：{qt[q0]:.1f}–{qt[q1] + interval:.1f} 秒**  \n"
                f"**連續相符影格：{len(pairs)} / {len(qf)}**"
            )
        else:
            result = (
                "### ⚪ 未找到符合門檻的連續片段\n"
                "這不代表兩支影片一定不同；可能受到裁切、變速、低畫質或取樣影響。"
            )
        result += (
            f"\n\n方法：**{method}**｜門檻：**{threshold:.2f}**"
            f"｜運算裝置：**{_DEVICE if method == 'ResNet18' else 'cpu'}**"
            f"｜取樣間隔：**{interval:.1f} 秒**  \n"
            f"參考／待比對影格數：**{len(rf)} / {len(qf)}**"
            f"｜原始時長：**{rd:.1f} / {qd:.1f} 秒**"
            f"｜處理耗時：**{elapsed:.2f} 秒**"
        )
        progress(1.0, desc="完成比對")
        return result, fig, gallery
    except Exception as exc:
        raise gr.Error(f"處理失敗：{exc}") from exc


def create_variant(reference, kind):
    """只針對使用者提供的合法測試影片產生展示用修改版本。"""
    if not reference:
        raise gr.Error("請先上傳原始參考影片。")
    cap = cv2.VideoCapture(reference)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not fps or not total:
        raise gr.Error("無法讀取影片時長。")
    duration = total / fps
    output = Path(tempfile.mkdtemp(prefix="copy_demo_")) / "modified.mp4"
    executable = os.environ.get("FFMPEG_BINARY")
    if not executable:
        try:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            executable = "ffmpeg"
    cmd = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if kind == "截取中間 5 秒":
        if duration < 8:
            raise gr.Error("片段實驗請使用至少 8 秒長的影片。")
        start = min(duration * 0.35, duration - 5.0)
        cmd += ["-ss", str(start), "-i", reference, "-t", "5"]
    else:
        cmd += ["-i", reference]

    if kind == "裁切畫面":
        cmd += ["-vf", "crop=iw*0.75:ih*0.75:(iw-ow)/2:(ih-oh)/2,scale=640:-2"]
    elif kind == "水平翻轉":
        cmd += ["-vf", "hflip"]
    elif kind == "降低解析度":
        cmd += ["-vf", "scale=320:-2"]

    crf = "38" if kind == "強力壓縮" else "24"
    cmd += ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", crf,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    except FileNotFoundError as exc:
        raise gr.Error("未找到 ffmpeg，請先安裝 ffmpeg。") from exc
    except subprocess.CalledProcessError as exc:
        raise gr.Error(f"影片轉檔失敗：{exc.stderr.decode(errors='ignore')[-300:]}") from exc
    return str(output)


def read_photo(path):
    """統一處理手機 EXIF 方向及透明背景，保留原始像素尺寸。"""
    if not path or not Path(path).is_file():
        raise ValueError("請上傳有效的照片（JPG、PNG 或 WebP）。")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(background, image).convert("RGB")


def create_photo_variant(reference, kind):
    try:
        image = read_photo(reference)
        output = Path(tempfile.mkdtemp(prefix="photo_copy_")) / "modified.jpg"
        quality = 92
        if kind == "JPEG 強力壓縮":
            quality = 12
        elif kind == "降低解析度":
            image.thumbnail((160, 160))
        elif kind == "裁切畫面":
            w, h = image.size
            image = image.crop((w // 8, h // 8, w - w // 8, h - h // 8))
        elif kind == "水平翻轉":
            image = ImageOps.mirror(image)
        elif kind == "加入浮水印":
            draw = ImageDraw.Draw(image)
            w, h = image.size
            draw.rectangle((0, max(0, h - 30), min(w, 150), h), fill="white")
            draw.text((8, max(0, h - 24)), "COPY DEMO", fill="black")
        else:
            raise ValueError("未知的照片修改方式。")
        image.save(output, quality=quality)
        return str(output)
    except Exception as exc:
        raise gr.Error(f"照片修改失敗：{exc}") from exc


def analyze_photos(reference, query, method, threshold):
    try:
        tic = time.perf_counter()
        ref, qry = read_photo(reference), read_photo(query)
        features = extract_features([ref, qry], method)
        score = float(pairwise_similarity(features[:1], features[1:], method)[0, 0])
        status = "✅ 相似度達到門檻" if score >= threshold else "⚪ 相似度未達門檻"
        result = (
            f"### {status}\n**特徵相似度：{score:.3f}**｜門檻：{threshold:.2f}  \n"
            f"方法：**{method}**｜裝置：**{_DEVICE if method == 'ResNet18' else 'cpu'}**"
            f"｜耗時：{time.perf_counter() - tic:.2f} 秒  \n"
            f"原圖：{ref.width} × {ref.height}｜待比對：{qry.width} × {qry.height}  \n"
            "分數不是同一人的機率；不同照片即使內容相近也可能得到高分。"
        )
        return result, [(ref, "參考照片"), (qry, f"待比對照片｜{score:.3f}")]
    except Exception as exc:
        raise gr.Error(f"照片比對失敗：{exc}") from exc


def extract_snapshot(video, seconds):
    if not video or not Path(video).is_file():
        raise gr.Error("請先上傳左側影片。")
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0, float(seconds)) * 1000)
        ok, frame = capture.read()
        if not ok:
            raise gr.Error("該時間沒有可讀取的畫面，請調整秒數。")
    finally:
        capture.release()
    output = Path(tempfile.mkdtemp(prefix="snapshot_")) / "snapshot.png"
    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(output)
    return str(output)


def search_photo_in_video(video, photo, method, threshold, interval):
    try:
        tic = time.perf_counter()
        query_image = read_photo(photo)
        times, frames, duration = read_video(video, interval, min_frames=1)
        ref_features = extract_features(frames, method)
        photo_features = extract_features([query_image], method)
        scores = pairwise_similarity(ref_features, photo_features, method)[0]
        ranked = np.argsort(-scores, kind="stable")[:5]
        hits = int(np.count_nonzero(scores >= threshold))
        title = "✅ 找到達門檻的候選畫面" if hits else "⚪ 沒有候選畫面達到門檻"
        result = (
            f"### {title}\n最高相似度：**{float(scores[ranked[0]]):.3f}**"
            f"｜最高分取樣位置：**約 {times[ranked[0]]:.1f} 秒**  \n"
            f"達門檻取樣影格：**{hits} / {len(frames)}**｜門檻：{threshold:.2f}  \n"
            f"方法：**{method}**｜裝置：**{_DEVICE if method == 'ResNet18' else 'cpu'}**"
            f"｜耗時：{time.perf_counter() - tic:.2f} 秒  \n"
            f"影片全長 {duration:.1f} 秒，本次搜尋前 {min(duration, 90):.1f} 秒，"
            f"每 {interval:.1f} 秒取樣。時間為約略取樣位置，未搜尋取樣點之間的每一幀。  \n"
            "以下列出最高分的候選畫面；未達門檻的項目仍會顯示供檢查。"
        )
        table = [[float(times[i]), round(float(scores[i]), 4),
                  "是" if scores[i] >= threshold else "否"] for i in ranked]
        gallery = [(query_image, "待搜尋照片")]
        gallery.extend((frames[i], f"約 {times[i]:.1f}s｜{scores[i]:.3f}｜"
                        + ("達門檻" if scores[i] >= threshold else "未達門檻")) for i in ranked)
        return result, table, gallery
    except Exception as exc:
        raise gr.Error(f"照片搜尋影片失敗：{exc}") from exc


def method_controls(prefix, video=False):
    with gr.Row():
        method = gr.Radio(["pHash", "ResNet18"], value="pHash", label=f"{prefix}方法")
        threshold = gr.Slider(0.50, 1.0, value=0.82, step=0.01, label="相似度門檻")
        interval = gr.Slider(0.5, 2.0, value=1.0, step=0.5, label="取樣間隔（秒）") if video else None
    method.change(lambda m: gr.update(value=0.82 if m == "pHash" else 0.90), method, threshold)
    return method, threshold, interval


with gr.Blocks(title="影片與照片副本比對 Demo") as demo:
    gr.Markdown(
        "# 影片與照片副本比對\n"
        "選擇下方分頁，上傳自己的素材或使用內建合成範例。"
        "支援 pHash 與 ImageNet 預訓練 ResNet18；模型尚未以亞洲人像微調。"
    )
    samples = Path(__file__).resolve().parent / "examples"
    with gr.Tab("影片對影片"):
        gr.Markdown("比對兩支影片的連續相符片段；每支最多分析前 90 秒。")
        with gr.Row():
            reference = gr.Video(label="① 原始參考影片", sources=["upload"])
            query = gr.Video(label="② 待比對影片", sources=["upload"])
        with gr.Row():
            kind = gr.Dropdown(["強力壓縮", "降低解析度", "裁切畫面", "水平翻轉", "截取中間 5 秒"],
                               value="強力壓縮", label="自動製作測試版本")
            variant_btn = gr.Button("產生修改影片")
        variant_btn.click(create_variant, [reference, kind], query)
        method, threshold, interval = method_controls("影片", video=True)
        run = gr.Button("開始辨識並定位相符片段", variant="primary")
        result = gr.Markdown()
        heatmap = gr.Plot(label="時間序列影格相似度熱圖")
        matched_gallery = gr.Gallery(label="相符影格對照", columns=2, height=350)
        run.click(analyze, [reference, query, method, threshold, interval], [result, heatmap, matched_gallery])
        if (samples / "reference.mp4").is_file():
            gr.Examples([[str(samples / "reference.mp4"), str(samples / name)]
                         for name in ("compressed.mp4", "unrelated.mp4")], [reference, query],
                        label="合成範例：壓縮副本／不相關影片", cache_examples=False)
    with gr.Tab("照片對照片"):
        gr.Markdown("比較同一張照片的修改版本，也可上傳另一張照片測試誤報。")
        with gr.Row():
            photo_ref = gr.Image(label="① 參考照片", type="filepath", sources=["upload"])
            photo_query = gr.Image(label="② 待比對照片", type="filepath", sources=["upload"])
        with gr.Row():
            photo_kind = gr.Dropdown(["JPEG 強力壓縮", "降低解析度", "裁切畫面", "水平翻轉", "加入浮水印"],
                                     value="JPEG 強力壓縮", label="自動製作測試照片")
            photo_variant = gr.Button("產生修改照片")
        photo_variant.click(create_photo_variant, [photo_ref, photo_kind], photo_query)
        photo_method, photo_threshold, _ = method_controls("照片")
        photo_run = gr.Button("開始比對照片", variant="primary")
        photo_result = gr.Markdown()
        photo_gallery = gr.Gallery(label="照片對照", columns=2, height=350)
        photo_run.click(analyze_photos, [photo_ref, photo_query, photo_method, photo_threshold],
                        [photo_result, photo_gallery])
        if (samples / "reference.png").is_file():
            gr.Examples([[str(samples / "reference.png"), str(samples / name)]
                         for name in ("compressed.jpg", "unrelated.png")], [photo_ref, photo_query],
                        label="合成範例：壓縮副本／不相關照片", cache_examples=False)
    with gr.Tab("照片找影片畫面"):
        gr.Markdown("左邊放影片、右邊放照片，搜尋前 90 秒的候選畫面。也可先從左邊影片擷取測試照片。")
        with gr.Row():
            search_video = gr.Video(label="① 要搜尋的影片", sources=["upload"])
            search_photo = gr.Image(label="② 要尋找的照片", type="filepath", sources=["upload"])
        with gr.Row():
            snapshot_time = gr.Number(value=3, minimum=0, label="擷取測試畫面的秒數")
            snapshot_btn = gr.Button("從影片擷取測試照片")
        snapshot_btn.click(extract_snapshot, [search_video, snapshot_time], search_photo)
        search_method, search_threshold, search_interval = method_controls("搜尋", video=True)
        search_run = gr.Button("開始在影片中找照片", variant="primary")
        search_result = gr.Markdown()
        search_table = gr.Dataframe(headers=["約略時間（秒）", "相似度", "達門檻"],
                                    datatype=["number", "number", "str"], interactive=False)
        search_gallery = gr.Gallery(label="照片與最高分候選畫面", columns=3, height=380)
        search_run.click(search_photo_in_video,
                         [search_video, search_photo, search_method, search_threshold, search_interval],
                         [search_result, search_table, search_gallery])
        if (samples / "reference.mp4").is_file():
            gr.Examples([[str(samples / "reference.mp4"), str(samples / "snapshot.png")]],
                        [search_video, search_photo], label="合成範例：影片中的第 3 秒畫面", cache_examples=False)
    gr.Markdown(
        "本機操作，預設不建立公開分享連結。ResNet18 首次使用需下載權重。"
        "相似度門檻尚未校準，分數不等於外流機率；結果只涵蓋這次上傳的素材。"
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=os.environ.get("GRADIO_SHARE", "0") == "1",
        inbrowser=os.environ.get("DEMO_OPEN_BROWSER", "0") == "1",
    )
