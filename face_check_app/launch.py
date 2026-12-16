"""一鍵啟動：確認套件、備妥 FFmpeg 與人臉模型，再開本機網頁。

由根目錄的「安裝並啟動.command」或 windows/install_and_start.bat 呼叫。
``--check`` 只檢查必要套件是否齊全（結束碼 0 表示齊全）。
"""
from __future__ import annotations

import hashlib
import importlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
TOOLS_DIR = APP_DIR.parent / ".tools"
FFMPEG_DIR = TOOLS_DIR / "ffmpeg"
DOWNLOADS_DIR = TOOLS_DIR / "downloads"
EXE = ".exe" if os.name == "nt" else ""
# 設成 1 時忽略系統上已裝的 FFmpeg（用來模擬乾淨電腦）
ISOLATED = os.environ.get("FACE_CHECK_ISOLATED") == "1"

REQUIRED_MODULES = ["fastapi", "uvicorn", "multipart", "cryptography", "insightface",
                    "insightface.app", "onnxruntime", "cv2", "pdqhash", "PIL", "requests"]
if os.name == "nt":
    REQUIRED_MODULES += ["pillow_heif", "tzdata"]

_MAC = "https://ffmpeg.martin-riedl.de/download/macos"
# (網址, SHA-256, 要取出的檔名)
FFMPEG_DOWNLOADS = {
    ("Darwin", "arm64"): [
        (f"{_MAC}/arm64/1795207104_9.1/ffmpeg.zip", "1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1", ["ffmpeg"]),
        (f"{_MAC}/arm64/1795207104_9.1/ffprobe.zip", "6ef2df5f575042923a28537ab37adf936f28bf3e7b85de23a1447ed447ec1dbd", ["ffprobe"]),
    ],
    ("Darwin", "x86_64"): [
        (f"{_MAC}/amd64/1795212433_9.1/ffmpeg.zip", "35b3d82cccc2c1d644d49d15f5e57eb913a08ef68f798042c90eecec62c51f1e", ["ffmpeg"]),
        (f"{_MAC}/amd64/1795212433_9.1/ffprobe.zip", "41ca7b7cba7992e33f1da3f1bf54db8ec103a4d387b1bfac3162062e8b1074ad", ["ffprobe"]),
    ],
    ("Windows", "x86_64"): [
        ("https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip",
         "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd", ["ffmpeg.exe", "ffprobe.exe"]),
    ],
}

MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
MODEL_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
MODEL_FILES = ["1k3d68.onnx", "2d106det.onnx", "det_10g.onnx", "genderage.onnx", "w600k_r50.onnx"]


def say(text: str) -> None:
    print(text, flush=True)


def missing_modules() -> list[str]:
    missing = []
    for name in REQUIRED_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # DLL 缺少時會是 ImportError 以外的 OSError
            missing.append(f"{name}（{type(exc).__name__}: {exc}）")
    # av 和 cv2 各自內附 FFmpeg，不在同一個行程載入（見 video_hash.py）
    av = subprocess.run([sys.executable, "-c", "import av"], capture_output=True)
    if av.returncode != 0:
        lines = av.stderr.decode("utf-8", "replace").strip().splitlines()
        missing.append(f"av（{lines[-1] if lines else av.returncode}）")
    return missing


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _parse_total_from_range(content_range: str) -> int:
    # 例如 "bytes 1048576-2097151/288600000"
    if "/" not in content_range:
        return 0
    total_str = content_range.rsplit("/", 1)[-1].strip()
    return int(total_str) if total_str.isdigit() else 0


def download(url: str, dest: Path, sha256: str, label: str) -> None:
    """可續傳下載並驗證 SHA-256。中斷時保留 .part，下次雙擊自動從斷點接續。"""
    import requests  # 內含憑證清單

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if _sha256_file(dest) == sha256:
            return
        dest.unlink(missing_ok=True)

    part = dest.with_name(dest.name + ".part")
    for attempt in range(2):
        existing = part.stat().st_size if part.is_file() else 0
        if existing > 0 and _sha256_file(part) == sha256:
            part.replace(dest)
            return
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as resp:
                if resp.status_code == 416 and existing > 0 and attempt == 0:
                    part.unlink(missing_ok=True)
                    continue
                resp.raise_for_status()
                if resp.status_code == 206 and existing > 0:
                    mode = "ab"
                    done = existing
                    total = _parse_total_from_range(resp.headers.get("content-range", ""))
                    if not total:
                        rem = int(resp.headers.get("content-length") or 0)
                        total = existing + rem if rem else 0
                    say(f"  {label}：從上次中斷處繼續下載（已下載 {existing >> 20} MB）…")
                else:
                    mode = "wb"
                    done = 0
                    total = int(resp.headers.get("content-length") or 0)
                shown = (done * 10 // total) if total else 0
                with open(part, mode) as out:
                    for chunk in resp.iter_content(1 << 20):
                        if not chunk:
                            continue
                        out.write(chunk)
                        done += len(chunk)
                        if total and done * 10 // total > shown:
                            shown = done * 10 // total
                            say(f"  {label}：{shown * 10}%（{done >> 20} / {total >> 20} MB）")
            break
        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"{label}下載逾時（已保留已下載進度），請確認網路穩定後再雙擊一次繼續下載。"
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"無法連線到{label}下載伺服器（已保留已下載進度），請檢查網路或防火牆後再雙擊一次繼續下載。"
            ) from exc
        except requests.exceptions.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else "未知"
            raise RuntimeError(
                f"{label}下載伺服器回應錯誤（HTTP {code}），請稍後再雙擊一次重試。"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"{label}下載中斷（已保留已下載進度）：{exc}。確認網路後再雙擊一次即可繼續下載。"
            ) from exc

    if not part.is_file() or _sha256_file(part) != sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{label}下載內容與預期不符（可能下載不完整），已清除損毀暫存，請再雙擊一次重新下載。")
    part.replace(dest)


def extract_named(archive: Path, names: list[str], dest: Path) -> None:
    """只取出指定檔名（不管壓縮檔裡的資料夾層級）。"""
    with zipfile.ZipFile(archive) as zf:
        for name in names:
            member = next(m for m in zf.namelist() if m.rsplit("/", 1)[-1] == name)
            part = dest / (name + ".part")
            with zf.open(member) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out)
            part.chmod(0o755)
            part.replace(dest / name)


def usable_ffmpeg(folder: Path) -> bool:
    ffmpeg, ffprobe = folder / f"ffmpeg{EXE}", folder / f"ffprobe{EXE}"
    if not ffmpeg.is_file() or not ffprobe.is_file():
        return False
    try:
        out = subprocess.run([str(ffmpeg), "-hide_banner", "-encoders"],
                             capture_output=True, timeout=60, check=True).stdout
        subprocess.run([str(ffprobe), "-version"], capture_output=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return False
    return b"libx264" in out


def ensure_ffmpeg() -> None:
    folders = [FFMPEG_DIR]
    if not ISOLATED:
        found = shutil.which("ffmpeg")
        if found:
            folders.append(Path(found).parent)
    folder = next((f for f in folders if usable_ffmpeg(f)), None)
    if folder is None:
        machine = platform.machine().lower()
        arch = "arm64" if machine == "arm64" and sys.platform == "darwin" else "x86_64"
        sources = FFMPEG_DOWNLOADS.get((platform.system(), arch))
        if not sources:
            say("這種電腦沒有可自動下載的 FFmpeg，影片功能無法使用。")
            return
        say("下載影片處理工具 FFmpeg（只需一次，約 50–80 MB）…")
        FFMPEG_DIR.mkdir(parents=True, exist_ok=True)
        DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
        for i, (url, sha256, names) in enumerate(sources):
            archive = DOWNLOADS_DIR / f"ffmpeg_{arch}_{i}.zip"
            download(url, archive, sha256, "FFmpeg")
            extract_named(archive, names, FFMPEG_DIR)
            archive.unlink(missing_ok=True)
        if not usable_ffmpeg(FFMPEG_DIR):
            raise RuntimeError("FFmpeg 下載後無法執行（作業系統版本太舊，或被防毒軟體擋下）。")
        folder = FFMPEG_DIR
    os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")


def ensure_model() -> None:
    from recognizers import resolve_model_root

    target = resolve_model_root() / "models" / "buffalo_l"
    if all((target / name).is_file() for name in MODEL_FILES):
        return
    say("=" * 60)
    say("第一次啟動：下載人臉模型 InsightFace buffalo_l（約 275 MB）")
    say("授權限制：這個模型只能用於「非商業研究」，不得用於商業服務。")
    say("不同意的話請直接關閉這個視窗。")
    say("=" * 60)
    target.parent.mkdir(parents=True, exist_ok=True)
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    archive = DOWNLOADS_DIR / "buffalo_l.zip"
    download(MODEL_URL, archive, MODEL_SHA256, "人臉模型")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        unpacked = Path(tmp) / "unpacked"
        unpacked.mkdir()
        extract_named(archive, MODEL_FILES, unpacked)
        target.mkdir(exist_ok=True)
        for name in MODEL_FILES:
            (unpacked / name).replace(target / name)
    archive.unlink(missing_ok=True)


def main() -> int:
    if "--check" in sys.argv[1:]:
        missing = missing_modules()
        for item in missing:
            print(item, file=sys.stderr)
        return 1 if missing else 0

    sys.path.insert(0, str(APP_DIR))
    for step, name in ((ensure_ffmpeg, "FFmpeg"), (ensure_model, "人臉模型")):
        try:
            step()
        except Exception as exc:
            say(f"[注意] {name}沒有準備好：{exc}")
            say("工具仍會開啟，但相關功能無法使用。確認網路後重新啟動即可再試。")

    say("提醒：人臉模型 buffalo_l 只限非商業研究用途。")
    import server

    browser_args = [] if os.environ.get("FACE_CHECK_NO_BROWSER") == "1" else ["--open-browser"]
    sys.argv = [str(APP_DIR / "server.py"), *browser_args, *sys.argv[1:]]
    server.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
