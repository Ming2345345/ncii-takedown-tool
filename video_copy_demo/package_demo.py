"""打包跨平台 Demo，包含權重與合成範例，排除虛擬環境及使用者上傳檔。"""
import hashlib
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parent
    output = root.parent / "dist" / "media-copy-demo.zip"
    output.parent.mkdir(exist_ok=True)
    files = [p for p in root.iterdir() if p.is_file() and p.suffix in {".py", ".txt", ".md", ".command", ".bat"}]
    for directory in (root / "examples", root / "models" / "hub" / "checkpoints"):
        if directory.is_dir():
            files.extend(p for p in directory.rglob("*") if p.is_file() and p.suffix in {".mp4", ".png", ".jpg", ".pth"})
    if not any(p.suffix == ".pth" for p in files):
        raise SystemExit("請先執行完整 install.py，取得模型權重後再打包。")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, Path("media-copy-demo") / path.relative_to(root))
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{checksum}  {output.name}\n")
    print(f"已打包 {len(files)} 個檔案：{output}（{output.stat().st_size / 1024 ** 2:.1f} MiB）")


if __name__ == "__main__":
    main()
