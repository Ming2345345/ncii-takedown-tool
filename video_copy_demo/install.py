"""用 Python 3.10–3.12 安裝本機 Demo；不修改系統 Python。"""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basic", action="store_true", help="只安裝 pHash，不安裝 ResNet18")
    args = parser.parse_args()
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        parser.error("請用 Python 3.10–3.12 執行，例如 python3.12 install.py；Windows 使用 py -3.12 install.py。")
    root = Path(__file__).resolve().parent
    environment = root / ".venv"
    if not environment.exists():
        venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = dict(os.environ, GRADIO_ANALYTICS_ENABLED="False", GRADIO_SHARE="0")

    def run(*arguments):
        subprocess.run([str(python), *arguments], check=True, cwd=root, env=env)

    run("-m", "pip", "install", "--upgrade", "pip")
    run("-m", "pip", "install", "-r", str(root / "requirements.txt"))
    if not args.basic:
        if sys.platform == "darwin" and platform.machine() == "x86_64":
            # PyTorch 2.2 is the last release line with Intel macOS wheels.
            run("-m", "pip", "install", "torch==2.2.2", "torchvision==0.17.2")
        else:
            arguments = ["-m", "pip", "install", "-r", str(root / "requirements-model.txt")]
            if sys.platform != "darwin":
                arguments += ["--index-url", "https://download.pytorch.org/whl/cpu"]
            run(*arguments)
    run("generate_examples.py")
    if not args.basic:
        print("下載並驗證 ResNet18 權重，儲存在 models/；首次需要網路。", flush=True)
        run("-c", "from app import get_resnet; print('模型裝置：', get_resnet()[2])")
    print("安裝完成。Mac 雙擊「啟動Demo.command」；Windows 雙擊「啟動Demo.bat」。")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"安裝尚未完成（步驟結束碼 {exc.returncode}），請查看上方錯誤，修正後重新執行。", file=sys.stderr)
        sys.exit(exc.returncode)
