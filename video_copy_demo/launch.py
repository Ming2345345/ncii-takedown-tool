"""使用專屬虛擬環境啟動 Demo。"""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("尚未安裝。請先用 Python 3.10–3.12 執行 install.py。", file=sys.stderr)
        return 1
    env = dict(os.environ, GRADIO_SHARE="0", GRADIO_ANALYTICS_ENABLED="False")
    env.setdefault("DEMO_OPEN_BROWSER", "1")
    env.setdefault("GRADIO_SERVER_NAME", "127.0.0.1")
    try:
        return subprocess.call([str(python), "-u", str(root / "app.py")], cwd=root, env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
