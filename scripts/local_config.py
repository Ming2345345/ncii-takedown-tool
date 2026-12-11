"""讀取本機設定：環境變數優先，其次是專案根目錄的 local_config.env（不進版本庫）。"""
import os
from pathlib import Path

CONFIG_FILE = Path(__file__).resolve().parents[1] / "local_config.env"


def get(name: str, default: str = "") -> str:
    if os.environ.get(name):
        return os.environ[name]
    if CONFIG_FILE.is_file():
        for line in CONFIG_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    return default


def get_path(name: str, default: str) -> Path:
    return Path(os.path.expandvars(get(name, default))).expanduser()
