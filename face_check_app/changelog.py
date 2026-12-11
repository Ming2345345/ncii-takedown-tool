"""版本紀錄：版本號和各版內容都只寫在 CHANGELOG.md，最上面那一版就是目前版本。"""

import re
from pathlib import Path

CHANGELOG_PATH = Path(__file__).resolve().parent / "CHANGELOG.md"
_HEADING = re.compile(r"##\s+(\d+(?:\.\d+)+)（(.+)）")


def load_changelog(path: Path = CHANGELOG_PATH) -> dict:
    releases = []
    # utf-8-sig：Windows 記事本存檔可能多加 BOM
    text = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    for line in text.splitlines():
        line = line.strip()
        heading = _HEADING.fullmatch(line)
        if heading:
            releases.append({"version": heading[1], "date": heading[2], "items": []})
        elif line.startswith("- ") and releases:
            releases[-1]["items"].append(line[2:])
    return {"version": releases[0]["version"] if releases else None, "releases": releases}
