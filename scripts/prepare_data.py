#!/usr/bin/env python3
"""Download attributed Blender demo media and build deterministic smoke cases."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCES = [
    {
        "id": "bbb", "file": "bbb.zip", "video": "bbb.mp4",
        "url": "https://download.blender.org/peach/bigbuckbunny_movies/BigBuckBunny_320x180.mp4.zip",
        "license": "CC BY 3.0",
        "license_source": "https://peach.blender.org/about/",
        "credit": "(c) copyright 2008, Blender Foundation / www.bigbuckbunny.org",
    },
    {
        "id": "sintel", "file": "sintel.mp4", "video": "sintel.mp4",
        "url": "https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4",
        "license": "CC BY 3.0",
        "license_source": "https://durian.blender.org/sharing/",
        "credit": "(c) copyright Blender Foundation | durian.blender.org",
    },
]


def download(url, path):
    if path.is_file() and path.stat().st_size:
        return
    temporary = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "VideoCopyLab/0.1"})
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
        shutil.copyfileobj(response, out)
    temporary.replace(path)


def ffmpeg(output, source, start, duration, filters=None, crf=24):
    if output.is_file():
        return
    temporary = output.with_name(output.stem + ".partial.mp4")
    from imageio_ffmpeg import get_ffmpeg_exe
    executable = os.environ.get("FFMPEG_BINARY") or get_ffmpeg_exe()
    cmd = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", str(start), "-i", str(source), "-t", str(duration), "-an"]
    if filters:
        cmd.extend(["-vf", filters])
    cmd.extend(["-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
                "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)])
    subprocess.run(cmd, check=True, timeout=180)
    temporary.replace(output)


def main():
    raw = DATA / "raw"
    refs = DATA / "references"
    queries = DATA / "queries"
    for directory in [raw, refs, queries]:
        directory.mkdir(parents=True, exist_ok=True)
    manifest = {"purpose": "engineering smoke demo, not an independent benchmark",
                "license_url": "https://creativecommons.org/licenses/by/3.0/",
                "sources": [], "references": [], "queries": []}
    for source in SOURCES:
        path = raw / source["file"]
        download(source["url"], path)
        if source["id"] == "bbb" and not (raw / source["video"]).exists():
            with zipfile.ZipFile(path) as archive:
                candidates = [x for x in archive.namelist() if x.lower().endswith(".mp4")]
                if len(candidates) != 1:
                    raise RuntimeError("Expected one MP4 in official BBB archive")
                with archive.open(candidates[0]) as inp, (raw / source["video"]).open("wb") as out:
                    shutil.copyfileobj(inp, out)
        item = dict(source)
        with path.open("rb") as downloaded:
            item["sha256"] = hashlib.file_digest(downloaded, "sha256").hexdigest()
        manifest["sources"].append(item)
    # All references belong to one film; do not claim source-independent validation.
    for start in [60, 120, 180]:
        name = f"bbb_{start}"
        output = refs / f"{name}.mp4"
        ffmpeg(output, raw / "bbb.mp4", start, 30)
        manifest["references"].append({"id": name, "path": str(output.relative_to(ROOT)),
                                        "source": "bbb", "source_start": start, "duration": 30})
    cases = [
        ("excerpt", None, 24),
        ("compressed", None, 40),
        ("low_resolution", "scale=160:-2", 24),
        ("cropped", "crop=iw*0.75:ih*0.75,scale=320:180", 24),
        ("flipped", "hflip", 24),
    ]
    for name, filters, crf in cases:
        output = queries / f"{name}.mp4"
        ffmpeg(output, refs / "bbb_60.mp4", 8, 8, filters, crf)
        manifest["queries"].append({"id": name, "path": str(output.relative_to(ROOT)),
                                     "expected_reference": "bbb_60", "expected_reference_interval": [8, 16],
                                     "expected_query_interval": [0, 8],
                                     "modifications": {"filter": filters, "crf": crf, "audio": "removed"}})
    output = queries / "unrelated_sintel.mp4"
    ffmpeg(output, raw / "sintel.mp4", 10, 8)
    manifest["queries"].append({"id": "unrelated_sintel", "path": str(output.relative_to(ROOT)),
                                 "expected_reference": None, "source": "sintel",
                                 "modifications": "excerpt 10-18 seconds, re-encoded, audio removed"})
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"status": "ready", "reference_count": 3, "query_count": 6,
                      "manifest": str(DATA / "manifest.json")}))


if __name__ == "__main__":
    main()
