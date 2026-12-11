#!/usr/bin/env python3
"""Create 45 positive and 10 negative queries from existing attributed media."""
import json
from pathlib import Path
from prepare_data import ROOT, ffmpeg


def main():
    baseline = json.loads((ROOT / "data/manifest.json").read_text())
    directory = ROOT / "data/sweep/queries"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"purpose": "exploratory parameter sensitivity; no held-out test set",
                "sources": baseline["sources"], "references": baseline["references"], "queries": []}
    variants = [("excerpt", None, 24), ("compressed", None, 40),
                ("low_resolution", "scale=160:-2", 24),
                ("cropped", "crop=iw*0.75:ih*0.75,scale=320:180", 24),
                ("flipped", "hflip", 24)]
    for ref in manifest["references"]:
        for start in [2, 8, 16]:
            for variant, filters, crf in variants:
                name = f"{ref['id']}_{start}_{variant}"
                path = directory / f"{name}.mp4"
                ffmpeg(path, ROOT / ref["path"], start, 8, filters, crf)
                manifest["queries"].append({"id": name, "path": str(path.relative_to(ROOT)),
                    "expected_reference": ref["id"], "expected_reference_interval": [start, start+8],
                    "expected_query_interval": [0, 8], "category": variant, "source": "bbb",
                    "modifications": {"filter": filters, "crf": crf, "audio": "removed"}})
    for source, starts, category in [("sintel", [4, 12, 20, 28, 36], "negative_other_film"),
                                      ("bbb", [240, 270, 300, 330, 360], "negative_same_film")]:
        for start in starts:
            name = f"{category}_{start}"
            path = directory / f"{name}.mp4"
            ffmpeg(path, ROOT / f"data/raw/{source}.mp4", start, 8)
            manifest["queries"].append({"id": name, "path": str(path.relative_to(ROOT)),
                "expected_reference": None, "category": category, "source": source,
                "source_interval": [start, start+8], "modifications": "excerpt, re-encoded, audio removed"})
    path = ROOT / "data/sweep/manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"positive_queries": 45, "negative_queries": 10, "manifest": str(path)}))


if __name__ == "__main__":
    main()
