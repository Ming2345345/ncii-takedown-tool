#!/usr/bin/env python3
"""Fetch official VCSL metadata at a pinned commit, not third-party videos."""
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / "data/vcsl_metadata"


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "VideoCopyLab/0.1"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    commit_file = ROOT / "commit.txt"
    if commit_file.exists():
        commit = commit_file.read_text().strip()
    else:
        commit = json.loads(fetch("https://api.github.com/repos/alipay/VCSL/commits/main"))["sha"]
        commit_file.write_text(commit + "\n")
    names = ["README.md", "LICENSE", "data/pair_file_val.csv",
             "data/label_file_uuid_total.json", "data/vcsl_features.txt"]
    provenance = []
    for name in names:
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/alipay/VCSL/{commit}/{name}"
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(fetch(url))
            temporary.replace(path)
        provenance.append({"path": name, "url": url, "bytes": path.stat().st_size,
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    labels = json.loads((ROOT / "data/label_file_uuid_total.json").read_text())
    pairs = list(csv.DictReader(io.StringIO((ROOT / "data/pair_file_val.csv").read_text())))
    # Preserve official coordinate arrays verbatim; no unverified coordinate conversion.
    sample = []
    for pair in pairs[:100]:
        key = pair["query_id"] + "-" + pair["reference_id"]
        sample.append({**pair, "official_segments": labels.get(key),
                       "label_key_present": key in labels})
    (ROOT / "validation_first100.json").write_text(json.dumps(sample, indent=2))
    report = {"commit": commit, "downloaded": "metadata only, no videos or features",
              "validation_pair_rows": len(pairs), "annotation_pair_keys": len(labels),
              "sample_rows": len(sample), "files": provenance,
              "license_note": "Repository MIT license covers software; do not infer raw video rights."}
    (ROOT / "provenance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
