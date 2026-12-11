"""補充實驗：若把角度上限放寬到 15°，15° 歪斜能否認出、誤命中是否上升（用於說明為何預設停在 12°）。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_rotate_eval as ev  # noqa: E402

new_fp, old_fp = ev.new_fp, ev.old_fp


def main() -> None:
    faces = ev.load_fairface(100)
    pos, lib, neg = faces[:20], faces[20:40], faces[40:]
    out = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        bank, items = [], []
        for i, (_, img) in enumerate(pos + lib):
            p = tmp / f"b{i:02d}.jpg"
            img.save(p, quality=95)
            bank.append(old_fp.build_fingerprint_entry(p, p.name))
            if i < 20:
                items.append((bank[-1]["id"], img))
        for limit in (12, 15):
            hits = 0
            for eid, img in items:
                for a in (15, -15):
                    q = tmp / "q.png"
                    ev.rotate_pil(img, a).save(q)
                    r = new_fp.match_suspicious_file(q, q.name, bank, max_rotation_angle=limit)
                    hits += any(c["matched"] and c["entry_id"] == eid for c in r["comparisons"])
            fh = 0
            for i, (_, img) in enumerate(neg):
                q = tmp / f"n{i}.jpg"
                img.save(q, quality=90)
                r = new_fp.match_suspicious_file(q, q.name, bank, max_rotation_angle=limit)
                fh += any(c["matched"] for c in r["comparisons"])
            for i in range(60):
                q = tmp / f"s{i}.jpg"
                ev.synthetic_negative(5000 + i, border=i < 15).save(q, quality=88)
                r = new_fp.match_suspicious_file(q, q.name, bank, max_rotation_angle=limit)
                fh += any(c["matched"] for c in r["comparisons"])
            out[limit] = {"rot15_hits": hits, "rot15_n": 40, "neg_false_hits": fh, "neg_n": 120}
            print(limit, out[limit], flush=True)
    (ev.OUT / "limit15_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
