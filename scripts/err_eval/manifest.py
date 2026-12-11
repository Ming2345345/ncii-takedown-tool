"""固定測試集清單與抽樣種子（manifest）。第一次執行時產生並存檔，之後只驗證、不得更改。

存檔位置：results/err_eval/manifest.json（摘要與雜湊）、results/err_eval/manifest_lists.json（完整清單）。
若現有資料集與 manifest 不符，直接中止，不會自動改清單。
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
import zipfile
from pathlib import Path

SEED = 20261210
HOME = Path.home()
LFW_DIR = HOME / "Datasets" / "lfw" / "extracted" / "lfw"
FF_ZIP = HOME / "Datasets" / "fairface" / "fairface-img-margin125-trainval.zip"
FF_CSV = [HOME / "Datasets" / "fairface" / "fairface_label_train.csv", HOME / "Datasets" / "fairface" / "fairface_label_val.csv"]
COCO_ZIP = HOME / "Datasets" / "coco_val2017_overnight_20261206" / "val2017.zip"
COCO_ANN = HOME / "Datasets" / "coco_annotations" / "annotations_trainval2017.zip"
DFDC_ZIP = HOME / "Downloads" / "dfdc_train_part_00.zip"

N_STANDIN = 100        # 替身「本人」樣板數（LFW 身分）
TEMPLATE_PHOTOS = 6    # 每個樣板用幾張照片平均（與既有評估相同：6 張）
MIN_IMAGES = 10        # 替身身分至少要有幾張照片
N_FF_ANCHORS = 2000    # 亞洲臉「單張對單張」的錨點數
N_COCO = 2000          # 無人像圖抽樣數
N_DFDC_360 = 200       # 360p 副本抽樣支數


def sha(items) -> str:
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def build_lists() -> dict:
    rng = random.Random(SEED)
    # LFW
    lfw = {}
    for p in sorted(LFW_DIR.iterdir()):
        if p.is_dir():
            lfw[p.name] = sorted(f.name for f in p.glob("*.jpg"))
    lfw_keys = [f"{n}/{f}" for n, fs in lfw.items() for f in fs]
    eligible = [n for n, fs in lfw.items() if len(fs) >= MIN_IMAGES]
    standins = sorted(rng.sample(eligible, N_STANDIN))
    tmpl = {}
    for n in standins:
        picks = rng.sample(lfw[n], min(len(lfw[n]), TEMPLATE_PHOTOS + 2))
        tmpl[n] = picks  # 前 6 張有偵測到臉者當樣板；多留 2 張候補
    # FairFace 亞洲臉
    asian = []
    for c in FF_CSV:
        with open(c, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["race"] in ("East Asian", "Southeast Asian"):
                    asian.append(r["file"])
    asian = sorted(asian)
    anchors = sorted(rng.sample(range(len(asian)), N_FF_ANCHORS))
    # COCO：無 person 標註的影像
    coco = []
    if COCO_ANN.exists():
        with zipfile.ZipFile(COCO_ANN) as zf:
            ann = json.loads(zf.read("annotations/instances_val2017.json"))
        person_imgs = {a["image_id"] for a in ann["annotations"] if a["category_id"] == 1}
        coco = sorted(f"val2017/{im['file_name']}" for im in ann["images"] if im["id"] not in person_imgs)
    coco_pick = sorted(rng.sample(coco, min(N_COCO, len(coco)))) if coco else []
    # DFDC
    with zipfile.ZipFile(DFDC_ZIP) as zf:
        dfdc = sorted(n for n in zf.namelist() if n.endswith(".mp4"))
    d360 = sorted(rng.sample(dfdc, N_DFDC_360))
    return dict(
        lfw_keys=lfw_keys, standins=standins, standin_templates=tmpl,
        fairface_asian=asian, fairface_anchor_idx=anchors,
        coco_nonperson_all=coco, coco_nonperson_sample=coco_pick,
        dfdc_videos=dfdc, dfdc_360_subset=d360,
    )


def load_or_create(out_dir: Path, allow_create=True) -> dict:
    mp, lp = out_dir / "manifest.json", out_dir / "manifest_lists.json"
    if mp.exists() and lp.exists():
        man = json.loads(mp.read_text())
        lists = json.loads(lp.read_text())
        # 驗證：存檔清單的雜湊要等於 manifest 記錄；現有資料集也要與清單一致
        for k, h in man["list_sha256"].items():
            cur = lists[k]
            if isinstance(cur, dict):
                cur = [f"{a}:{','.join(b)}" for a, b in sorted(cur.items())]
            elif cur and not isinstance(cur[0], str):
                cur = [str(x) for x in cur]
            if sha(cur) != h:
                sys.exit(f"manifest 清單 {k} 與其雜湊不符：測試集不得更改，中止。")
        live = build_lists()
        for k in ("lfw_keys", "fairface_asian", "dfdc_videos"):
            if sha(live[k]) != man["list_sha256"][k]:
                sys.exit(f"現有資料集（{k}）與 manifest 不同：不得更改測試集，中止。")
        return {"manifest": man, "lists": lists}
    if not allow_create:
        sys.exit("找不到 manifest")
    lists = build_lists()
    if not lists["coco_nonperson_all"]:
        sys.exit("COCO 標註尚未下載完成（~/Datasets/coco_annotations），先不要建立 manifest。")
    hs = {}
    for k, v in lists.items():
        cur = v
        if isinstance(cur, dict):
            cur = [f"{a}:{','.join(b)}" for a, b in sorted(cur.items())]
        elif cur and not isinstance(cur[0], str):
            cur = [str(x) for x in cur]
        hs[k] = sha(cur)
    man = dict(
        說明="固定測試集清單與抽樣種子。建立後不得更改；run.py 每次執行都會驗證，不符就中止。",
        seed=SEED,
        params=dict(N_STANDIN=N_STANDIN, TEMPLATE_PHOTOS=TEMPLATE_PHOTOS, MIN_IMAGES=MIN_IMAGES,
                    N_FF_ANCHORS=N_FF_ANCHORS, N_COCO=N_COCO, N_DFDC_360=N_DFDC_360),
        counts={k: len(v) for k, v in lists.items()},
        list_sha256=hs,
        sources=dict(lfw=str(LFW_DIR), fairface=str(FF_ZIP), coco=str(COCO_ZIP), coco_annotations=str(COCO_ANN),
                     dfdc=str(DFDC_ZIP)),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    lp.write_text(json.dumps(lists, ensure_ascii=False))
    mp.write_text(json.dumps(man, ensure_ascii=False, indent=1))
    return {"manifest": man, "lists": lists}
