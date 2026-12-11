"""產生 DFDC 對照圖：A_現行、query_src=dfdc、note 為「未知」的 23 組，取分數最高 5 與最低 5。只寫檔，不顯示。"""
import csv, html
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
R = Path(__file__).resolve().parents[3] / "results/overnight_orb_20261206"; O = R / "followup"; F = R / "dfdc_frames"
rows = [r for r in csv.DictReader(open(R / "owner_review_hits.csv", encoding="utf-8-sig"))
        if r["config"] == "A_現行" and r["query_src"] == "dfdc" and r["note"].startswith("未知")]
rows.sort(key=lambda r: int(r["score"]))
assert len(rows) == 23, len(rows)
pick = [("最低", r) for r in rows[:5]] + [("最高", r) for r in rows[-5:][::-1]]
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 26)
cards = []
for k, (grp, r) in enumerate(pick, 1):
    a = Image.open(F / r["query_ref"]).convert("RGB"); b = Image.open(F / r["gallery_ref"]).convert("RGB")
    H = 480
    a = a.resize((round(a.width * H / a.height), H)); b = b.resize((round(b.width * H / b.height), H))
    W = a.width + b.width + 30; im = Image.new("RGB", (W, H + 70), "white"); d = ImageDraw.Draw(im)
    im.paste(a, (0, 70)); im.paste(b, (a.width + 30, 70))
    d.text((8, 18), f"{grp}#{k}　分數 {r['score']}　查詢 {r['query_id']}（左）　對照 {r['gallery_id']}（右）", fill="black", font=font)
    name = f"dfdc_pair_{'low' if grp == '最低' else 'high'}_{r['score'].zfill(3)}_{r['query_id']}_{r['gallery_id']}.jpg"
    im.save(O / name, quality=88); cards.append((grp, r, name))
def sec(g):
    out = ""
    for grp, r, n in cards:
        if grp != g: continue
        out += f'<div class="c"><p><b>分數 {r["score"]}</b>　查詢 {r["query_id"]}（{html.escape(r["query_ref"])}）／對照 {r["gallery_id"]}（{html.escape(r["gallery_ref"])}）　疊合相關 {r["ncc_overlap"]}</p><img src="{n}"></div>'
    return out
page = f"""<!doctype html><meta charset="utf-8"><title>DFDC 未知 23 組：最高與最低各 5 組</title>
<style>body{{font-family:-apple-system,"PingFang TC",sans-serif;max-width:1100px;margin:20px auto;padding:0 16px}}img{{max-width:100%;border:1px solid #ccc}}.c{{margin:18px 0}}</style>
<h1>DFDC 對照（A 現行、門檻 24、23 組「未知」）</h1>
<p>左＝查詢影格，右＝對照清單影格；各取分數最低 5 組與最高 5 組。請自己判斷：是同一個房間／場景（疑似，介面可接受），還是明顯不同場景（真誤認）？圖來自 <code>dfdc_frames/</code>，頁面不連外。</p>
<h2>分數最高 5 組</h2>{sec("最高")}<h2>分數最低 5 組</h2>{sec("最低")}
<p>23 組完整分數：{", ".join(r["score"] for r in rows)}</p>"""
(O / "dfdc_review.html").write_text(page, encoding="utf-8")
print(len(cards), [(g, r["score"]) for g, r, _ in cards])
