import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/evaluations'
OUT = BASE / 'own_A_positive_details_20261102'
OUT.mkdir(exist_ok=True)
items = {x['review_id']: x for x in json.loads((BASE/'expanded_real150_20261102/protocol.json').read_text(encoding='utf-8-sig'))['items']}
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
cases = [('E108', '雪地建筑：天空斑点', (.44,.02,.93,.25)), ('E060', '山地风景：天空杂点', (.12,.04,.83,.26)), ('E109', '廊柱建筑：天空细划痕', (.07,.14,.49,.23))]
records = []
for rid, title, frac in cases:
    source = ROOT/'MarkedImages'/items[rid]['export_path']
    result = BASE/'expanded_real150_own_A_20261102'/rid/'own_A.png'
    a, b = Image.open(source).convert('RGB'), Image.open(result).convert('RGB')
    assert a.size == b.size
    box = tuple(round(v * a.size[i%2]) for i,v in enumerate(frac))
    for mode in ['detail','full']:
        imgs = [im.crop(box) if mode == 'detail' else im.copy() for im in (a,b)]
        width = 650
        height = round(imgs[0].height * width / imgs[0].width)
        canvas = Image.new('RGB',(width*2+30,height+65),'#f6f4ef')
        draw = ImageDraw.Draw(canvas)
        for j,(im,label) in enumerate(zip(imgs,['原图','自动检测 + 我们的 A 修复'])):
            canvas.paste(im.resize((width,height),Image.Resampling.LANCZOS),(10+j*(width+10),55))
            draw.text((10+j*(width+10),12),label,font=font,fill='#222222')
        canvas.save(OUT/f'{rid}_{mode}.jpg',quality=96)
    records.append(dict(id=rid,title=title,source=str(source),result=str(result),display_only_crop=box))
(OUT/'selection.json').write_text(json.dumps(dict(note='Post-hoc local improvements, not whole-image success; display crops only, no inference or masks changed. Pipeline includes Telea and trained A.',items=records),ensure_ascii=False,indent=2),encoding='utf-8')
html = '<!doctype html><meta charset="utf-8"><title>非人像局部修复对比</title><style>body{max-width:1400px;margin:30px auto;background:#f6f4ef;font:18px sans-serif;color:#222}img{max-width:100%}section{margin:45px 0}</style><h1>非人像：局部改善较清楚的三例</h1><p>左侧原图，右侧自动检测后经 Telea + 我们训练的 A 修复。只展示已有输出，没有人工补标。局部改善不代表整张照片完全修好；建筑边缘仍需检查误修。</p>'
for r in records:
    rid = r['id']
    html += f'<section><h2>{rid} · {r["title"]}</h2><img src="{rid}_detail.jpg"><details><summary>查看整张照片对比，检查其余区域</summary><img src="{rid}_full.jpg"></details></section>'
(OUT/'index.html').write_text(html,encoding='utf-8')
print(OUT)
