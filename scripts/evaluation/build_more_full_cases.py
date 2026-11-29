"""Present existing automatic repairs as full-frame pairs, without changing inference."""
import json
import html
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'artifacts/evaluations'
OUT = BASE/'own_A_24_full_cases_20261102'
OUT.mkdir(exist_ok=True)
rows = {}
for source, output in [('expanded_real150_20261102','expanded_real150_own_A_20261102'),('more150_own_A_20261102','more150_own_A_20261102'),('more200_own_A_20261102','more200_own_A_20261102')]:
    for r in json.loads((BASE/source/'protocol.json').read_text(encoding='utf-8-sig'))['items']:
        rows[r['review_id']] = (r, output)
cases = [
('E108','雪地建筑','局部改善','天空斑点减少，建筑边缘存在误选风险。'),
('E060','山地风景','局部改善','天空杂点减少，整图变化较轻。'),
('E109','廊柱建筑','局部改善','天空细划痕减轻，仍有残留。'),
('E003','建筑工地','改善有限','部分天空细痕被选中，整体改善有限。'),
('E094','工业设备','需警惕误修','天空杂点减少，但设备边缘和细杆也被选中。'),
('N084','城市街景','需警惕误修','窗框及建筑边缘存在误选。'),
('E134','拱廊建筑','改善有限','整图变化不明显，不能当作明显成功。'),
('E002','砖墙建筑','需警惕误修','墙面文字、台阶或接缝被改变。'),
('E063','瀑布','改善有限','检测区域少，整体变化不大。'),
('N009','林间鹿群','改善有限','检测区域少，画面基本保持原样。'),
('N073','果园采摘','改善有限','有少量选区，整体变化不大。'),
('P028','海岸与动物','改善有限','主要选到边框和船体，主体改善有限。'),
('E135','路边树木','需警惕误修','正常树枝、杆状结构存在被去除的问题。'),
('P192','街头表演','改善有限','整体变化有限，需要留意人物和道具。'),
('E009','家庭聚会','需警惕误修','顶部文字和白衣区域存在误修。'),
('E047','多人合照与暗裂痕','局部改善','右侧衣服裂痕减轻但未修完整，手部和衣物细节有误修。'),
('N052','坐姿人物','局部改善','额头细线减轻，背景划痕仍在，手部有误选。'),
('P135','男性肖像','需警惕误修','部分背景划痕减少，但衣领、肩部正常边缘受影响。'),
('N025','黑衣人物','局部改善','部分细划痕减轻，底部残线和边缘磨损仍在。'),
('P048','厚白斑人物','明显未修好','右上方大片白色剥落仍未得到有效修复。'),
('E034','大片磨损人物','明显未修好','左侧大面积磨损和顶部白斑仍大量残留。'),
('P154','密集磨损肖像','明显未修好','少量细线改善，大量白色磨损仍在。'),
('P235','裂痕人物','明显未修好','右上方主要分叉裂痕漏检，改善很有限。'),
('N089','双人旧照','明显未修好','左侧大块白色缺损仍在。'),
]
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
records = []
for rid,title,status,note in cases:
    r, directory = rows[rid]
    src = ROOT/'MarkedImages'/r['export_path']
    dst = BASE/directory/rid/'own_A.png'
    a,b = [Image.open(p).convert('RGB') for p in (src,dst)]
    assert a.size == b.size
    w,h = 800, min(1100,round(a.height*800/a.width))
    canvas = Image.new('RGB',(1630,h+65),'#f7f5ef')
    draw = ImageDraw.Draw(canvas)
    for j,(im,label) in enumerate([(a,'原图'),(b,'自动检测 + Telea + 我们训练的 A')]):
        thumb = ImageOps.contain(im,(w,h),Image.Resampling.LANCZOS)
        canvas.paste(thumb,(10+j*810+(w-thumb.width)//2,55+(h-thumb.height)//2))
        draw.text((10+j*810,12),label,font=font,fill='#26332c')
    canvas.save(OUT/f'{rid}.jpg',quality=94)
    records.append(dict(id=rid,title=title,status=status,note=note,source=str(src),result=str(dst),provider=r.get('provider'),dataset_kind=r.get('dataset_kind'),full_frame=True))
for offset in range(0,len(cases),6):
    sheet = Image.new('RGB',(1200,6*340),'#f7f5ef')
    d = ImageDraw.Draw(sheet)
    for j,(rid,title,status,note) in enumerate(cases[offset:offset+6]):
        d.text((12,j*340+5),f'{rid}  {title} · {status}',font=small,fill='#26332c')
        im = ImageOps.contain(Image.open(OUT/f'{rid}.jpg'),(1180,300))
        sheet.paste(im,((1200-im.width)//2,j*340+35))
    sheet.save(OUT/f'overview_{offset//6+1}.jpg',quality=93)
page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>24个整图修复案例</title><style>body{max-width:1650px;margin:24px auto;padding:16px;background:#f7f5ef;color:#26332c;font:18px/1.7 sans-serif}img{max-width:100%;height:auto}article{background:white;padding:20px;margin:28px 0}a{color:#146249}nav{display:flex;gap:15px;flex-wrap:wrap}</style><h1>24个完整照片修复案例</h1><p>已有500张结果中选取24张展示，比此前3张增加21张；没有新增推理或手工补标。左原图，右自动检测后经 Telea + 自有 A 模型处理。所有照片完整保留画面比例，无裁切。这里包含改善、局限和失败，不是成功案例榜。真实历史照片不等于所有痕迹均为物理破损，数据集破损标签未逐张确认。</p><nav>'''
page += ''.join(f'<a href="#s{i}">第{i}组（6张）</a>' for i in range(1,5))+'</nav>'
for i,r in enumerate(records):
    if i%6==0: page += f'<h2 id="s{i//6+1}">第{i//6+1}组</h2>'
    rid = r['id']
    page += f'<article><h2>{rid} · {r["title"]} · {r["status"]}</h2><p>{r["note"]}</p><a href="{rid}.jpg"><img loading="lazy" src="{rid}.jpg" alt="{r["title"]}整图对比"></a></article>'
page += '</html>'
(OUT/'index.html').write_text(page,encoding='utf-8')
(OUT/'manifest.json').write_text(json.dumps(dict(count=len(records),new_inference=False,manual_masks=False,selection='Post-hoc illustrative cases, not success-rate estimate',cases=records),ensure_ascii=False,indent=2),encoding='utf-8')
assert len(records)==24 and len({r['id'] for r in records})==24
assert all((OUT/f'{r["id"]}.jpg').is_file() for r in records)
print(f'Created and verified {len(records)} full-frame pairs, 4 overview sheets, and index: {OUT}')
