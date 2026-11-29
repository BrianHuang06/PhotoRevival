"""Expand mild restoration examples with the same fixed enhancement baseline."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from pilot_global_enhancement import mild, digest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'artifacts/evaluations'
OUT = BASE/'focused_mild30_20261102'
CASES = [
('E060','山地天空','自然与生活'),('E063','瀑布','自然与生活'),('N009','林间鹿群','自然与生活'),('N073','果园采摘','自然与生活'),
('E108','雪地建筑','建筑'),('E109','廊柱建筑','建筑'),('E003','建筑工地','建筑'),('N084','城市街景','建筑'),
('E112','林地远景','自然与生活'),('E113','牌楼','建筑'),('E114','室内人物立体照片','室内'),('E116','住宅','建筑'),
('E117','多人合照','人物与合照'),('E118','双人合影','人物与合照'),('E119','室内花卉陈设','室内'),('E120','展厅人物','室内'),
('E121','教堂远景','建筑'),('E124','木楼','建筑'),('E125','古塔','建筑'),('E126','碑刻','建筑'),
('E127','桥梁','建筑'),('E128','户外人物合照','人物与合照'),('E129','石墙旁人物','人物与合照'),('E130','室内机械','室内'),
('E141','女孩肖像','人物与合照'),('E143','站姿女性','人物与合照'),('E145','女性半身像','人物与合照'),
('E146','服饰人物','人物与合照'),('E147','坐姿男子','人物与合照'),('E149','石拱门','建筑')]

def main():
    OUT.mkdir(exist_ok=True)
    rows = {}
    for src,dst in [('expanded_real150_20261102','expanded_real150_own_A_20261102'),('more150_own_A_20261102','more150_own_A_20261102')]:
        for r in json.loads((BASE/src/'protocol.json').read_text(encoding='utf-8-sig'))['items']:
            rows[r['review_id']] = r,dst
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    records,cards = [],[]
    old_ids = set(json.loads((BASE/'focused_mild_restoration_20261102/scope.json').read_text(encoding='utf-8'))['working_examples'])
    for rid,title,group in CASES:
        row,directory = rows[rid]
        src,res = ROOT/'MarkedImages'/row['export_path'],BASE/directory/rid/'own_A.png'
        hashes = digest(src),digest(res)
        original,result = [Image.open(p).convert('RGB') for p in (src,res)]
        assert original.size==result.size
        original.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        result = result.resize(original.size,Image.Resampling.LANCZOS)
        enhanced,params = mild(np.array(result))
        images = [original,result,Image.fromarray(enhanced)]
        folder = OUT/rid
        folder.mkdir(exist_ok=True)
        names = ['original','repair','mild']
        labels = ['原图','现有 A 修复','A + 温和增强']
        cw,ch = 620,min(860,round(original.height*620/original.width))
        canvas = Image.new('RGB',(cw*3+40,ch+60),'#f7f5ef')
        draw = ImageDraw.Draw(canvas)
        for j,(im,name,label) in enumerate(zip(images,names,labels)):
            im.save(folder/f'{name}.png')
            thumb = ImageOps.contain(im,(cw,ch),Image.Resampling.LANCZOS)
            x = 10+j*(cw+10)
            canvas.paste(thumb,(x+(cw-thumb.width)//2,50+(ch-thumb.height)//2))
            draw.text((x,10),label,font=font,fill='#23382e')
        canvas.save(folder/'comparison.jpg',quality=95)
        assert hashes == (digest(src),digest(res))
        records.append(dict(id=rid,title=title,group=group,new_to_focus=rid not in old_ids,source=str(src),repair=str(res),source_sha256=hashes[0],repair_sha256=hashes[1],enhancement_parameters=params,working_size=original.size,source_dataset_class=row.get('dataset_class'),source_labels_are_weak=True))
        links=' · '.join(f'<a href="{rid}/{n}.png">{label}</a>' for n,label in zip(names,labels))
        cards.append(f'<article data-group="{group}"><h2>{rid} · {title}'+(' · 新增' if rid not in old_ids else '')+f'</h2><p>{links}</p><a href="{rid}/comparison.jpg"><img loading="lazy" src="{rid}/comparison.jpg" alt="完整画面对比"></a></article>')
    counts = dict(Counter(r['group'] for r in records))
    buttons = '<button data-group="全部">全部 30 张</button>'+''.join(f'<button data-group="{g}">{g} {n} 张</button>' for g,n in counts.items())
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>30张温和增强完整对比</title><style>body{max-width:1900px;margin:20px auto;padding:18px;background:#f7f5ef;color:#23382e;font:18px/1.7 sans-serif}article{padding:18px;background:white;margin:24px 0}img{width:100%;height:auto}a{color:#176746}nav{position:sticky;top:0;background:#f7f5ef;padding:12px;display:flex;gap:10px;flex-wrap:wrap}button{font:inherit;padding:8px 14px;cursor:pointer}[hidden]{display:none}</style><h1>30张温和增强 · 完整照片对比</h1><p>在原8张基础上增加22张，包含人物、合照、室内、建筑和自然生活场景。左原图，中现有A修复，右A修复后温和增强。完整画面，统一最长边1024处理；点击图片可放大。</p><p>继续暂缓密集划痕、大片剥落及严重磨损。本批包括相对完好的对照照片，用来检查不必要的增强；不是30张确认破损照片，也不是成功榜。相同增强参数，无新训练、人工补标或默认流程修改。既有A修复可能有误修，应结合中列判断问题来源。</p><nav>'''+buttons+'</nav>'+''.join(cards)+'''<script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>document.querySelectorAll('article').forEach(a=>a.hidden=b.dataset.group!=='全部'&&a.dataset.group!==b.dataset.group));</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    manifest=dict(count=30,new_cases=22,groups=counts,records=records,training=False,manual_masks=False,default_changed=False,originals_preserved=True,selection='Visual screening of existing full-frame overview sheets; examples, not blind benchmark',enhancement='Same mild() implementation as global_enhancement24_20261102')
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    assert len(records)==30 and len({r['id'] for r in records})==30
    assert sum(r['new_to_focus'] for r in records)==22
    assert all((OUT/rid/'comparison.jpg').is_file() for rid,_,_ in CASES)
    focus_path = ROOT/'docs/restoration_current_focus.json'
    focus = json.loads(focus_path.read_text(encoding='utf-8'))
    assert not set(focus['deferred_examples']) & {r['id'] for r in records}
    focus.update(working_examples=[r['id'] for r in records],working_example_count=30,current_gallery=str(OUT/'index.html'),limitations='30例含相对完好的对照图，不是30张确认破损图或成功案例；源标签为弱标签。筛除困难类型后不得推断全数据集成功率。')
    focus_path.write_text(json.dumps(focus,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(count=30,new=22,groups=counts,page=str(OUT/'index.html')),ensure_ascii=False))

if __name__=='__main__':main()
