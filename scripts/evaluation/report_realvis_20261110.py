"""Full-photo gallery and source-balanced fixed-mask diagnostics."""
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote,unquote
import html
import json
import re
import shutil
from evaluate_realvis_20261110 import ROOT,OUT,OLD,read,write,sha,picture

LABELS={'base':'原 SDXL 底模','realvis':'RealVisXL 底模','r4_reproduced':'原 SDXL + rank 4（额外参考）'}

def main():
    from PIL import Image,ImageDraw,ImageFont
    protocol=read(OUT/'protocol.json');psha=sha(OUT/'protocol.json')
    assert read(OUT/'completion.json')['complete']
    records=[];lookup={}
    for row in protocol['cases']:
        candidate=read(OUT/row['group']/row['id']/'realvis.json')
        assert candidate['protocol_sha256']==psha
        refs={**row['references'],'realvis':candidate}
        for arm,r in refs.items():
            assert sha(r['output'])==r['output_sha256']
            assert r['input_sha256']==sha(row['input']) and r['mask_sha256']==sha(row['mask'])
            lookup[row['group'],row['id'],arm]=r
            if row['group']=='held':
                records.append(dict(id=row['id'],source=row['source'],kind=row['kind'],arm=arm,
                    **r['selected_metrics']))
    def aggregate(group):
        values=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for r in group:
            for key in ('normal_mae','damage_mse','all_damage_mse'):
                if r[key] is not None:values[key][r['arm']][r['source']].append(r[key])
        result={}
        for key,arms in values.items():
            result[key]={}
            for arm,sources in arms.items():
                means={s:sum(v)/len(v) for s,v in sources.items()}
                result[key][arm]=dict(mean=sum(means.values())/len(means),source_means=means,n_sources=len(means))
        return result
    summary=aggregate(records)
    changes={}
    for key,s in summary.items():
        candidate=s['realvis'];base=s['base'];common=set(candidate['source_means']) & set(base['source_means'])
        changes[key]=dict(percent=(candidate['mean']/base['mean']-1)*100,
            improved_sources=sum(candidate['source_means'][s]<base['source_means'][s] for s in common),
            n_sources=len(common))
    write(OUT/'metrics.json',records);write(OUT/'summary.json',summary);write(OUT/'changes.json',changes)
    write(OUT/'by_damage_kind.json',{kind:aggregate([r for r in records if r['kind']==kind]) for kind in sorted({r['kind'] for r in records})})
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    paths=[]
    def local(source,dest):
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(source,dest)
        assert sha(source)==sha(dest)
        return dest
    def url(path):
        paths.append(path);return quote(path.relative_to(OUT).as_posix())
    def panel(label,path):
        u=url(path)
        return f'<figure><figcaption>{html.escape(label)}</figcaption><a href="{u}" target="_blank"><img loading="lazy" src="{u}" alt="{html.escape(label)}"></a></figure>'
    sections=[]
    for row in protocol['cases']:
        folder=OUT/'display'/row['group']/row['id']
        original=local(Path(row['input']),folder/('original'+Path(row['input']).suffix))
        mask=local(Path(row['mask']),folder/'mask.png')
        arms={arm:local(Path(lookup[row['group'],row['id'],arm]['output']),folder/f'{arm}.png') for arm in LABELS}
        trio=[('原图',original),(LABELS['base'],arms['base']),(LABELS['realvis'],arms['realvis'])]
        # Entire photos, letterboxed identically; no crop or selective detail presentation.
        width,height=500,740
        sheet=Image.new('RGB',(width*3,height),'#f7f6f1');draw=ImageDraw.Draw(sheet)
        for i,(label,path) in enumerate(trio):
            draw.text((i*width+12,10),label,font=font,fill='#263630')
            image=picture(path);image.thumbnail((width-24,height-62),Image.Resampling.LANCZOS)
            sheet.paste(image,(i*width+(width-image.width)//2,52+(height-62-image.height)//2))
        comparison=OUT/'comparison'/f"{row['group']}_{row['id']}.jpg"
        comparison.parent.mkdir(parents=True,exist_ok=True);sheet.save(comparison,quality=96)
        body=f'<section data-group="{row["group"]}" id="{row["id"]}"><h2>{row["id"]} · '+('真实照片' if row['group']=='real' else '配对诊断 / '+row['kind'])+'</h2>'
        body+='<div class="grid">'+''.join(panel(label,path) for label,path in trio)+'</div>'
        body+=f'<p><a href="{url(comparison)}">打开完整三栏图片</a> · <a href="{url(mask)}">查看固定自动掩膜</a></p>'
        detail=[(LABELS['r4_reproduced'],arms['r4_reproduced'])]
        if row['group']=='held':detail.append(('干净参考',local(Path(row['target']),folder/('target'+Path(row['target']).suffix))))
        body+='<details><summary>展开旧 LoRA 参考'+('与干净目标' if row['group']=='held' else '')+'</summary><div class="grid">'+''.join(panel(label,path) for label,path in detail)+'</div></details></section>'
        sections.append(body)
    table='<table><tr><th>模型</th><th>选区内正常区域 MAE ↓</th><th>选区内破损 MSE ↓</th></tr>'
    for arm,label in LABELS.items():table+=f'<tr><td>{label}</td><td>{summary["normal_mae"][arm]["mean"]:.2f}</td><td>{summary["damage_mse"][arm]["mean"]:.2f}</td></tr>'
    table+='</table>'
    review=read(OUT/'visual_review.json') if (OUT/'visual_review.json').exists() else None
    conclusion=html.escape(review['conclusion']) if review else '推理与数值统计已完成，重点照片视觉复核进行中。'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RealVisXL 与原 SDXL · 固定检测对照</title><style>
body{font:16px/1.65 system-ui;background:#f7f6f1;color:#263630;margin:24px}main{max-width:1800px;margin:auto}section{background:white;padding:18px;margin:24px 0;border-radius:12px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}figure{margin:0}img{width:100%;height:600px;object-fit:contain;background:#efefeb}figcaption{font-weight:600}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px 16px}a{color:#126e61}button{padding:10px 18px;margin:8px;cursor:pointer}@media(max-width:800px){.grid{grid-template-columns:1fr}img{height:auto}}</style><main>
<h1>RealVisXL 与原 SDXL：固定自动检测、同一旧推理配置</h1>
<p>主对照两边均不加载 LoRA。整图等比例缩放并补边至 256，strength 0.4，计划 10 步 / 实际 4 步，CFG 7.5，seed 42，FP16 推理；同一提示词、调度时间步和掩码，关闭额外增强。此前 rank 4 仅作额外参考。</p>
<p>60 张真实照片＋24 张自动掩码配对诊断图。全图展示，点击可查看原尺寸。真实照片没有干净真值；诊断按 6 个来源等权汇总，已反复查看，不是盲测。掩码外像素不变由合成约束保证，不代表模型学会保护结构。结论仅限该 256 旧配置，不代表各底模的最佳能力。</p>'''
    page+=f'<p><strong>{conclusion}</strong></p>'+table
    page+='<p><button onclick="show(\'real\')">真实照片 60</button><button onclick="show(\'held\')">配对诊断 24</button><button onclick="show(\'all\')">全部</button></p>'+''.join(sections)
    page+='''</main><script>function show(g){document.querySelectorAll('section[data-group]').forEach(s=>s.hidden=g!=='all'&&s.dataset.group!==g)}show('real')</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    for value in re.findall(r'(?:src|href)="([^"]+)"',page):assert (OUT/unquote(value)).is_file(),value
    write(OUT/'delivery_verification.json',dict(all_links_exist=True,links=len(paths),new_outputs=84,
        verified_reference_outputs=168,full_photos=True,source_masks_unchanged=True))
    print(json.dumps(dict(summary=summary,changes=changes),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
