"""Build source-balanced metrics and an entirely local full-photo gallery."""
from collections import defaultdict
import html
import json
from pathlib import Path
import shutil
from urllib.parse import quote
from evaluate_sdxl_legacy_repro_20261110 import OUT, ROOT, PREVIOUS, ARMS, rows, read, write, sha, picture

LABELS = {'input':'原图', 'base':'基础 SDXL · 旧推理', 'r8_old_inference':'同一 rank 8 · 旧推理',
          'r4_reproduced':'恢复 rank 4 训练 · 旧推理', 'r8_native512':'上一轮 rank 8 · 512 分块',
          'A':'历史 A 对照', 'historical_old':'原 rank 4 历史记录（权重已缺失）'}

def aggregate(records, group, key):
    arms = defaultdict(lambda:defaultdict(list))
    for r in records:
        if r['group'] == group and r['scores'].get(key) is not None:
            arms[r['arm']][r['source']].append(r['scores'][key])
    return {arm:dict(mean=sum(sum(v)/len(v) for v in source.values())/len(source),
                     n_sources=len(source),source_means={s:sum(v)/len(v) for s,v in source.items()})
            for arm,source in arms.items()}

def main():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from evaluate_reconstruction_lora_pilot import metrics
    from evaluate_sdxl_r8_full_20261109 import metric
    all_rows = rows()
    records = []
    lookup = {}
    for row in all_rows:
        for arm in ARMS:
            path = OUT / row['group'] / row['id'] / str(row['seed']) / f'{arm}.json'
            r = read(path)
            assert sha(r['output']) == r['output_sha256']
            assert r['input_sha256'] == sha(row['input']) and r['mask_sha256'] == sha(row['mask'])
            lookup[row['group'],row['id'],row['seed'],arm] = r
            if row['group'] != 'real':
                records.append(dict(group=row['group'],id=row['id'],source=row['source'],seed=row['seed'],arm=arm,
                    scores=dict(r['primary_metrics'],**r['selected_metrics'])))
        if row['group'] == 'real' or row['seed'] != 42:
            continue
        original, clean, support = picture(row['input']), picture(row['target']), picture(row['mask'],'L')
        x,y,m = np.asarray(original),np.asarray(clean),np.asarray(support)>0
        damage = np.max(abs(x.astype(int)-y.astype(int)),axis=2)>2
        earlier = PREVIOUS / ('validation' if row['group']=='dev' else 'held') / row['id']
        for arm,path in [('input',row['input']),('A',earlier/'A.png'),('r8_native512',earlier/'lora.png')]:
            image = picture(path)
            z = np.asarray(image)
            assert np.array_equal(z[~m], x[~m])
            scores = dict(metrics(clean,image,original,support), normal_mae=metric(z,y,m & ~damage),
                          damage_mse=metric(z,y,m & damage,2),all_damage_mse=metric(z,y,damage,2))
            records.append(dict(group=row['group'],id=row['id'],source=row['source'],seed=42,arm=arm,scores=scores))
    old = read(ROOT/'artifacts/evaluations/reconstruction_lora_pilot_20261017/evaluation_records.json')
    wanted = {r['id'] for r in all_rows if r['group']=='dev'}
    for r in old:
        if r.get('method') == 'old' and r['id'] in wanted:
            records.append(dict(group='dev',id=r['id'],source=r['source_id'],seed=r['seed'],
                                arm='historical_old',scores=r['primary_metrics']))
    summary = {group:{key:aggregate(records,group,key) for key in
               ('masked_mse','normal_mae','damage_mse','all_damage_mse')} for group in ('held','dev')}
    old_mean = read(ROOT/'artifacts/evaluations/reconstruction_lora_pilot_20261017/evaluation_summary.json')['means']['old']['masked_mse']
    assert abs(summary['dev']['masked_mse']['historical_old']['mean']-old_mean) < 1e-8
    changes = {}
    for group, key in [('held','normal_mae'),('held','damage_mse'),('held','all_damage_mse'),('dev','masked_mse')]:
        s = summary[group][key]
        for a,b in [('r4_reproduced','r8_native512'),('r8_old_inference','r8_native512'),
                    ('r4_reproduced','r8_old_inference'),('r4_reproduced','base'),('r4_reproduced','historical_old')]:
            if a in s and b in s:
                common = set(s[a]['source_means']) & set(s[b]['source_means'])
                changes[f'{group}/{key}/{a}_vs_{b}'] = dict(percent=(s[a]['mean']/s[b]['mean']-1)*100,
                    improved_sources=sum(s[a]['source_means'][i]<s[b]['source_means'][i] for i in common),
                    n_sources=len(common))
    write(OUT/'metrics.json',records)
    write(OUT/'summary.json',summary)
    write(OUT/'changes.json',changes)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    regular = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    links=[]
    def copy_panel(source,dest):
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            shutil.copy2(source,dest)
        return dest
    def link(path):
        rel=Path(path).relative_to(OUT).as_posix()
        links.append(str(path))
        return quote(rel)
    def panel(label,path):
        u=link(path)
        return f'<figure><figcaption>{html.escape(label)}</figcaption><a href="{u}" target="_blank"><img loading="lazy" src="{u}"></a></figure>'
    def comparison(row,panels):
        # Every panel is the entire photograph. No crop; native PNG links retained.
        width,height=470,650
        sheet=Image.new('RGB',(width*len(panels),height+65),'#f7f6f1')
        draw=ImageDraw.Draw(sheet)
        for i,(label,path) in enumerate(panels):
            draw.text((i*width+10,8),label,font=regular,fill='#25332e')
            im=picture(path)
            scale=min((width-20)/im.width,(height-15)/im.height)
            im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
            sheet.paste(im,(i*width+(width-im.width)//2,55+(height-15-im.height)//2))
        dest=OUT/'comparison'/f'{row["group"]}_{row["id"]}.jpg'
        dest.parent.mkdir(parents=True,exist_ok=True);sheet.save(dest,quality=95)
        return dest
    sections=[]
    for row in all_rows:
        if row['seed']!=42:
            continue
        folder=OUT/'display'/row['group']/row['id']
        original=copy_panel(row['input'],folder/'original.png')
        mask=copy_panel(row['mask'],folder/'mask.png')
        rr=Path(lookup[row['group'],row['id'],42,'r4_reproduced']['output'])
        r8old=Path(lookup[row['group'],row['id'],42,'r8_old_inference']['output'])
        base=Path(lookup[row['group'],row['id'],42,'base']['output'])
        earlier=PREVIOUS/('validation' if row['group']=='dev' else row['group'])/row['id']
        r8=copy_panel(earlier/'lora.png',folder/'r8_native512.png')
        a_source=row['A']['path'] if row['group']=='real' else earlier/'A.png'
        a=copy_panel(a_source,folder/'A.png')
        trio=[('原图',original),('上一轮 rank 8 · 512 分块',r8),('恢复旧配置 · rank 4',rr)]
        four=[('原图',original),('上一轮 rank 8 · 512 分块',r8),('同一 rank 8 · 旧推理',r8old),('恢复旧配置 · rank 4',rr)]
        comparison_path=comparison(row,four)
        detail=[('基础 SDXL · 旧推理',base),('同一 rank 8 · 旧推理',r8old),('历史 A 对照',a)]
        if row['group']!='real':
            detail.append(('干净目标',copy_panel(row['target'],folder/'target.png')))
        body=f'<section data-group="{row["group"]}" id="{row["id"]}"><h2>{row["id"]} · {row["group"]}</h2>'
        body+='<div class="grid">'+''.join(panel(label,path) for label,path in trio)+'</div>'
        mask_label='原有已知破损掩码' if row['group']=='dev' else '同一自动检测掩码'
        body+=f'<p><a href="{link(comparison_path)}" target="_blank">完整四栏对比图</a> · <a href="{link(mask)}">{mask_label}</a></p>'
        body+='<details><summary>展开基础模型、同一 rank 8 的旧推理及历史 A</summary><div class="grid">'+''.join(panel(label,path) for label,path in detail)+'</div></details></section>'
        sections.append(body)
    def table(group,key):
        s=summary[group][key]
        return '<table><tr><th>方法</th><th>'+key+' ↓</th><th>来源数</th></tr>'+''.join(
            f'<tr><td>{LABELS.get(arm,arm)}</td><td>{v["mean"]:.3f}</td><td>{v["n_sources"]}</td></tr>' for arm,v in s.items())+'</table>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>旧配置复现 · 完整照片对照</title>
<style>body{font:16px/1.65 system-ui;background:#f7f6f1;color:#263630;margin:24px}main{max-width:1800px;margin:auto}h1{font-size:28px}section{background:white;padding:18px;margin:28px 0;border-radius:12px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}figure{margin:0}img{width:100%;height:570px;object-fit:contain;background:#efefeb}figcaption{font-weight:600;margin:8px 0}table{border-collapse:collapse;margin:16px 0}td,th{padding:7px 18px;border:1px solid #ccc}a{color:#126e61}button{padding:9px 20px;margin-right:8px;cursor:pointer}@media(max-width:800px){.grid{grid-template-columns:1fr}img{height:auto}}</style><main>
<h1>恢复旧训练与推理配置：完整照片对照</h1><p>256 / rank 4 / 429 次更新；训练 BF16，推理按历史 FP16。旧权重已缺失，本次为重新训练复现。固定检测掩码，关闭温和增强。所有面板均为完整照片，点击可打开原尺寸文件。</p>
<p>60 张真实照片＋24 张自动掩码诊断图＋36 对使用已知破损掩码的旧开发集（两个推理种子）。真实照片没有干净真值；旧开发集已反复查看，不是盲测。缩小整图会损失局部细节，掩码外不变由写回保证。</p>'''
    old_value=summary['dev']['masked_mse']['historical_old']['mean']
    new_value=summary['dev']['masked_mse']['r4_reproduced']['mean']
    page+=f'<p><strong>结论：旧开发集指标基本恢复（{old_value:.2f} → {new_value:.2f}）。</strong> 自动掩码诊断相对上一轮去痕误差下降59.4%，正常误差上升39.0%。真实照片仍有裂痕残留、字迹/铆钉误伤和新增斑点；保留作研究对照，暂不推广。视觉检查覆盖相同的13张重点真实照片，并非60张全部人工验收。</p>'
    page+='<details><summary>查看数值对照和统计口径</summary><p>先在每个来源内平均，再对来源等权平均；越低越好。自动掩码的正常结构误伤与划痕误差分别衡量。历史数值保留，但 BF16 重训不是原权重的逐位恢复。</p>'
    page+=table('held','normal_mae')+table('held','damage_mse')+table('dev','masked_mse')+'</details>'
    page+='<p><button onclick="show(\'real\')">真实照片 60</button><button onclick="show(\'held\')">自动掩码诊断 24</button><button onclick="show(\'dev\')">历史配对 36</button><button onclick="show(\'all\')">全部</button></p>'
    page+=''.join(sections)+'''</main><script>function show(g){document.querySelectorAll('section[data-group]').forEach(s=>s.hidden=g!=='all'&&s.dataset.group!==g)}show('real')</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    assert all(Path(p).is_file() for p in links)
    write(OUT/'delivery_verification.json',dict(local_links=len(links),all_exist=True,
        new_outputs=len(lookup),expected_outputs=468,full_photo_panels=True,original_images_and_masks_verified=True))
    print(json.dumps(dict(summary=summary,changes=changes),ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
