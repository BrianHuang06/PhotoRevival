"""Present all geometry candidates, source-level comparisons, and real transfer."""
from pathlib import Path
import json
import os
import statistics
import numpy as np
from PIL import Image,ImageDraw
import oracle_repair_diagnostic as exp

OUT=exp.OUT/'telea_geometry'
NAMES={'1024_expanded':'1024 · 扩展掩码','512_expanded':'512 · 扩展掩码',
       '1024_tight':'1024 · 不额外扩展','512_tight':'512 · 不额外扩展'}


def main():
    p=exp.read(exp.OUT/'protocol.json')
    cp=exp.read(OUT/'protocol.json')
    assert exp.sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    assert exp.sha(exp.OUT/'records.json')==cp['parent_records_sha256']
    rows=exp.read(OUT/'records.json')
    selection=exp.read(OUT/'selection.json')
    lookup={(r['sample_id'],r['mask'],r['variant']):r for r in rows}
    core=exp.read(exp.OUT/'summary.json')
    prior=exp.read(exp.OUT/'records.json')
    sd={(r['sample_id'],r['mask'],r['seed']):r for r in prior if r['method']=='sdxl'}
    groupstats={}
    for kind in ('synthetic','texture','combined'):
        groupstats[kind]={}
        for branch in ('auto','oracle'):
            groupstats[kind][branch]={}
            for variant in NAMES:
                rs=[r for r in rows if r['mask']==branch and r['variant']==variant and (kind=='combined' or r['kind']==kind)]
                groupstats[kind][branch][variant]={area:sum(r['scores'][area]['mse']*r['scores'][area]['pixels'] for r in rs)/sum(r['scores'][area]['pixels'] for r in rs)
                    for area in ('damage','normal','all')}
    selected=selection['selected']
    comparisons={}
    for baseline in ('sdxl_auto','input'):
        relative=[]
        for s in core['by_source']:
            before=s['scores'][baseline]['all']['mse']
            after=lookup[s['sample_id'],'auto',selected]['scores']['all']['mse']
            relative.append((before-after)/before)
        comparisons[baseline]=dict(source_wins=sum(x>1e-8 for x in relative),source_losses=sum(x<-1e-8 for x in relative),
            median_source_relative_reduction=statistics.median(relative),by_source_relative_reduction=relative)
    exp.write(OUT/'summary.json',dict(groups=groupstats,selected_auto_vs=comparisons,selected=selected,
        limitations='Selection and evaluation share eight observed development sources; not an independent test. Real transfer qualitative only.'))
    web=[]
    (OUT/'comparisons').mkdir(exist_ok=True)
    for s in p['samples']:
        sid=s['sample_id']
        item=dict(id=sid,kind=s['kind'],input=f'../assets/{sid}_input.png',clean=f'../assets/{sid}_clean.png',results={},sdxl={})
        for branch in ('auto','oracle'):
            for variant in NAMES:
                r=lookup[sid,branch,variant]
                assert exp.sha(r['roi_path'])==r['roi_sha256']
                item['results'][branch+'_'+variant]=dict(path=os.path.relpath(r['roi_path'],OUT).replace('\\','/'),scores=r['scores'])
            for seed in exp.SEEDS:
                r=sd[sid,branch,seed]
                item['sdxl'][branch+'_'+str(seed)]=dict(path=f'../assets/{sid}_sdxl_{branch}_{seed}.png',scores=r['scores'])
            files=[s['crop_input_path'],s['clean_path'],sd[sid,branch,42]['roi_path']]+[lookup[sid,branch,v]['roi_path'] for v in ('1024_expanded','1024_tight','512_tight')]
            labels=['Damaged input','Pre-injection reference','SDXL seed42','Telea1024 expanded','Telea1024 tight','Telea512 tight']
            canvas=Image.new('RGB',(1560,1120),'#f3f1ed')
            draw=ImageDraw.Draw(canvas)
            for i,(f,label) in enumerate(zip(files,labels)):
                x=(i%3)*520;y=(i//3)*550
                canvas.paste(exp.rgb(f),(x+4,y+28))
                draw.text((x+8,y+8),label,fill='black')
            draw.text((8,1102),sid+' | mask='+branch,fill='black')
            canvas.save(OUT/'comparisons'/f'{sid}_{branch}.jpg',quality=95)
        web.append(item)
    real=exp.read(OUT/'real_transfer.json')
    table=[]
    for kind,label in [('synthetic','连续划痕'),('texture','纹理磨损')]:
        for variant,name in NAMES.items():
            v=groupstats[kind]['auto'][variant]
            table.append(f'<tr><td>{label}</td><td>{name}</td><td>{v["damage"]:.2f}</td><td>{v["normal"]:.2f}</td><td>{v["all"]:.2f}</td></tr>')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>传统修复：掩码扩展与分辨率复验</title>
<style>body{margin:0;background:#f5f3ee;color:#202624;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1580px;margin:auto;padding:28px}h1{font-size:30px}a{color:#14644d}.note{background:#fff5d8;padding:16px;border-left:4px solid #b89028}.controls{display:flex;gap:18px;flex-wrap:wrap;align-items:center;background:#f5f3eef5;padding:15px 0;position:sticky;top:0}select{font:inherit;padding:8px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.card{background:white;padding:12px;border:1px solid #ddd;border-radius:8px}.card img{width:100%;display:block}.card h3{font-size:16px;margin:0 0 8px}.stat{font-size:13px;color:#535e57;margin-top:8px}table{border-collapse:collapse;background:white;margin:20px 0}th,td{border-bottom:1px solid #ddd;padding:8px 16px;text-align:left}.real{max-width:1040px;width:100%}@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:550px){.grid{grid-template-columns:1fr}main{padding:14px}}</style>
<main><a href="../index.html">← 返回检测 / 修复主对照</a><h1>找到一个问题：传统修复不应照搬 SDXL 的掩码扩展</h1>
<p>保留检测结果，只改变生成时是否额外扩展掩码，以及工作分辨率。8 张开发图 × 2 类掩码 × 4 种设置，共 64 个 CPU 对照，复用其中 16 个。</p>
<p><strong>自动掩码下，1024 不扩展比原扩展设置 8/8 张改善，整图误差降幅中位数 38.8%。</strong>相对当前 SDXL，7/8 张改善；纹理组仍有过度修复，不能直接替换正式默认。</p>
<p class="note">参数选择与评价使用同一批已见开发图，尚非独立验证。已知掩码仅用于诊断。下方 4 张真实图沿用自动检测，没有人工掩码；没有真实真值，不计算准确率。</p>
<details><summary>查看全部分辨率 / 扩展设置的自动掩码指标</summary><table><thead><tr><th>退化类型</th><th>设置</th><th>破损区 MSE</th><th>正常区 MSE</th><th>整图 MSE</th></tr></thead><tbody>TABLE</tbody></table><p>MSE 越低越好；破损区包括漏检，正常区指新增注入之外。SDXL 扩展规则未改变，此处只检验 Telea 的设置。</p></details>
<div class="controls"><label>照片 <select id="sample"></select></label><label>掩码 <select id="mask"><option value="auto">自动检测</option><option value="oracle">已知合成掩码（诊断）</option></select></label><label>SDXL 种子 <select id="seed"><option>42</option><option>123</option></select></label></div>
<div id="cards" class="grid"></div><details><summary>查看 512 分辨率的两个对照</summary><div id="extra" class="grid"></div></details>
<h2>真实破损照片复验</h2><p>四栏依次为：原图、自动 SDXL、自动 Telea 扩展版、自动 Telea 不扩展版。对照图可点击放大。树枝、面部、木架等正常结构仍可能被改动；斑点填充仍可能模糊。</p>
<div class="controls"><label>真实图 <select id="real"></select></label><label>SDXL 种子 <select id="realSeed"><option>42</option><option>123</option></select></label></div><a id="realLink" target="_blank"><img id="realImage" class="real" alt="真实照片四栏复验"></a>
<p><a href="summary.json">完整指标</a> · <a href="selection.json">预设条件与参数选择</a> · <a href="../findings.md">结论与限制</a></p></main>
<script>const DATA=PAYLOAD,REAL=REALS;const el=id=>document.getElementById(id);for(const [i,s] of DATA.entries()){const o=document.createElement('option');o.value=i;o.textContent=s.id;el('sample').append(o)}for(const id of REAL){const o=document.createElement('option');o.value=id;o.textContent=id;el('real').append(o)}
const card=(title,path,sc)=>`<article class="card"><h3>${title}</h3><a href="${path}" target="_blank"><img src="${path}" alt="${title}"></a><div class="stat">${sc?`破损区 ${sc.damage.mse.toFixed(2)} · 正常区 ${sc.normal.mse.toFixed(2)} · 整图 ${sc.all.mse.toFixed(2)}`:'固定输入 / 合成前参考'}</div></article>`;
function render(){const s=DATA[Number(el('sample').value)],m=el('mask').value,sd=s.sdxl[m+'_'+el('seed').value];let html=card('破损输入',s.input)+card('合成前参考',s.clean)+card('当前 SDXL',sd.path,sd.scores);for(const [v,label] of [['1024_expanded','Telea · 原扩展设置'],['1024_tight','Telea · 不额外扩展']]){const r=s.results[m+'_'+v];html+=card(label,r.path,r.scores)}el('cards').innerHTML=html;el('extra').innerHTML=['512_expanded','512_tight'].map(v=>{const r=s.results[m+'_'+v];return card(v==='512_tight'?'512 · 不扩展':'512 · 扩展',r.path,r.scores)}).join('')}
function realRender(){const p='real/'+el('real').value+'_seed'+el('realSeed').value+'_comparison.jpg';el('realImage').src=p;el('realLink').href=p}for(const id of ['sample','mask','seed'])el(id).onchange=render;el('real').onchange=el('realSeed').onchange=realRender;render();realRender();</script></html>'''
    html=html.replace('TABLE',''.join(table)).replace('PAYLOAD',json.dumps(web,ensure_ascii=False)).replace('REALS',json.dumps([r['sample_id'] for r in real]))
    (OUT/'index.html').write_text(html,encoding='utf-8')
    audit=exp.read(OUT/'audit.json')
    audit.update(index_sha256=exp.sha(OUT/'index.html'),report_script_sha256=exp.sha(__file__))
    exp.write(OUT/'audit.json',audit)
    print(json.dumps(dict(selected=selected,vs_baselines=comparisons,groups=groupstats),indent=2))


if __name__=='__main__':
    main()
