"""Audit, aggregate by source, and display the fixed 2x2 diagnostic."""
from __future__ import annotations
import json
import os
from pathlib import Path
import statistics
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps
import oracle_repair_diagnostic as exp

OUT=exp.OUT
LABELS={'input':'不修复','sdxl_auto':'自动掩码 + SDXL','sdxl_oracle':'已知掩码 + SDXL',
        'telea_auto':'自动掩码 + Telea','telea_oracle':'已知掩码 + Telea'}


def aggregate(items):
    out={}
    for area in ('damage','normal','all'):
        n=sum(r[area]['pixels'] for r in items)
        out[area]={k:sum(r[area][k]*r[area]['pixels'] for r in items)/n for k in ('mse','input_mse','repair_gain')}
        out[area]['pixels']=n
    return out


def asset(path, name):
    target=OUT/'assets'/name
    if target.exists():
        assert exp.sha(target)==exp.sha(path)
    else:
        os.link(path,target)
    return 'assets/'+name


def main():
    p,rows=exp.verify()
    assert exp.read(OUT/'status.json')['status']=='complete' and len(rows)==48
    lookup={(r['sample_id'],r['method'],r['mask'],r['seed']):r for r in rows}
    assert len(lookup)==48
    eq=exp.read(OUT/'loader_equivalence.json')
    assert eq['raw_pixels_exact'] and eq['rng_exact']
    by_source=[]
    cv2.setNumThreads(4)
    for s in p['samples']:
        sid=s['sample_id']
        ss={}
        for r in [r for r in rows if r['sample_id']==sid]:
            roi=exp.rgb(r['roi_path'])
            assert exp.evaluate(roi,s,r['mask'])==r['scores']
            if r['method']=='sdxl':
                raw=exp.rgb(r['raw_path'])
                auto=lookup[sid,'sdxl','auto',r['seed']]
                assert r['initial_rng_sha256']==auto['initial_rng_sha256']
                assert r['denoising_steps']==auto['denoising_steps']
                assert r['decode_tiles'] and all(x['finite'] for x in r['decode_tiles'])
            else:
                raw=Image.fromarray(cv2.inpaint(np.asarray(exp.rgb(s['working_input_path'])),
                    exp.mask(s['masks'][r['mask']]['generation_path']).astype(np.uint8)*255,6,cv2.INPAINT_TELEA))
            np.testing.assert_array_equal(np.asarray(exp.project(raw,s,r['mask'])),np.asarray(roi))
        for key in LABELS:
            if key=='input':
                inp=exp.rgb(s['crop_input_path'])
                ss[key]=exp.scores(inp,inp,exp.rgb(s['clean_path']),exp.mask(s['truth_path']),exp.mask(s['ignore_path']),
                    np.zeros((512,512),bool))
            else:
                method,branch=key.split('_')
                chosen=[lookup[sid,method,branch,seed] for seed in (exp.SEEDS if method=='sdxl' else (None,))]
                ss[key]={area:{k:statistics.mean(r['scores'][area][k] for r in chosen)
                    for k in ('mse','input_mse','repair_gain','pixels')} for area in ('damage','normal','all')}
        by_source.append(dict(sample_id=sid,source_id=s['source_id'],kind=s['kind'],scores=ss))
    groups={}
    for group in ('synthetic','texture','combined'):
        selected=[s for s in by_source if group=='combined' or s['kind']==group]
        assert len(selected)==(8 if group=='combined' else 4),[s['kind'] for s in by_source]
        groups[group]={key:aggregate([s['scores'][key] for s in selected]) for key in LABELS}
    comparisons={}
    for after,before in [('sdxl_oracle','sdxl_auto'),('telea_oracle','telea_auto'),('telea_oracle','sdxl_oracle'),
                         ('telea_auto','sdxl_auto'),('sdxl_auto','input'),('sdxl_oracle','input'),('telea_auto','input'),('telea_oracle','input')]:
        comp={}
        for area in ('damage','all'):
            deltas=[s['scores'][before][area]['mse']-s['scores'][after][area]['mse'] for s in by_source]
            relative=[v/s['scores'][before][area]['mse'] for v,s in zip(deltas,by_source)]
            comp[area]=dict(source_wins=sum(v>1e-8 for v in deltas),source_losses=sum(v<-1e-8 for v in deltas),
                median_source_relative_reduction=statistics.median(relative),
                engineering_lead=sum(v>1e-8 for v in deltas)>=6 and statistics.median(relative)>=.10,
                by_source_relative_reduction=relative)
        comparisons[after+'_vs_'+before]=comp
    diagnostics=exp.read(OUT/'mask_diagnostics.json')
    detection={}
    for group in ('synthetic','texture','combined'):
        ds=[d for d in diagnostics if d['mask']=='auto' and (group=='combined' or d['kind']==group)]
        tp=sum(d['covered_truth_pixels'] for d in ds)
        fn=sum(d['missed_truth_pixels'] for d in ds)
        fp=sum(d['normal_mask_pixels'] for d in ds)
        normal=sum(d['normal_pixels'] for d in ds)
        detection[group]=dict(covered_truth_pixels=tp,missed_truth_pixels=fn,normal_mask_pixels=fp,
            micro_recall=tp/(tp+fn),micro_precision=tp/(tp+fp),normal_pixel_false_positive_rate=fp/normal)
    summary=dict(groups=groups,comparisons=comparisons,by_source=by_source,detection=detection,
        unit='Each source once. SDXL scores averaged across two seeds before pooling; Telea once.',
        independent_sources=8,blind_test=False)
    exp.write(OUT/'summary.json',summary)
    (OUT/'assets').mkdir(exist_ok=True)
    (OUT/'comparisons').mkdir(exist_ok=True)
    web=[]
    for s in p['samples']:
        sid=s['sample_id']
        item=dict(id=sid,kind=s['kind'],input=asset(s['crop_input_path'],sid+'_input.png'),
            clean=asset(s['clean_path'],sid+'_clean.png'),results={},masks={})
        for branch in ('auto','oracle'):
            m=Image.fromarray(exp.mask(s['masks'][branch]['writeback_path']).astype(np.uint8)*255)
            crop=exp.rgb(s['crop_input_path'])
            overlay=Image.composite(Image.blend(crop,Image.new('RGB',crop.size,'#ff2e4a'),.60),crop,m)
            path=OUT/'assets'/f'{sid}_{branch}_overlay.png'
            overlay.save(path)
            item['masks'][branch]='assets/'+path.name
        for r in [r for r in rows if r['sample_id']==sid]:
            key=f'{r["method"]}_{r["mask"]}_{r["seed"]}'
            item['results'][key]=dict(path=asset(r['roi_path'],sid+'_'+key+'.png'),scores=r['scores'])
        for seed in exp.SEEDS:
            files=[s['crop_input_path'],s['clean_path']]+[lookup[sid,method,branch,seed if method=='sdxl' else None]['roi_path']
                for method,branch in [('sdxl','auto'),('sdxl','oracle'),('telea','auto'),('telea','oracle')]]
            labels=['Damaged input','Pre-injection reference','Auto mask + SDXL','Known mask + SDXL','Auto mask + Telea','Known mask + Telea']
            canvas=Image.new('RGB',(1560,1120),'#f4f2ed')
            draw=ImageDraw.Draw(canvas)
            for i,(f,label) in enumerate(zip(files,labels)):
                x=(i%3)*520;y=(i//3)*550
                canvas.paste(exp.rgb(f),(x+4,y+28))
                draw.text((x+8,y+8),label,fill='black')
            draw.text((8,1102),f'{sid} | seed {seed} | synthetic diagnostic, not blind evaluation',fill='black')
            canvas.save(OUT/'comparisons'/f'{sid}_{seed}.jpg',quality=95)
        web.append(item)
    table=[]
    for group,title in [('synthetic','连续划痕（4 张）'),('texture','纹理磨损（4 张）')]:
        for key,label in LABELS.items():
            v=groups[group][key]
            table.append(f'<tr><td>{title}</td><td>{label}</td><td>{v["damage"]["mse"]:.2f}</td><td>{v["normal"]["mse"]:.2f}</td><td>{v["all"]["mse"]:.2f}</td></tr>')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>检测还是修复？合成破损对照实验</title><style>
body{margin:0;background:#f5f3ee;color:#202624;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1600px;margin:auto;padding:28px}
h1{font-size:30px;margin-bottom:8px}p{max-width:1150px}small,.muted{color:#626b66}.note{background:#fff5d8;border-left:4px solid #b89028;padding:14px 18px}
table{border-collapse:collapse;background:white;width:100%;max-width:1000px;margin:22px 0}td,th{padding:8px 15px;text-align:left;border-bottom:1px solid #ddd}
.controls{display:flex;gap:18px;align-items:center;flex-wrap:wrap;position:sticky;top:0;background:#f5f3eef5;padding:16px 0;z-index:3}
select{font:inherit;padding:8px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.card{background:white;padding:12px;border:1px solid #ddd;border-radius:8px}
.card img{display:block;width:100%;height:auto;image-rendering:auto}.card h3{font-size:16px;margin:0 0 8px}.stat{font-size:13px;color:#535e57;min-height:42px;margin-top:8px}
.masks{display:flex;gap:20px}.masks figure{width:320px;margin:12px 0}.masks img{width:100%}a{color:#14644d}@media(max-width:950px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.grid{grid-template-columns:1fr}main{padding:14px}}
</style><main><div class="muted">PhotoRevival · 2026-09-17 · 瓶颈诊断</div><h1>检测不准，还是修复方法不合适？</h1>
<p>同一批 8 张合成破损照片，对比自动掩码与生成退化时保存的已知掩码，分别使用 SDXL 与 Telea。复用 16 个已核验的 SDXL 输出，新增 16 个已知掩码 SDXL 和 16 个确定性 Telea 输出。</p>
<p class="note">这是已见过的开发样本诊断，不是盲测，也不能代表真实老照片效果。已知掩码仅作对照，正常区域保持不变来自硬写回规则。合成前参考可能仍含原有瑕疵；忽略边缘不计入误差。</p>
<p><strong><a href="telea_geometry/index.html">继续看新增改进：取消传统修复的额外掩码扩展，以及 4 张真实照片复验 →</a></strong></p>
<details><summary>查看分组定量结果与实验设置</summary><p>MSE 越低越好，像素范围 0–255。破损区包括漏检像素；两个 SDXL 种子先在每张照片内平均，Telea 不重复计数。两种方法均使用 1024 输入和相同扩展掩码，再缩回 512 并仅写回未扩展掩码。SDXL：30 步、强度 0.75、引导 7.5；Telea 半径 6，相当于原图 3 像素。</p>
<table><thead><tr><th>分组</th><th>方法</th><th>破损区 MSE</th><th>正常区 MSE</th><th>整图 MSE</th></tr></thead><tbody>TABLE</tbody></table></details>
<div class="controls"><label>照片 <select id="sample"></select></label><label>SDXL 种子 <select id="seed"><option>42</option><option>123</option></select></label><span class="muted">点击图片查看原尺寸；Telea 不随种子变化</span></div>
<div id="cards" class="grid"></div><details><summary>查看自动掩码与已知合成掩码</summary><div id="masks" class="masks"></div></details>
<p><a href="findings.md">实验结论</a> · <a href="summary.json">完整指标</a> · <a href="mask_diagnostics.json">检测覆盖情况</a> · <a href="audit.json">核验记录</a></p></main>
<script>const DATA=PAYLOAD;const sample=document.querySelector('#sample'),seed=document.querySelector('#seed');
for(const [i,s] of DATA.entries()){const o=document.createElement('option');o.value=i;o.textContent=(s.kind==='synthetic'?'连续划痕 · ':'纹理磨损 · ')+s.id;sample.append(o)}
function render(){const s=DATA[Number(sample.value)],v=seed.value,panels=[['破损输入',s.input,null],['合成前参考',s.clean,null],['自动掩码 + SDXL',s.results['sdxl_auto_'+v].path,s.results['sdxl_auto_'+v].scores],['已知掩码 + SDXL',s.results['sdxl_oracle_'+v].path,s.results['sdxl_oracle_'+v].scores],['自动掩码 + Telea',s.results['telea_auto_None'].path,s.results['telea_auto_None'].scores],['已知掩码 + Telea',s.results['telea_oracle_None'].path,s.results['telea_oracle_None'].scores]];
document.querySelector('#cards').innerHTML=panels.map(([title,path,sc])=>`<article class="card"><h3>${title}</h3><a href="${path}" target="_blank"><img src="${path}" alt="${title}"></a><div class="stat">${sc?`破损区 ${sc.damage.mse.toFixed(2)} · 正常区 ${sc.normal.mse.toFixed(2)} · 整图 ${sc.all.mse.toFixed(2)}`:'用于比较的固定输入与参考'}</div></article>`).join('');
document.querySelector('#masks').innerHTML=[['auto','自动掩码'],['oracle','已知合成掩码（诊断用）']].map(([k,label])=>`<figure><figcaption>${label}</figcaption><img src="${s.masks[k]}" alt="${label}"></figure>`).join('')};sample.onchange=seed.onchange=render;render();</script></html>'''
    html=html.replace('TABLE',''.join(table)).replace('PAYLOAD',json.dumps(web,ensure_ascii=False))
    (OUT/'index.html').write_text(html,encoding='utf-8')
    exp.write(OUT/'audit.json',dict(status='passed',results_verified=48,reused_sdxl_results=16,new_sdxl_results=16,
        deterministic_telea_results=16,manual_masks=False,reference_dependencies_verified=True,
        common_input_generation_mask_scale_writeback=True,all_composites_reconstructed=True,all_metrics_recomputed=True,
        loader_raw_pixel_equivalence=True,source_level_seed_aggregation=True,independent_sources=8,
        report_script_sha256=exp.sha(__file__),index_sha256=exp.sha(OUT/'index.html')))
    print(json.dumps(dict(groups=groups,comparisons=comparisons),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
