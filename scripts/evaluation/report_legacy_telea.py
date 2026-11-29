"""Audit and display the fixed transfer on the user's existing paired dataset."""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import restore_legacy_telea as exp

OUT=exp.OUT
METHODS=('input','sdxl','telea_expanded','telea_tight')
LABELS={'input':'不修复','sdxl':'已有 SDXL 基线','telea_expanded':'传统修复·扩展区域','telea_tight':'传统修复·不扩展'}


def aggregate(v):
    n=sum(x['pixels'] for x in v);mse=sum(x['sse'] for x in v)/(3*n)
    return dict(pooled_mse=mse,pooled_psnr_db=10*math.log10(255**2/mse) if mse else 99.,
                mean_ssim=float(np.mean([x['ssim'] for x in v])),mean_source_mse=float(np.mean([x['mse'] for x in v])))


def comparison(items,a,b,scope):
    deltas=[(r[scope][b]['mse']-r[scope][a]['mse'])/r[scope][b]['mse']*100 for r in items]
    return dict(candidate=a,reference=b,sources=len(deltas),wins=sum(x>1e-9 for x in deltas),
                losses=sum(x < -1e-9 for x in deltas),ties=sum(abs(x)<=1e-9 for x in deltas),
                median_relative_mse_reduction_pct=float(np.median(deltas)),per_source_reduction_pct=dict(zip([r['sample_id'] for r in items],deltas)))


def main():
    p,rows=exp.verify()
    assert exp.read(OUT/'status.json')['status']=='complete' and len(rows)==48
    lookup={(r['sample_id'],r['method'],r['seed']):r for r in rows};assert len(lookup)==48
    samples=p['samples'];per_source=[]
    for s in samples:
        key=s['sample_id'];wb=exp.mask(s['masks']['current']['writeback_path']);fm=exp.fullmask(s)
        source,target=exp.rgb(s['source_path']),exp.rgb(s['clean_full_path'])
        crop,clean=exp.rgb(s['crop_input_path']),exp.rgb(s['clean_path'])
        values={}
        for method,seeds in [('sdxl',(42,123)),('telea_expanded',(None,)),('telea_tight',(None,))]:
            rr=[lookup[key,method,seed] for seed in seeds]
            for row in rr:
                roi,final=exp.rgb(row['roi_path']),exp.rgb(row['final_path'])
                assert row['split']==s['split']
                assert exp.metric(roi,crop,clean,wb)==row['roi_scores']
                assert exp.metric(final,source,target,fm)==row['full_scores']
                assert exp.metric(crop,crop,clean,np.zeros_like(wb))==row['roi_input_scores']
                assert exp.metric(source,source,target,np.zeros_like(fm))==row['full_input_scores']
                combined=source.copy();combined.paste(roi,s['crop_box'][:2])
                np.testing.assert_array_equal(np.asarray(final),np.asarray(combined))
                if method!='sdxl':
                    assert exp.sha(row['generation_path'])==row['generation_sha256']
                    if method=='telea_tight':
                        expected=Image.fromarray(wb.astype(np.uint8)*255).resize((1024,1024),Image.Resampling.NEAREST)
                    else:expected=Image.open(s['masks']['current']['generation_path']).convert('L')
                    np.testing.assert_array_equal(np.asarray(expected)>0,exp.mask(row['generation_path']))
            values[method]={scope:{k:float(np.mean([r[scope+'_scores'][k] for r in rr])) for k in rr[0][scope+'_scores']} for scope in ('roi','full')}
        per_source.append(dict(sample_id=key,split=s['split'],**{
            scope:{'input':lookup[key,'sdxl',42][scope+'_input_scores'],**{m:values[m][scope] for m in METHODS[1:]}} for scope in ('roi','full')}))
    summary=dict(data_root=p['data_root'],data_counts=p['data_counts'],source_count=12,new_degraded_images=0,
                 aggregation='SDXL two seeds averaged within each source; deterministic Telea counted once. MSE pooled by pixel count, SSIM averaged by source.',
                 test_status='previously observed; not a fresh blind test',per_source=per_source,groups={})
    for split in ('validation','test','all'):
        group=[s for s in per_source if split=='all' or s['split']==split]
        summary['groups'][split]={scope:{'metrics':{m:aggregate([s[scope][m] for s in group]) for m in METHODS},
                                        'comparisons':[comparison(group,'telea_tight',base,scope) for base in ('telea_expanded','sdxl','input')]}
                                        for scope in ('full','roi')}
    exp.write(OUT/'summary.json',summary)
    exp.write(OUT/'audit.json',dict(status='passed',sources=12,records=48,original_inputs_and_parent_hashes_verified=True,
        saved_metrics_recomputed=48,hard_writeback_and_full_composites_checked=48,generation_mask_geometry_checked=24,
        new_degradation_generation_calls=0,new_gpu_calls=0,no_train_samples=True,manual_or_oracle_masks=False,
        protocol_sha256=exp.sha(OUT/'protocol.json'),records_sha256=exp.sha(OUT/'records.json')))
    assets=OUT/'assets';assets.mkdir(exist_ok=True)
    linked={};asset_manifest={}
    def asset(f):
        f=Path(f).resolve()
        if str(f) in linked:return linked[str(f)]
        name=f'{len(linked):03d}_{f.name}'
        dst=assets/name
        if not dst.exists():dst.hardlink_to(f)
        assert exp.sha(dst)==exp.sha(f)
        rel=dst.relative_to(OUT).as_posix();linked[str(f)]=rel
        asset_manifest[rel]=dict(source=str(f),sha256=exp.sha(f));return rel
    viewer=[]
    preview=OUT/'comparisons';preview.mkdir(exist_ok=True)
    for s in samples:
        key=s['sample_id'];row=dict(sample_id=key,split=s['split'],source_degraded_path=str(exp.DATA/s['source_record']['degraded_path']),
                                  source_clean_path=str(exp.DATA/s['source_record']['clean_path']),views={})
        scores=next(r for r in per_source if r['sample_id']==key)
        for scope,ik,tk,outk in [('full','source_path','clean_full_path','final_path'),('roi','crop_input_path','clean_path','roi_path')]:
            entry=dict(input=asset(s[ik]),reference=asset(s[tk]),sdxl={str(seed):asset(lookup[key,'sdxl',seed][outk]) for seed in (42,123)},
                       telea_expanded=asset(lookup[key,'telea_expanded',None][outk]),telea_tight=asset(lookup[key,'telea_tight',None][outk]),
                       scores=scores[scope])
            row['views'][scope]=entry
        for seed in (42,123):
            paths=[s['crop_input_path'],s['clean_path'],lookup[key,'sdxl',seed]['roi_path'],lookup[key,'telea_expanded',None]['roi_path'],lookup[key,'telea_tight',None]['roi_path']]
            titles=['Existing degraded input','Existing paired reference',f'SDXL baseline / seed {seed}','Telea expanded','Telea tight (fixed)']
            canvas=Image.new('RGB',(5*520,560),'#f2f1eb');draw=ImageDraw.Draw(canvas)
            for i,(f,title) in enumerate(zip(paths,titles)):
                im=ImageOps.contain(exp.rgb(f),(512,512))
                canvas.paste(im,(i*520+(520-im.width)//2,29));draw.text((i*520+8,9),title,fill='black')
            draw.text((9,542),f'{key} / {s["split"]} / existing legacy pairs / automatic frozen ROI',fill='black')
            canvas.save(preview/f'{key}_seed{seed}.jpg',quality=95)
        viewer.append(row)
    exp.write(OUT/'viewer.json',viewer);exp.write(OUT/'assets_manifest.json',asset_manifest)
    payload=__import__('json').dumps(dict(samples=viewer,summary=summary),ensure_ascii=False).replace('</','<\\/')
    html=HTML.replace('__DATA__',payload)
    (OUT/'index.html').write_text(html,encoding='utf-8')
    print(__import__('json').dumps(summary['groups'],ensure_ascii=False,indent=2),flush=True)


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>用户现有配对图片 · 修复复验</title>
<style>body{margin:0;background:#f4f3ed;color:#253333;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:28px;margin:0}h2{font-size:20px}p{max-width:1100px}.note,.controls{background:#fff;padding:16px 20px;border-radius:12px;margin:18px 0}select,button{font:inherit;padding:7px 10px;margin:5px;border:1px solid #b7c9c4;background:#fff;border-radius:6px}button{cursor:pointer}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.card{background:white;padding:12px;border-radius:10px}.card h2{font-size:16px;margin:0 0 7px}.card img{display:block;width:100%;height:430px;object-fit:contain;background:#e6e8e5}.score{font-size:13px;color:#456}.path{overflow-wrap:anywhere;color:#556;font-size:13px}table{border-collapse:collapse;background:white;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:left}a{color:#176459}.scroll{overflow:auto}@media(max-width:1000px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:620px){main{padding:14px}.grid{grid-template-columns:1fr}.card img{height:auto}}</style>
<main><h1>用你保存的破损图片复验</h1><p>数据来自 <b>legacy_synthetic_clean_v1</b>，使用全部 6 对验证图片和 6 对测试图片。没有生成新破损，没有叠加划痕，也没有助手手工标记。</p>
<div class="note">沿用同一自动检测区域与已有 SDXL 基线，测试传统修复取消额外区域扩展后能否改善。所有方法只改动自动选出的局部像素；“整图”是局部结果贴回后的图片。测试图片此前已被观察，本次属于迁移复验。</div>
<div class="controls"><button id="prev">上一张</button><select id="sample" aria-label="图片"></select><button id="next">下一张</button><select id="scope" aria-label="查看范围"><option value="full">整图结果</option><option value="roi">同一自动局部</option></select><select id="seed" aria-label="SDXL 种子"><option value="42">SDXL 种子 42</option><option value="123">SDXL 种子 123</option></select><div id="paths" class="path"></div></div>
<div id="cards" class="grid"></div><h2>全部图片的结果</h2><p>误差 MSE 越低越好，结构相似度 SSIM 越高越好。SDXL 两个种子先在每张图内平均；传统方法每张只计算一次。下表为贴回整图的结果。</p><div id="table" class="scroll"></div><p>配对图包含噪声、模糊、偏色等多种退化。没有可信划痕真值，不能把这些指标称为划痕检测准确率。只看总体误差还不足以判断珠链、纽扣、人脸等细节是否保留。</p><p><a href="findings.md">本轮结论与目视记录</a> · <a href="summary.json">完整指标</a> · <a href="protocol.json">冻结的实验范围</a></p></main>
<script>const DATA=__DATA__;const labels={input:'原有破损图 · 不修复',reference:'原有配对参考图',sdxl:'已有 SDXL 基线',telea_expanded:'传统修复 · 扩展区域',telea_tight:'传统修复 · 不扩展'};
const sample=document.getElementById('sample'),scope=document.getElementById('scope'),seed=document.getElementById('seed');
DATA.samples.forEach((s,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=s.sample_id+' · '+(s.split==='validation'?'验证':'测试');sample.appendChild(o)});sample.value='0';
function draw(){const s=DATA.samples[Number(sample.value)],v=s.views[scope.value];document.getElementById('paths').textContent='原始输入：'+s.source_degraded_path+' ｜ 原始参考：'+s.source_clean_path;document.getElementById('cards').innerHTML=Object.keys(labels).map(k=>{const url=k==='sdxl'?v.sdxl[seed.value]:v[k],m=v.scores[k];return '<article class="card"><h2>'+labels[k]+'</h2><a href="'+url+'" target="_blank" rel="noopener"><img src="'+url+'" alt="'+s.sample_id+' '+labels[k]+'"></a><div class="score">'+(m?'MSE '+m.mse.toFixed(3)+' ｜ SSIM '+m.ssim.toFixed(5)+(k==='sdxl'?'（指标为两种子均值）':''):'用户已有参考图')+'</div></article>'}).join('')}
sample.onchange=scope.onchange=seed.onchange=draw;document.getElementById('prev').onclick=()=>{sample.value=String((Number(sample.value)+DATA.samples.length-1)%DATA.samples.length);draw()};document.getElementById('next').onclick=()=>{sample.value=String((Number(sample.value)+1)%DATA.samples.length);draw()};
document.getElementById('table').innerHTML='<table><thead><tr><th>分组</th><th>方法</th><th>MSE ↓</th><th>PSNR ↑</th><th>SSIM ↑</th></tr></thead><tbody>'+['validation','test','all'].flatMap(g=>Object.entries(DATA.summary.groups[g].full.metrics).map(([m,v])=>'<tr><td>'+({validation:'验证 6 对',test:'测试 6 对',all:'合计 12 对'}[g])+'</td><td>'+labels[m]+'</td><td>'+v.pooled_mse.toFixed(3)+'</td><td>'+v.pooled_psnr_db.toFixed(3)+'</td><td>'+v.mean_ssim.toFixed(5)+'</td></tr>')).join('')+'</tbody></table>';draw();</script></html>'''

if __name__=='__main__':main()
