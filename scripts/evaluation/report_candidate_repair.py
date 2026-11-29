"""Audit and display automatic-window, mask-conditioned restoration comparisons."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import restore_candidate_ablation as exp

OUT=exp.OUT
LABELS={'baseline':'原候选修复','conservative':'温和筛选后修复','balanced':'较强筛选后修复'}


def aggregate(rows):
    result={'results':len(rows)}
    for area in ('damage','normal','all'):
        scores=[r['scores'][area] for r in rows if area in r['scores'] and r['scores'][area]['pixels']]
        count=sum(s['pixels'] for s in scores)
        result[area]={'pixels_across_seeds':count}
        for key in ('mse','input_mse','repair_gain','mae'):
            result[area][key]=sum(s[key]*s['pixels'] for s in scores)/count if count else None
    return result


def report():
    p=exp.verify();rows=exp.read(OUT/'records.json');state=exp.read(OUT/'status.json')
    assert state['status']=='complete' and len(rows)==90 and all(r['status']=='ok' for r in rows)
    lookup={(r['sample_id'],r['mode'],r['seed']):r for r in rows}
    assert len(lookup)==90
    checked=0;noise={};mask_diagnostics=[]
    for s in p['samples']:
        source=exp.open_rgb(s['source_path']);crop=exp.open_rgb(s['crop_input_path'])
        clean=exp.open_rgb(s['clean_path']) if s['clean_path'] else None
        truth=exp.image(s['truth_path'])>0 if s['truth_path'] else None
        ignore=exp.image(s['ignore_path'])>0 if s['ignore_path'] else None
        base_mask=exp.image(s['masks']['baseline']['writeback_path'])>0
        for mode in exp.MODES:
            current_mask=exp.image(s['masks'][mode]['writeback_path'])>0
            assert not np.any(current_mask & ~base_mask)
            diagnostic=dict(sample_id=s['sample_id'],kind=s['kind'],mode=mode,
                writeback_pixels=int(current_mask.sum()),removed_baseline_pixels=int((base_mask & ~current_mask).sum()))
            if truth is not None:
                valid_truth=truth & ~ignore;normal=~truth & ~ignore
                diagnostic.update(known_damage_pixels=int(valid_truth.sum()),covered_damage_pixels=int((current_mask & valid_truth).sum()),
                    uncovered_damage_pixels=int((~current_mask & valid_truth).sum()),normal_candidate_pixels=int((current_mask & normal).sum()))
            mask_diagnostics.append(diagnostic)
        for seed in exp.SEEDS:
            for mode in exp.MODES:
                row=lookup[s['sample_id'],mode,seed]
                assert row['protocol_sha256']==exp.sha(OUT/'protocol.json')
                for key in ('roi','final','raw'):
                    if row.get(key+'_path'): assert exp.sha(row[key+'_path'])==row[key+'_sha256']
                roi=exp.open_rgb(row['roi_path']);final=exp.open_rgb(row['final_path'])
                mask=exp.image(s['masks'][mode]['writeback_path'])>0
                assert exp.metrics(roi,crop,clean,truth,ignore,mask)==row['scores']
                assert exp.metrics(crop,crop,clean,truth,ignore,np.zeros_like(mask))==row['input_control_scores']
                expected=source.copy();expected.paste(roi,s['crop_box'][:2])
                np.testing.assert_array_equal(np.asarray(final),np.asarray(expected))
                np.testing.assert_array_equal(np.asarray(roi)[~mask],np.asarray(crop)[~mask])
                if not row['passthrough']:
                    assert row['effective_steps']==22 and all(v['finite'] for v in row['denoising_steps']) and all(v['finite'] for v in row['decode_tiles'])
                    raw=exp.open_rgb(row['raw_path'])
                    projected=raw.crop((0,0,*s['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS)
                    composite=Image.composite(projected,crop,Image.fromarray(mask.astype(np.uint8)*255))
                    np.testing.assert_array_equal(np.asarray(roi),np.asarray(composite))
                    key=(s['sample_id'],seed)
                    noise.setdefault(key,row['initial_rng_sha256']);assert noise[key]==row['initial_rng_sha256']
                else: np.testing.assert_array_equal(np.asarray(roi),np.asarray(crop))
                checked+=1
    groups={kind:{m:aggregate([r for r in rows if r['kind']==kind and r['mode']==m]) for m in exp.MODES} for kind in ('synthetic','texture')}
    paired={}
    for mode in ('conservative','balanced'):
        differences=[]
        for s in p['samples']:
            if s['kind']=='real':continue
            base=aggregate([lookup[s['sample_id'],'baseline',seed] for seed in exp.SEEDS])
            other=aggregate([lookup[s['sample_id'],mode,seed] for seed in exp.SEEDS])
            changes={k:other[k]['mse']-base[k]['mse'] if base[k]['mse'] is not None else None for k in ('damage','normal','all')}
            differences.append(dict(sample_id=s['sample_id'],source_id=s['source_id'],kind=s['kind'],mse_delta=changes))
        paired[mode]=differences
    stats=dict(groups=groups,paired_source_mean_differences=paired,mask_diagnostics=mask_diagnostics,results=90,photos=15,seeds=list(exp.SEEDS),
        actual_diffusion_calls=sum(not r['passthrough'] for r in rows),resources=exp.read(OUT/'resources.json'),
        inference_seconds=sum(r['elapsed_seconds'] for r in rows),
        peak_gpu_allocated_GiB=max(r['peak_cuda_allocated_GiB'] for r in rows),peak_gpu_reserved_GiB=max(r['peak_cuda_reserved_GiB'] for r in rows))
    exp.write(OUT/'summary.json',stats)
    (OUT/'comparisons').mkdir(exist_ok=True)
    payload=[]
    observations=exp.read(OUT/'observations.json') if (OUT/'observations.json').exists() else {}
    for s in p['samples']:
        directory=Path(s['crop_input_path']).parent
        item=dict(id=s['sample_id'],kind=s['kind'],source=s['source_id'],
                  crop=Path(s['crop_input_path']).relative_to(OUT).as_posix(),full=Path(s['source_path']).relative_to(OUT).as_posix(),
                  context=(directory/'automatic_window.png').relative_to(OUT).as_posix(),
                  clean=Path(s['clean_path']).relative_to(OUT).as_posix() if s['clean_path'] else None,
                  box=s['crop_box'],outputs={},observation=observations.get(s['sample_id'],{}).get('observation',''))
        for seed in exp.SEEDS:
            item['outputs'][str(seed)]={}
            panels=[exp.open_rgb(s['crop_input_path'])]
            for mode in exp.MODES:
                row=lookup[s['sample_id'],mode,seed]
                item['outputs'][str(seed)][mode]=dict(crop=Path(row['roi_path']).relative_to(OUT).as_posix(),
                    full=Path(row['final_path']).relative_to(OUT).as_posix(),overlay=(directory/f'{mode}_overlay.png').relative_to(OUT).as_posix(),
                    scores=row['scores'],passthrough=row['passthrough'])
                panels.append(exp.open_rgb(row['roi_path']))
            canvas=Image.new('RGB',(1060,1150),'#f4f3ef');draw=ImageDraw.Draw(canvas)
            for i,panel in enumerate(panels):
                x,y=(i%2)*530,(i//2)*570
                thumb=ImageOps.contain(panel,(512,512));canvas.paste(thumb,(x+9,y+35))
                draw.text((x+10,y+10),('Damaged input','Original candidate repair','Conservative filter repair','Stronger filter repair')[i],fill='black')
            draw.text((10,1130),f"{s['sample_id']}  seed {seed}",fill='black')
            canvas.save(OUT/'comparisons'/f"{s['sample_id']}_seed{seed}.jpg",quality=95)
        payload.append(item)
    render(p,stats,payload)
    total=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file() and f.stat().st_nlink==1)
    exp.write(OUT/'audit.json',dict(status='passed',results_verified=checked,metrics_recomputed=True,composites_reconstructed=True,
        outside_branch_writeback_unchanged=True,common_crop_and_rng_start_verified=True,finite_latents_and_decodes=True,
        manual_masks_or_roi_used=False,independent_file_bytes_before_audit=total,index_sha256=exp.sha(OUT/'index.html'),report_script_sha256=exp.sha(__file__)))
    print(json.dumps(dict(groups=groups,inference_seconds=stats['inference_seconds'],output_MiB=total/1024**2),indent=2),flush=True)


def render(p,stats,payload):
    table=[]
    fmt=lambda x:'无可评分像素' if x is None else f'{x:.2f}'
    for kind,title in [('synthetic','4 张连续划痕图 × 2 种子'),('texture','4 张纹理磨损图 × 2 种子')]:
        original=stats['groups'][kind]['baseline']
        table.append(f"<tr><td>{title}</td><td>不修复（原图对照）</td><td>{fmt(original['damage']['input_mse'])}</td><td>{fmt(original['normal']['input_mse'])}</td><td>0</td></tr>")
        for mode in exp.MODES:
            g=stats['groups'][kind][mode]
            table.append(f"<tr><td>{title}</td><td>{LABELS[mode]}</td><td>{fmt(g['damage']['mse'])}</td><td>{fmt(g['normal']['mse'])}</td><td>{fmt(g['damage']['repair_gain'])}</td></tr>")
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>候选筛选能否改善修复</title>
<style>body{background:#f4f3ef;color:#213b3b;margin:0;font:16px/1.6 system-ui}main{max-width:1350px;margin:auto;padding:25px}h1{font-size:27px;margin:0}p{max-width:1150px}.note{padding:14px;background:#fff2d9;border-left:4px solid #c68b2a}.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;position:sticky;top:0;background:#f4f3ef;padding:16px 0;z-index:3}button,select{padding:9px;font:inherit;max-width:100%}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}article{background:white;border:1px solid #dadcd7;padding:12px}article img{width:100%;height:auto}h3{font-size:16px;margin:0 0 10px}.metric{font-size:14px;min-height:25px}details{margin:20px 0}table{width:100%;border-collapse:collapse;background:white;font-size:14px}td,th{padding:10px;text-align:left;border-bottom:1px solid #deded6}a{color:#216a68}.reference{max-width:650px;width:100%}small{color:#596b69}@media(max-width:650px){main{padding:15px}.grid{grid-template-columns:1fr}}</style>
<main><h1>候选区域筛选，能否让照片修得更好？</h1><p>7 张真实照片＋8 张合成破损图 · 原候选 / 温和筛选 / 较强筛选 · 两个固定种子，共 90 个结果。</p>
<p><strong>本轮结论：筛选减少了一部分误改，但尚未稳定提高修复质量。</strong>真实照片仍有漏修和衣饰、人物、文字等正常内容误改，暂不替换默认方案。<a href="findings.md">查看完整结论与下一步方向</a></p>
<p class="note">这是<strong>自动局部窗口实验</strong>：程序从原候选中选取一处窗口，三组使用相同位置，再放大至 1024 工作尺度修复。整张照片只有这个窗口内的掩码区域被写回；窗口之外未修复。没有助手手画掩码或人工选框。真实照片没有无损真值，输入变化小不能直接等同于修复好。</p>
<div class="controls"><label>组别 <select id="kind"><option value="real">真实破损照片</option><option value="synthetic">连续划痕合成图</option><option value="texture">纹理磨损合成图</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>固定种子 <select id="seed"><option>42</option><option>123</option></select></label><label>查看 <select id="view"><option value="crop">修复局部</option><option value="full">放回全图</option><option value="overlay">修复掩码</option></select></label></div>
<p id="name"></p><div class="grid">__PANELS__</div>
<p id="observation" class="note"></p>
<details><summary>查看程序选择的窗口（红框）</summary><img id="context" class="reference"></details>
<details id="cleanWrap"><summary>查看合成前的参考图</summary><img id="clean" class="reference"></details>
<details open><summary>修复质量与正常区域改动</summary><p>破损区误差越低越好；正常区误差越低，额外修改越少。“修复收益”＝修复前破损区误差－修复后误差，负数表示反而变差。破损区包含被漏检或筛掉而没有修复的像素。按同一窗口全部已知真值计算，两个种子只是稳定性对照，不是更多独立照片。</p><div style="overflow:auto"><table><thead><tr><th>评价组</th><th>方法</th><th>破损区 MSE ↓</th><th>正常区 MSE ↓</th><th>破损区修复收益 ↑</th></tr></thead><tbody>__TABLE__</tbody></table></div></details>
<p><small>复用本地 SDXL 基础修复模型，30 步、强度 0.75；本轮未加入 LoRA、未训练、未下载。最终仅通过各分支原掩码写回，外围像素已逐像素核验保持原样。合成参考图可能本来就有旧损伤，此处“正常区”仅指新增合成损伤之外。<a href="summary.json">完整指标</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">核验记录</a> · <a href="findings.md">观察与结论</a></small></p></main>
<script>const data=__DATA__;const $=id=>document.getElementById(id);let subset=[];const labels=['input','baseline','conservative','balanced'];
function fill(){subset=data.filter(r=>r.kind===$('kind').value);$('sample').innerHTML=subset.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');draw()}
function draw(){const r=subset[Number($('sample').value)||0];if(!r)return;const seed=$('seed').value,view=$('view').value;const outputs=r.outputs[seed];$('name').textContent=r.id+' · 同一自动窗口 '+r.box.join(', ');
for(const key of labels){let src;if(key==='input'){src=view==='full'?r.full:r.crop;$('metric_'+key).textContent='未修复输入'}else{const o=outputs[key];src=o[view];const s=o.scores;$('metric_'+key).textContent=s.damage?('破损区误差 '+(s.damage.mse===null?'无真值像素':s.damage.mse.toFixed(2))+' · 正常区误差 '+(s.normal.mse===null?'无评分像素':s.normal.mse.toFixed(2))):('无真实像素真值 · 改动 '+s.changed_pixels+' 个窗口像素');if(o.passthrough)$('metric_'+key).textContent+=' · 掩码为空，保留原图'}$('img_'+key).src=src;$('link_'+key).href=src;}
$('context').src=r.context;$('cleanWrap').hidden=!r.clean;if(r.clean)$('clean').src=r.clean;$('observation').hidden=!r.observation;$('observation').textContent='助手对已保存结果的目视观察（不是人工评分或真值）：'+r.observation;}
$('kind').onchange=fill;for(const id of ['sample','seed','view'])$(id).onchange=draw;for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('sample').value=(Number($('sample').value)+d+subset.length)%subset.length;draw()};fill();</script></html>'''
    panels=''.join(f'<article><h3>{title}</h3><a id="link_{key}" target="_blank"><img id="img_{key}"></a><p id="metric_{key}" class="metric"></p></article>' for key,title in [('input','破损输入'),*LABELS.items()])
    doc=doc.replace('__PANELS__',panels).replace('__TABLE__',''.join(table)).replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (OUT/'index.html').write_text(doc,encoding='utf-8')


def preview():
    p=exp.read(OUT/'protocol.json')
    assert exp.sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    rows=exp.read(OUT/'records.json');lookup={(r['sample_id'],r['mode'],r['seed']):r for r in rows if r['status']=='ok'}
    (OUT/'comparisons').mkdir(exist_ok=True)
    made=[]
    for s in p['samples']:
        for seed in exp.SEEDS:
            target=OUT/'comparisons'/f"{s['sample_id']}_seed{seed}.jpg"
            if target.exists() or not all((s['sample_id'],m,seed) in lookup for m in exp.MODES):continue
            panels=[exp.open_rgb(s['crop_input_path'])]
            for mode in exp.MODES:
                r=lookup[s['sample_id'],mode,seed];assert exp.sha(r['roi_path'])==r['roi_sha256'];panels.append(exp.open_rgb(r['roi_path']))
            canvas=Image.new('RGB',(1060,1150),'#f4f3ef');draw=ImageDraw.Draw(canvas)
            for i,panel in enumerate(panels):
                x,y=(i%2)*530,(i//2)*570;canvas.paste(ImageOps.contain(panel,(512,512)),(x+9,y+35))
                draw.text((x+10,y+10),('Damaged input','Original candidate repair','Conservative filter repair','Stronger filter repair')[i],fill='black')
            draw.text((10,1130),f"{s['sample_id']}  seed {seed}",fill='black');canvas.save(target,quality=95);made.append(target.name)
    print(json.dumps(dict(completed=len(rows),new_previews=made)),flush=True)


def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    assert (OUT/'audit.json').is_file()
    server=ThreadingHTTPServer(('127.0.0.1',8886),partial(SimpleHTTPRequestHandler,directory=str(OUT)))
    print('Review at http://127.0.0.1:8886/index.html',flush=True);server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('report','serve','preview'))
    args=parser.parse_args();{'report':report,'serve':serve,'preview':preview}[args.action]()
