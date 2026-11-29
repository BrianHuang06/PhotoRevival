"""Reconstruct detector masks and local composites; report fixed repair pilot."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps,ImageFilter
import restore_context_holdout as exp
from report_candidate_repair import aggregate

OUT=exp.OUT
LABELS={'raw':'原候选修复','previous_safe':'上轮保细线','context_safe':'上下文保细线'}
EN=['Damaged input','Raw candidate repair','Previous thin-safe','Context thin-safe']

def preview():
    p=exp.read(OUT/'protocol.json');assert exp.sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    rows=exp.read(OUT/'records.json');lookup={(r['sample_id'],r['mode'],r['seed']):r for r in rows if r['status']=='ok'}
    (OUT/'comparisons').mkdir(exist_ok=True);made=[]
    for s in p['samples']:
        for seed in exp.SEEDS:
            f=OUT/'comparisons'/f'{s["sample_id"]}_seed{seed}.jpg'
            if f.exists() or not all((s['sample_id'],m,seed) in lookup for m in exp.MODES):continue
            panels=[exp.open_rgb(s['crop_input_path'])]
            for m in exp.MODES:
                row=lookup[s['sample_id'],m,seed];assert exp.sha(row['roi_path'])==row['roi_sha256'];panels.append(exp.open_rgb(row['roi_path']))
            canvas=Image.new('RGB',(1060,1140),'#f2f1eb');draw=ImageDraw.Draw(canvas)
            for i,panel in enumerate(panels):
                x=(i%2)*530;y=(i//2)*565;canvas.paste(ImageOps.contain(panel,(512,512)),(x+9,y+34));draw.text((x+10,y+10),EN[i],fill='black')
            draw.text((10,1120),f'{s["sample_id"]}  seed {seed}',fill='black');canvas.save(f,quality=96);made.append(f.name)
    print(json.dumps(dict(completed=len(lookup),new_previews=made)),flush=True)

def audit_inputs(p):
    import joblib
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    old=exp.read(exp.context.parent.OUT/'selection.json');new=exp.read(exp.context.OUT/'selection.json')
    om=joblib.load(old['model']['path']);nm=joblib.load(new['model']['path']);diagnostics=[]
    for s in p['samples']:
        d=Path(s['source_path']).parent;source=exp.open_rgb(s['source_path']);g=np.asarray(source.convert('L'))
        with np.load(d/'detection.npz') as z:
            pp=z['p'];q=z['q'];raw=np.maximum(pp,q)>=p['detector']['candidate_threshold']
            x,labels,_=exp.context.parent.previous.features(g,pp,q,raw);extended,edges=exp.context.context_features(g,labels,x)
            for name,array in [('x',x),('labels',labels),('extended',extended),('edges',edges)]:np.testing.assert_array_equal(array,z[name])
            a=om.predict_proba(x)[:,1] if len(x) else np.zeros(0);b=nm.predict_proba(extended)[:,1] if len(x) else np.zeros(0)
            np.testing.assert_array_equal(a,z['old_score']);np.testing.assert_array_equal(b,z['new_score'])
        masks=dict(raw=raw,previous_safe=np.r_[False,a>=old['thin_safe']][labels],context_safe=np.r_[False,b>=new['thresholds']['context_safe']][labels])
        assert exp.auto_box(raw)==s['crop_box'];crop=source.crop(s['crop_box']);work,fit=Pipeline._prepare_working_image(crop,1024)
        np.testing.assert_array_equal(np.asarray(crop),np.asarray(exp.open_rgb(s['crop_input_path'])))
        np.testing.assert_array_equal(np.asarray(work),np.asarray(exp.open_rgb(s['working_input_path'])))
        assert list(fit)==s['fitted_size']
        truth=exp.image(s['truth_path'])>0 if s['truth_path'] else None;ignore=exp.image(s['ignore_path'])>0 if s['ignore_path'] else None
        if s['kind']=='synthetic':
            clean=exp.image(d/'clean_full.png');damaged,gt,ig,layers=exp.context.parent.mixed.line_pair(clean,s['synthetic_seed'],s['width_class'],s['polarity'])
            np.testing.assert_array_equal(damaged,g);np.testing.assert_array_equal(gt,exp.image(d/'truth_full.png')>0);np.testing.assert_array_equal(ig,exp.image(d/'ignore_full.png')>0)
            with np.load(d/'segments.npz') as z:np.testing.assert_array_equal(layers,z['layers'])
        for mode,mask in masks.items():
            assert not np.any(mask&~raw);full=Image.fromarray(mask.astype(np.uint8)*255);wb=full.crop(s['crop_box'])
            np.testing.assert_array_equal(mask,exp.image(d/f'{mode}_full_mask.png')>0)
            np.testing.assert_array_equal(np.asarray(wb),exp.image(s['masks'][mode]['writeback_path']))
            radius=math.ceil(4*max(source.size)/512)
            gen=Pipeline._mask_to_working(full.filter(ImageFilter.MaxFilter(2*radius+1)).crop(s['crop_box']),fit,work.size)
            np.testing.assert_array_equal(np.asarray(gen),exp.image(s['masks'][mode]['generation_path']))
            m=np.asarray(wb)>0;r=dict(sample_id=s['sample_id'],source_id=s['source_id'],kind=s['kind'],mode=mode,full_pixels=int(mask.sum()),writeback_pixels=int(m.sum()))
            if truth is not None:
                r.update(known_damage_pixels=int((truth&~ignore).sum()),covered_damage_pixels=int((m&truth&~ignore).sum()),normal_candidate_pixels=int((m&~truth&~ignore).sum()),
                    uncovered_damage_pixels=int((~m&truth&~ignore).sum()))
            diagnostics.append(r)
    return diagnostics

def report():
    p=exp.verify();state=exp.read(OUT/'status.json');rows=exp.read(OUT/'records.json')
    assert state['status']=='complete' and len(rows)==p['planned_results'] and all(r['status']=='ok' for r in rows)
    lookup={(r['sample_id'],r['mode'],r['seed']):r for r in rows};assert len(lookup)==p['planned_results']
    amendment=exp.read(OUT/'continuation.json');assert exp.sha(OUT/'continuation.json')==(OUT/'continuation.sha256').read_text().strip()
    for f,h in amendment['files'].items():assert exp.sha(f)==h,f
    initial=rows[:amendment['initial_completed']]
    # Path.write_text uses platform newline translation; preserve the original
    # Windows CRLF bytes when reconstructing the first saved 21-row file.
    serialized=json.dumps(initial,ensure_ascii=False,indent=2)
    reconstructed_hashes=[hashlib.sha256(serialized.replace('\n',nl).encode()).hexdigest() for nl in ('\n','\r\n')]
    assert amendment['initial_records_sha256'] in reconstructed_hashes
    for r in rows[amendment['initial_completed']:]:assert r['continuation_sha256']==exp.sha(OUT/'continuation.json')
    equivalence=exp.read(OUT/'prompt_cache_verification.json');assert equivalence['status']=='passed' and equivalence['raw_pixels_identical'] and equivalence['initial_rng_identical']
    assert exp.sha(OUT/'cached_prompt.pt')==equivalence['cached_prompt_sha256']
    assert exp.sha(OUT/'prompt_cache_verification.png')==equivalence['raw_file_sha256']
    np.testing.assert_array_equal(np.asarray(exp.open_rgb(OUT/'prompt_cache_verification.png')),np.asarray(exp.open_rgb(equivalence['reference']['raw_path'])))
    diagnostic=audit_inputs(p);rng={};checks=0;identical_condition_checks=0
    for s in p['samples']:
        source=exp.open_rgb(s['source_path']);crop=exp.open_rgb(s['crop_input_path']);clean=exp.open_rgb(s['clean_path']) if s['clean_path'] else None
        truth=exp.image(s['truth_path'])>0 if s['truth_path'] else None;ignore=exp.image(s['ignore_path'])>0 if s['ignore_path'] else None
        for seed in exp.SEEDS:
            for mode in exp.MODES:
                r=lookup[s['sample_id'],mode,seed];assert r['protocol_sha256']==exp.sha(OUT/'protocol.json')
                for k in ('roi','final','raw'):
                    if r.get(k+'_path'):assert exp.sha(r[k+'_path'])==r[k+'_sha256']
                roi=exp.open_rgb(r['roi_path']);final=exp.open_rgb(r['final_path']);mask=exp.image(s['masks'][mode]['writeback_path'])>0
                assert exp.metrics(roi,crop,clean,truth,ignore,mask)==r['scores']
                assert exp.metrics(crop,crop,clean,truth,ignore,np.zeros_like(mask))==r['input_control_scores']
                np.testing.assert_array_equal(np.asarray(roi)[~mask],np.asarray(crop)[~mask])
                expected=source.copy();expected.paste(roi,s['crop_box'][:2]);np.testing.assert_array_equal(np.asarray(final),np.asarray(expected))
                if not r['passthrough']:
                    assert r['effective_steps']==22 and r['decode_tiles'] and all(v['finite'] for v in r['denoising_steps']) and all(v['finite'] for v in r['decode_tiles'])
                    raw=exp.open_rgb(r['raw_path']);projected=raw.crop((0,0,*s['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS)
                    expected=Image.composite(projected,crop,Image.fromarray(mask.astype(np.uint8)*255));np.testing.assert_array_equal(np.asarray(roi),np.asarray(expected))
                    key=(s['sample_id'],seed);rng.setdefault(key,r['initial_rng_sha256']);assert rng[key]==r['initial_rng_sha256']
                else:np.testing.assert_array_equal(np.asarray(roi),np.asarray(crop))
                checks+=1
            for i,mode in enumerate(exp.MODES):
                for previous in exp.MODES[:i]:
                    if all(exp.sha(s['masks'][mode][k])==exp.sha(s['masks'][previous][k]) for k in ('writeback_path','generation_path')):
                        a=exp.open_rgb(lookup[s['sample_id'],mode,seed]['roi_path']);b=exp.open_rgb(lookup[s['sample_id'],previous,seed]['roi_path'])
                        np.testing.assert_array_equal(np.asarray(a),np.asarray(b));identical_condition_checks+=1
    groups={kind:{m:aggregate([r for r in rows if r['kind']==kind and r['mode']==m]) for m in exp.MODES} for kind in ('synthetic','texture')}
    paired={}
    for reference in ('raw','previous_safe'):
        changes=[]
        for s in p['samples']:
            if s['kind']=='real':continue
            a=aggregate([lookup[s['sample_id'],reference,seed] for seed in exp.SEEDS]);b=aggregate([lookup[s['sample_id'],'context_safe',seed] for seed in exp.SEEDS])
            changes.append(dict(sample_id=s['sample_id'],source_id=s['source_id'],kind=s['kind'],
                mse_delta={k:b[k]['mse']-a[k]['mse'] if a[k]['mse'] is not None else None for k in ('damage','normal','all')}))
        paired['context_safe_minus_'+reference]=changes
    summary=dict(photos=len(p['samples']),results=checks,seeds=list(exp.SEEDS),groups=groups,paired_source_mean_differences=paired,mask_diagnostics=diagnostic,
        inference_seconds=sum(r['elapsed_seconds'] for r in rows),peak_gpu_allocated_GiB=max(r['peak_cuda_allocated_GiB'] for r in rows),
        peak_gpu_reserved_GiB=max(r['peak_cuda_reserved_GiB'] for r in rows),resources=exp.read(OUT/'resources.json'),
        experiment_diffusion_calls=sum(not r['passthrough'] for r in rows),extra_equivalence_calls=1,actual_diffusion_calls=sum(not r['passthrough'] for r in rows)+1,
        equivalence_seconds=equivalence['elapsed_seconds'],prompt_cache_exact_equivalence_verified=True,source_overlap_audit=exp.read(OUT/'source_overlap_audit.json'))
    exp.write(OUT/'summary.json',summary);preview();render(p,rows,summary)
    size=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file() and f.stat().st_nlink==1)
    exp.write(OUT/'audit.json',dict(status='passed',results_verified=checks,detector_feature_score_mask_reconstructions=36,
        automatic_crops_generation_and_writeback_reconstructed=True,metrics_recomputed=True,composites_reconstructed=True,
        outside_branch_writeback_unchanged=True,common_crop_and_rng_start_verified=True,finite_latents_and_decodes=True,
        manual_masks_or_roi_used=False,original_first21_records_unchanged=True,cached_prompt_raw_pixels_exactly_equal=True,continuation_and_dependency_hashes_verified=True,identical_condition_result_checks=identical_condition_checks,
        independent_file_bytes_before_audit=size,index_sha256=exp.sha(OUT/'index.html'),report_script_sha256=exp.sha(__file__)))
    print(json.dumps(dict(groups=groups,paired=paired,inference_seconds=summary['inference_seconds'],output_MiB=size/2**20),indent=2),flush=True)

def render(p,rows,stats):
    lookup={(r['sample_id'],r['mode'],r['seed']):r for r in rows};observations=exp.read(OUT/'observations.json') if (OUT/'observations.json').exists() else {};payload=[]
    rel=lambda f:Path(f).relative_to(OUT).as_posix()
    for s in p['samples']:
        d=Path(s['source_path']).parent
        item=dict(id=s['sample_id'],kind=s['kind'],box=s['crop_box'],crop=rel(s['crop_input_path']),full=rel(s['source_path']),context=rel(d/'automatic_window.png'),clean=rel(s['clean_path']) if s['clean_path'] else None,
            observation=observations.get(s['sample_id'],{}).get('observation',''),outputs={})
        for seed in exp.SEEDS:
            item['outputs'][str(seed)]={}
            for m in exp.MODES:
                r=lookup[s['sample_id'],m,seed];item['outputs'][str(seed)][m]=dict(crop=rel(r['roi_path']),full=rel(r['final_path']),overlay=rel(d/f'{m}_overlay.png'),scores=r['scores'],passthrough=r['passthrough'])
        payload.append(item)
    table=[];fmt=lambda x:'无评分像素' if x is None else f'{x:.2f}'
    for kind,title in [('synthetic','4 张连续划痕图'),('texture','4 张纹理磨损图')]:
        g=stats['groups'][kind]['raw'];table.append(f'<tr><td>{title}</td><td>不修复</td><td>{fmt(g["damage"]["input_mse"])}</td><td>{fmt(g["normal"]["input_mse"])}</td><td>{fmt(g["all"]["input_mse"])}</td><td>0</td></tr>')
        for m in exp.MODES:
            g=stats['groups'][kind][m];table.append(f'<tr><td>{title}</td><td>{LABELS[m]}</td><td>{fmt(g["damage"]["mse"])}</td><td>{fmt(g["normal"]["mse"])}</td><td>{fmt(g["all"]["mse"])}</td><td>{fmt(g["damage"]["repair_gain"])}</td></tr>')
    panels=''.join(f'<article><h3>{title}</h3><a id="link_{k}" target="_blank"><img id="img_{k}"></a><p id="metric_{k}"></p></article>' for k,title in [('input','破损原图'),*LABELS.items()])
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>上下文检测能否改善修复</title>
<style>body{margin:0;background:#f3f2ed;color:#213d3a;font:16px/1.6 system-ui}main{max-width:1350px;margin:auto;padding:25px}h1{font-size:29px;margin:0}.note{padding:13px 17px;background:#fff1d7;border-left:4px solid #bf8a27}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;position:sticky;top:0;background:#f3f2ed;padding:14px 0;z-index:2}select,button{font:inherit;padding:8px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}article{background:white;border:1px solid #d8ded6;padding:12px}h3{font-size:17px;margin:0 0 8px}article img{width:100%;height:auto}article p{font-size:14px;margin:8px 0}details{margin:18px 0}details img{max-width:650px;width:100%}table{border-collapse:collapse;width:100%;background:#fff}td,th{text-align:left;border-bottom:1px solid #ddd;padding:10px;font-size:14px}a{color:#166f64}small{color:#54706a}@media(max-width:650px){main{padding:14px}.grid{grid-template-columns:1fr}}</style>
<main><h1>上下文检测，能否让照片修得更好？</h1><p>4 张新来源真实照片＋8 张合成图 · 三种自动掩码 · 两个固定种子 · 72 个修复结果。</p>
<p><strong>本轮观察：合成划痕部分改善，真实照片仍有关键细节误改。</strong>划痕组约 97% 的破损区误差降低来自同一张粗亮线图；纹理组整窗误差仍高于不修复。收益受照片与种子影响，暂不替换默认方案。</p>
<p><a href="findings.md">查看本轮结论</a> · <a href="summary.json">完整指标</a> · <a href="audit.json">核验记录</a></p>
<p class="note"><strong>只修复一个自动窗口。</strong>程序从原候选中选择一处最多 512×512 的窗口，三组在同一位置放大到 1024 修复，再通过各自掩码写回。查看全图时，窗口之外仍是原图。没有人工掩码或人工选框。</p>
<div class="controls"><label>照片 <select id="kind"><option value="real">真实照片复验</option><option value="synthetic">合成连续划痕</option><option value="texture">合成纹理磨损</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>种子 <select id="seed"><option>42</option><option>123</option></select></label><label>查看 <select id="view"><option value="crop">修复局部</option><option value="full">放回全图</option><option value="overlay">自动掩码</option></select></label></div>
<p id="name"></p><div class="grid">__PANELS__</div><p id="observation" class="note"></p>
<details><summary>自动选择的窗口（红框）</summary><img id="context"></details><details id="cleanWrap"><summary>合成前参考图</summary><img id="clean"></details>
<details open><summary>定量结果：漏修与正常区域误改</summary><p>以下均按同一窗口、全部已知损伤像素计算，包括未检出和被删去的部分。误差越低越好；修复收益为“修复前破损区误差－修复后误差”，负值表示变差。整窗误差同时计入破损与正常区域：局部损伤改善可能被正常内容误改抵消。每组只有 4 个独立照片来源，两个种子用于稳定性比较。</p><div style="overflow:auto"><table><thead><tr><th>组别</th><th>方法</th><th>破损区 MSE ↓</th><th>正常区 MSE ↓</th><th>整窗 MSE ↓</th><th>破损区收益 ↑</th></tr></thead><tbody>__TABLE__</tbody></table></div></details>
<p class="note">真实照片来源未出现在已核查的历史实验记录中，但没有真实像素真值。合成背景未参与此前划痕检测实验，曾用于 LoRA 对照；它们不是全新盲测数据。“正常区”仅指新增合成损伤之外，参考图可能已有旧损伤。输入变化少不等于修复更好。</p>
<p><small>冻结混合 A 检测器与两版保细线筛选器。本地 SDXL 基础模型，30 步、强度 0.75；无 LoRA、无 SwinIR、无训练、无下载。<a href="protocol.json">冻结方案</a> · <a href="source_overlap_audit.json">来源核查</a> · <a href="observations.json">助手观察范围</a></small></p></main>
<script>const data=__DATA__;const $=id=>document.getElementById(id);let subset=[];const keys=['input','raw','previous_safe','context_safe'];
function fill(){subset=data.filter(r=>r.kind===$('kind').value);$('sample').innerHTML=subset.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');draw()}
function draw(){const r=subset[Number($('sample').value)||0];if(!r)return;const seed=$('seed').value,view=$('view').value;const out=r.outputs[seed];$('name').textContent=r.id+' · 同一自动窗口 '+r.box.join(', ');for(const k of keys){let src;if(k==='input'){src=view==='full'?r.full:r.crop;$('metric_'+k).textContent='未修复输入'}else{const o=out[k],s=o.scores;src=o[view];$('metric_'+k).textContent=s.damage?('破损区误差 '+(s.damage.mse===null?'无评分像素':s.damage.mse.toFixed(2))+' · 正常区误差 '+(s.normal.mse===null?'无评分像素':s.normal.mse.toFixed(2))):('无真实像素真值 · 窗口内改动 '+s.changed_pixels+' 个像素');if(o.passthrough)$('metric_'+k).textContent+=' · 空掩码，保留原图'}$('img_'+k).src=src;$('link_'+k).href=src} $('context').src=r.context;$('cleanWrap').hidden=!r.clean;if(r.clean)$('clean').src=r.clean;$('observation').hidden=!r.observation;$('observation').textContent='助手对保存结果的目视观察（不是人工评分或真值）：'+r.observation;}
$('kind').onchange=fill;for(const id of ['sample','seed','view'])$(id).onchange=draw;for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('sample').value=(Number($('sample').value)+d+subset.length)%subset.length;draw()};fill();</script></html>'''
    doc=doc.replace('__PANELS__',panels).replace('__TABLE__',''.join(table)).replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (OUT/'index.html').write_text(doc,encoding='utf-8')

def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    assert (OUT/'audit.json').is_file()
    server=ThreadingHTTPServer(('127.0.0.1',8890),partial(SimpleHTTPRequestHandler,directory=str(OUT)))
    print('Review at http://127.0.0.1:8890/index.html',flush=True);server.serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('preview','report','serve'))
    globals()[p.parse_args().action]()
