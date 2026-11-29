"""Audit and show the fixed mixture experiment; never tune models or thresholds."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import math

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
import pilot_mixed_scratch_detector as exp

OUT=exp.OUT
LABELS=dict(base='原检测器',texture='只学纹理 · 300 步',lines='只学连续划痕 · 300 步',mixed='混合训练 A · 300 步',mixed_repeat='混合训练 B · 300 步')


def aggregate(rows,mode):
    values=[r['outputs'][mode]['scores'] for r in rows]
    has_truth=bool(values) and all('tp' in v for v in values)
    tp,fp,fn=[sum(v.get(k,0) for v in values) for k in ('tp','fp','fn')]
    n=sum(v.get('line_count',0) for v in values)
    return dict(images=len(values),has_pixel_truth=has_truth,tp=tp if has_truth else None,fp=fp if has_truth else None,fn=fn if has_truth else None,
                precision=tp/max(tp+fp,1) if has_truth else None,recall=tp/max(tp+fn,1) if has_truth else None,f1=2*tp/max(2*tp+fp+fn,1) if has_truth else None,
                mean_coverage=float(np.mean([v['coverage'] for v in values])) if values else None,
                line_count=n,lines_90pct=sum(v.get('lines_90pct',0) for v in values),
                line_90pct_fraction=sum(v.get('lines_90pct',0) for v in values)/n if n else None,
                mean_line_coverage=sum(v.get('line_coverage_sum',0) for v in values)/n if n else None)


def groups_for(rows):
    groups={k:[r for r in rows if r['kind']==k] for k in ('texture','new_lines','synthetic','texture_control','source_control','real')}
    for width in ('thin','thick'):
        for polarity in ('bright','dark'):
            groups[f'new_{width}_{polarity}']=[r for r in groups['new_lines'] if r['width_class']==width and r['polarity']==polarity]
    return groups


def paired(rows,arm):
    delta={}
    for source in sorted({r['source_id'] for r in rows}):
        sample=[r for r in rows if r['source_id']==source]
        delta[source]=aggregate(sample,arm+'_union')['f1']-aggregate(sample,'base_union')['f1']
    return dict(sources=len(delta),improved=sum(v>0 for v in delta.values()),worsened=sum(v<0 for v in delta.values()),
                unchanged=sum(v==0 for v in delta.values()),mean_source_f1_change=float(np.mean(list(delta.values()))),deltas=delta)


def comparison(row,record):
    rgb=exp.image(row['files']['input']['path'],'RGB');panels=[Image.fromarray(rgb)]
    for arm in exp.ALL_ARMS:
        mask=exp.image(OUT/record['outputs'][arm+'_union']['mask_path'])>0
        painted=rgb.copy();painted[mask]=np.rint(painted[mask]*.45+np.array([255,35,65])*.55).astype(np.uint8)
        panels.append(Image.fromarray(painted))
    canvas=Image.new('RGB',(1230,1040),'#f4f3ef');draw=ImageDraw.Draw(canvas)
    names=('Input','Original detector','Texture only','Lines only','Mixed A','Mixed B')
    for i,panel in enumerate(panels):
        x,y=(i%3)*410,(i//3)*510;thumb=ImageOps.contain(panel,(398,466))
        canvas.paste(thumb,(x+(410-thumb.width)//2,y+34))
        draw.text((x+8,y+8),names[i],fill='black')
    draw.text((8,1020),row['sample_id']+' | red: automatic candidate; union threshold 0.4',fill='black')
    (OUT/'comparisons').mkdir(exist_ok=True);canvas.save(OUT/'comparisons'/f'{row["sample_id"]}.jpg',quality=94)


def preview():
    p=exp.read(OUT/'protocol.json');rows=exp.read(OUT/'records.json')
    lookup={r['sample_id']:r for r in rows};made=[]
    for row in p['evaluation']:
        record=lookup[row['sample_id']];target=OUT/'comparisons'/f'{row["sample_id"]}.jpg'
        if row['kind']=='real' and not target.exists() and all(arm+'_union' in record['outputs'] for arm in exp.ALL_ARMS):
            for arm in exp.ALL_ARMS:
                o=record['outputs'][arm+'_union'];assert exp.sha(OUT/o['mask_path'])==o['mask_sha256']
            comparison(row,record);made.append(row['sample_id'])
    print(json.dumps(dict(new_previews=made)),flush=True)


def progress():
    rows=exp.read(OUT/'records.json');groups=groups_for(rows)
    complete=[a for a in exp.ALL_ARMS if all(a+'_union' in r['outputs'] for r in rows)]
    brief={}
    for group in ('texture','new_lines','synthetic'):
        brief[group]={}
        for arm in complete:
            s=aggregate(groups[group],arm+'_union')
            brief[group][arm]={k:s[k] for k in ('images','precision','recall','f1','line_90pct_fraction')}
    print(json.dumps(dict(completed_arms=complete,groups=brief),indent=2),flush=True)


def storage_bytes(p):
    external=set()
    for row in p['training']+p['evaluation']:
        for f in row['files'].values():
            path=Path(f['path'])
            if not path.is_relative_to(OUT):s=path.stat();external.add((s.st_dev,s.st_ino))
    for f in p['dependencies']:
        path=Path(f)
        if not path.is_relative_to(OUT):s=path.stat();external.add((s.st_dev,s.st_ino))
    seen=set();total=0
    for path in OUT.rglob('*'):
        if not path.is_file():continue
        s=path.stat();assert s.st_ino
        key=(s.st_dev,s.st_ino)
        if key not in seen and key not in external:total+=s.st_size
        seen.add(key)
    return total


def report():
    p=exp.read(OUT/'protocol.json');exp.verify(p)
    assert exp.read(OUT/'status.json')['status']=='complete'
    rows=exp.read(OUT/'records.json');assert len(rows)==len(p['evaluation'])==205
    old_protocol=exp.read(exp.PREV/'protocol.json');old_runtime=exp.read(exp.PREV/'training_runtime.json')
    training={}
    for arm in exp.ARMS:
        log=exp.read(OUT/arm/'training_log.json');runtime=exp.read(OUT/arm/'runtime.json')
        assert len(log)==runtime['steps']==300 and runtime['frozen_state_unchanged']
        assert runtime['frozen_state_sha256']==old_runtime['frozen_state_sha256']
        assert exp.sha(runtime['checkpoint']['path'])==runtime['checkpoint']['sha256']
        assert runtime['kind_counts']==p['data_mix'][arm]
        for job,entry in zip(p['schedules'][arm],log):
            assert entry['step']==job['step'] and entry['kind']==job['kind']
            assert entry['sample_id']==p['training'][job['training_index']]['sample_id']
            assert all(math.isfinite(entry[k]) for k in ('loss','bce','dice_loss','grad_norm'))
        if arm in ('lines','mixed'):
            for a,b in zip(p['schedules'][arm],old_protocol['schedule']):
                assert all(a[k]==b[k] for k in ('step','training_index','negative','rotate','flip','invert'))
        training[arm]=runtime
    regenerated=0
    for row in p['training']:
        if 'line_input' not in row['files']:continue
        clean=exp.image(row['files']['clean']['path'])
        expected=exp.line_pair(clean,exp.seed_for('train:'+row['sample_id']))
        for key,arr in zip(('line_input','line_truth','line_ignore'),expected[:3]):
            actual=exp.image(row['files'][key]['path']);np.testing.assert_array_equal(actual if key=='line_input' else actual>0,arr)
        with np.load(row['files']['line_segments']['path']) as f:np.testing.assert_array_equal(f['layers'],expected[3])
        regenerated+=1
    checked=0;cached=0
    for row,record in zip(p['evaluation'],rows):
        assert row['sample_id']==record['sample_id'] and set(record['outputs'])==set(exp.MODES)
        shape=exp.image(row['files']['input']['path']).shape
        if row['kind']=='new_lines':
            expected=exp.line_pair(exp.image(row['files']['clean']['path']),exp.seed_for('evaluation:'+row['sample_id']),row['width_class'],row['polarity'])
            for key,arr in zip(('input','truth','ignore'),expected[:3]):
                actual=exp.image(row['files'][key]['path']);np.testing.assert_array_equal(actual if key=='input' else actual>0,arr)
            with np.load(row['files']['segments']['path']) as f:np.testing.assert_array_equal(f['layers'],expected[3])
            regenerated+=1
        for mode,o in record['outputs'].items():
            path=OUT/o['mask_path'];assert exp.sha(path)==o['mask_sha256']
            mask=exp.image(path);assert mask.shape==shape and set(np.unique(mask))<={0,255}
            assert exp.score(mask,row)==o['scores']
            if mode.endswith('_union'):
                original=exp.image(OUT/record['outputs'][mode.replace('_union','_original')]['mask_path'])
                assert np.all(mask[original>0]>0)
            checked+=1;cached+=int(o['reused_historical_mask'])
    assert checked==2050 and cached==436 and regenerated==406
    groups=groups_for(rows)
    stats=dict(groups={k:{m:aggregate(v,m) for m in exp.MODES} for k,v in groups.items()},
        paired={k:{a:paired(groups[k],a) for a in exp.ALL_ARMS if a!='base'} for k in ('texture','new_lines','synthetic')},
        training=training,historical_texture_training=old_runtime,evaluation=exp.read(OUT/'evaluation_runtime.json'))
    exp.write(OUT/'summary.json',stats)
    payload=[];(OUT/'overlays').mkdir(exist_ok=True)
    for row,record in zip(p['evaluation'],rows):
        sid=row['sample_id'];outputs={}
        for mode,o in record['outputs'].items():
            mask=exp.image(OUT/o['mask_path'])>0;rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[255,35,65,255]
            overlay=OUT/'overlays'/f'{sid}_{mode}.png';Image.fromarray(rgba).save(overlay)
            outputs[mode]=dict(mask=Path(o['mask_path']).as_posix(),overlay=overlay.relative_to(OUT).as_posix(),scores=o['scores'])
        truth=None
        if 'truth' in row['files']:
            truth=f'inputs/{sid}_truth.png';exp.link(row['files']['truth']['path'],OUT/truth)
        payload.append(dict(id=sid,source=row['source_id'],kind=row['kind'],input=f'inputs/{sid}.png',truth=truth,outputs=outputs))
        if row['kind']=='real':comparison(row,record)
    render(stats,payload)
    exp.write(OUT/'audit.json',dict(status='passed',images=205,masks_verified=checked,reused_historical_masks_verified=cached,
        regenerated_line_pairs_verified=regenerated,metrics_recomputed=True,training_schedule_matched_to_texture_control=True,
        frozen_model_state_unchanged=True,source_content_clean_hash_disjoint=True,validation_texture_files_excluded=True,
        manual_masks_or_roi_used=False,protocol_sha256=exp.sha(OUT/'protocol.json'),records_sha256=exp.sha(OUT/'records.json'),
        summary_sha256=exp.sha(OUT/'summary.json'),index_sha256=exp.sha(OUT/'index.html'),report_script_sha256=exp.sha(__file__),
        new_bytes_deduplicated_against_external_hardlinks=storage_bytes(p)))
    print(json.dumps({k:{a:stats['groups'][k][a+'_union'] for a in exp.ALL_ARMS} for k in ('texture','new_lines','synthetic')},indent=2),flush=True)


def render(stats,payload):
    rows=[];pct=lambda v:f'{v*100:.2f}%'
    titles=dict(texture='纹理验证 · 38 图 / 24 来源',new_lines='新增划痕 · 96 图 / 24 来源',synthetic='旧划痕 · 32 图 / 8 来源')
    for group,title in titles.items():
        for arm in exp.ALL_ARMS:
            s=stats['groups'][group][arm+'_union'];line='—' if s['line_90pct_fraction'] is None else pct(s['line_90pct_fraction'])
            rows.append(f'<tr><td>{title}</td><td>{LABELS[arm]}</td><td>{pct(s["precision"])}</td><td>{pct(s["recall"])}</td><td>{s["f1"]:.4f}</td><td>{line}</td></tr>')
    panels='<article><h3>输入照片</h3><div class="picture"><img id="input"></div><p id="name" class="metric"></p></article>'
    for arm in exp.ALL_ARMS:
        panels+=f'<article><h3>{LABELS[arm]}</h3><div class="picture"><img id="{arm}"><img class="overlay" id="{arm}_overlay"></div><p id="{arm}_metric" class="metric"></p></article>'
    sentence='；'.join(f'{title.split(" · ")[0]}：原模型 {stats["groups"][k]["base_union"]["f1"]:.3f}，混合 A {stats["groups"][k]["mixed_union"]["f1"]:.3f}，混合 B {stats["groups"][k]["mixed_repeat_union"]["f1"]:.3f}' for k,title in titles.items())
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>混合训练划痕检测实验</title>
<style>body{margin:0;background:#f4f3ef;color:#1e3636;font:16px/1.6 system-ui}main{max-width:1480px;margin:auto;padding:24px}h1{font-size:28px;margin:0}p{max-width:1250px}.note{padding:13px;background:#fff1d8;border-left:4px solid #b78021}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;position:sticky;top:0;padding:15px 0;background:#f4f3ef;z-index:3}select,button{font:inherit;padding:8px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}article{padding:10px;background:white;border:1px solid #d8dcd5}h3{font-size:16px;margin:0 0 9px}.picture{position:relative;line-height:0}.picture img{width:100%;height:auto}.overlay{position:absolute;top:0;left:0;opacity:.55}.metric{font-size:13px;min-height:42px;margin:10px 0 0}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{text-align:left;padding:9px;border-bottom:1px solid #dadcd5}details{margin:22px 0}a{color:#226b6a}#truth{max-width:550px;width:100%}small{color:#506662}@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:14px}}</style>
<main><h1>混合训练，能否同时检出划痕与纹理破损？</h1><p>原检测器 / 只学纹理 / 只学连续划痕 / 混合 A / 混合 B · 205 个输入 · 固定阈值 0.4</p>
<p><strong>正反色合并 F1：__RESULT__。</strong> <a href="findings.md">完整结论与下一步</a></p>
<p class="note">红色为算法自动预测。三个新模型各训练 300 步，混合方案为 113 步纹理、112 步连续划痕、75 步原目标图。A 与纹理对照使用相同来源顺序及增强，B 更换训练种子。目标图属于助手审核的弱负样本，可能已有旧损伤；真实照片没有像素真值，合成指标不是实际照片准确率。这里展示检测掩码，尚未验证新的修复效果。</p>
<p><strong>还存在的代价：</strong>混合 A 的细亮 / 细暗整线覆盖率从原模型的 91.67% / 80.56% 降为 83.33% / 70.83%；整体提升主要来自粗划痕。真实照片仍误选树枝、电杆、人物轮廓和衣饰。两次混合训练的纹理验证均为 24/24 个来源改善，新划痕均为 22/24 个来源改善；这些结果尚不支持更换默认方案。</p>
<div class="controls"><label>组别 <select id="kind"><option value="real">真实照片 · 7 张</option><option value="new_lines">新增连续划痕验证</option><option value="texture">纹理验证</option><option value="synthetic">旧划痕复验</option><option value="texture_control">纹理来源图对照</option><option value="source_control">旧来源图对照</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>推理 <select id="mode"><option value="union">正反色合并</option><option value="original">仅原色</option></select></label><label>透明度 <input id="opacity" type="range" min="0" max="100" value="55"></label><label><input id="raw" type="checkbox">黑白掩码</label></div>
<div class="grid">__PANELS__</div><details id="truthWrap"><summary>查看合成真值（仅实际注入的损伤）</summary><img id="truth"></details>
<details open><summary>主要检测结果</summary><p>精确率越高，所选区域中已知损伤的比例越高；召回率越高，漏检越少。整线覆盖表示一条合成线至少 90% 的已知像素被覆盖，不等于所有片段在拓扑上连通。多个变体和多个训练种子不增加独立照片来源数。</p><div style="overflow:auto"><table><thead><tr><th>评价组</th><th>模型</th><th>精确率</th><th>召回率</th><th>F1</th><th>整线 ≥90% 覆盖</th></tr></thead><tbody>__TABLE__</tbody></table></div></details>
<p><small>训练、验证按来源隔离，验证纹理文件排除于训练；新划痕图采用新注入图案，但背景照片已经参与先前开发，因此不称为全新盲测。旧 32 张图也是开发集。没有下载模型、手绘掩码、人工选框或阈值重选。<a href="summary.json">完整统计</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">核验记录</a> · <a href="observations.json">助手观察</a></small></p></main>
<script>const data=__DATA__;const arms=['base','texture','lines','mixed','mixed_repeat'];const $=id=>document.getElementById(id);const pct=v=>(100*v).toFixed(2)+'%';let subset=[];
function fill(){subset=data.filter(r=>r.kind===$('kind').value);$('sample').innerHTML=subset.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');draw()}
function draw(){const r=subset[Number($('sample').value)||0];if(!r)return;$('input').src=r.input;$('name').textContent=r.source+' · '+r.id;for(const arm of arms){const o=r.outputs[arm+'_'+$('mode').value],s=o.scores;$(arm).src=$('raw').checked?o.mask:r.input;$(arm+'_overlay').src=o.overlay;$(arm+'_overlay').style.opacity=$('raw').checked?'0':String(Number($('opacity').value)/100);$(arm+'_metric').textContent='选中面积 '+pct(s.coverage)+(s.f1===undefined?' · 无像素真值':' · P '+pct(s.precision)+' / R '+pct(s.recall)+' / F1 '+s.f1.toFixed(3))+(s.line_count?' · 整线覆盖 '+s.lines_90pct+'/'+s.line_count:'')}$('truthWrap').hidden=!r.truth;if(r.truth)$('truth').src=r.truth}
$('kind').onchange=fill;for(const id of ['sample','mode','raw'])$(id).onchange=draw;$('opacity').oninput=draw;for(const [id,offset] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('sample').value=(Number($('sample').value)+offset+subset.length)%subset.length;draw()};fill();</script></html>'''
    doc=doc.replace('__RESULT__',sentence).replace('__PANELS__',panels).replace('__TABLE__',''.join(rows)).replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (OUT/'index.html').write_text(doc,encoding='utf-8')


def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    assert (OUT/'audit.json').is_file()
    server=ThreadingHTTPServer(('127.0.0.1',8887),partial(SimpleHTTPRequestHandler,directory=str(OUT)))
    print('Review at http://127.0.0.1:8887/index.html',flush=True);server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('report','preview','progress','serve'))
    args=parser.parse_args();{'report':report,'preview':preview,'progress':progress,'serve':serve}[args.action]()
