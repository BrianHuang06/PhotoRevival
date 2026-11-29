"""Reconstruct fixed gates, summarize by source, and serve local comparison."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import mixed_candidate_verifier as exp

OUT=exp.OUT
LABELS={'base_raw':'原检测器', 'base_old':'原检测器＋旧筛选'}
for a,title in [('mixed','混合 A'),('mixed_repeat','混合 B')]:
    for suffix,tail in [('raw','原候选'),('old_transfer','直接套旧筛选'),('balanced','新筛选·追求 F1'),('thin_safe','新筛选·保细线'),('confidence','仅提高置信阈值')]:
        LABELS[a+'_'+suffix]=title+'＋'+tail


def aggregate(rows,mode):
    values=[r['outputs'][mode]['scores'] for r in rows]
    baseline='base_raw' if mode.startswith('base_') else ('mixed_repeat_raw' if mode.startswith('mixed_repeat_') else 'mixed_raw')
    bs=[r['outputs'][baseline]['scores'] for r in rows]
    result=dict(images=len(rows),mean_coverage=float(np.mean([v['coverage'] for v in values])),
        removed_candidate_fraction=sum(v['removed_candidate_pixels'] for v in values)/max(sum(v['baseline_candidate_pixels'] for v in values),1))
    if values and 'tp' in values[0]:
        tp,fp,fn=[sum(v[k] for v in values) for k in ('tp','fp','fn')]
        result.update(exp.previous.totals(tp,fp,tp+fn))
        result.update(tp_retention=tp/max(sum(v['tp'] for v in bs),1),fp_removed_fraction=1-fp/max(sum(v['fp'] for v in bs),1))
    n=sum(v.get('line_count',0) for v in values)
    if n: result.update(line_count=n,lines_90pct=sum(v['lines_90pct'] for v in values),line_90pct_fraction=sum(v['lines_90pct'] for v in values)/n)
    return result


def groups_for(rows):
    groups={k:[r for r in rows if r['kind']==k] for k in ('texture','new_lines','synthetic','texture_control','source_control','real')}
    for width in ('thin','thick'):
        for polarity in ('bright','dark'):
            groups[f'{width}_{polarity}']=[r for r in groups['new_lines'] if r['width_class']==width and r['polarity']==polarity]
    return groups


def paired(rows,mode,reference):
    deltas={}
    for source in sorted({r['source_id'] for r in rows}):
        source_rows=[r for r in rows if r['source_id']==source]
        deltas[source]=aggregate(source_rows,mode)['f1']-aggregate(source_rows,reference)['f1']
    return dict(reference=reference,sources=len(deltas),improved=sum(v>0 for v in deltas.values()),worsened=sum(v<0 for v in deltas.values()),
                unchanged=sum(v==0 for v in deltas.values()),mean_source_f1_delta=float(np.mean(list(deltas.values()))),deltas=deltas)


def progress():
    rows=exp.read(OUT/'records.json'); complete=[m for m in exp.MODES if all(m in r['outputs'] for r in rows)]
    groups=groups_for(rows)
    print(json.dumps({k:{m:aggregate(groups[k],m) for m in complete} for k in ('texture','new_lines','synthetic')},indent=2),flush=True)


def comparison(row,record,repeat=True):
    rgb=exp.image(row['files']['input']['path'],'RGB'); panels=[Image.fromarray(rgb)]
    modes=['mixed_raw','mixed_old_transfer','mixed_balanced','mixed_thin_safe','mixed_repeat_thin_safe' if repeat else 'base_old']
    for mode in modes:
        mask=exp.image(OUT/record['outputs'][mode]['mask_path'])>0; painted=rgb.copy()
        painted[mask]=np.rint(painted[mask]*.45+np.array([255,35,65])*.55).astype(np.uint8);panels.append(Image.fromarray(painted))
    canvas=Image.new('RGB',(1230,1040),'#f4f3ef'); draw=ImageDraw.Draw(canvas)
    names=['Input','Mixed A raw','Mixed A old filter','Mixed A F1 gate','Mixed A thin-safe gate','Mixed B same thin-safe gate' if repeat else 'Original detector + old filter']
    for i,panel in enumerate(panels):
        x,y=(i%3)*410,(i//3)*510; thumb=ImageOps.contain(panel,(398,466));canvas.paste(thumb,(x+(410-thumb.width)//2,y+34));draw.text((x+8,y+8),names[i],fill='black')
    draw.text((8,1020),row['sample_id']+' | red: algorithm candidate; no manual masks',fill='black')
    suffix='' if repeat else '_A_preview'
    (OUT/'comparisons').mkdir(exist_ok=True); canvas.save(OUT/'comparisons'/f'{row["sample_id"]}{suffix}.jpg',quality=94)


def preview():
    p=exp.read(OUT/'protocol.json'); records={r['sample_id']:r for r in exp.read(OUT/'records.json')}; made=[]
    needed=['mixed_raw','mixed_old_transfer','mixed_balanced','mixed_thin_safe','mixed_repeat_thin_safe']
    for row in p['evaluation']:
        if row['kind']!='real':continue
        r=records[row['sample_id']]
        if all(m in r['outputs'] for m in needed) and not (OUT/'comparisons'/f'{row["sample_id"]}.jpg').exists():
            for m in needed:assert exp.sha(OUT/r['outputs'][m]['mask_path'])==r['outputs'][m]['mask_sha256']
            comparison(row,r);made.append(row['sample_id'])
        elif all(m in r['outputs'] for m in needed[:-1]) and 'base_old' in r['outputs'] and not (OUT/'comparisons'/f'{row["sample_id"]}_A_preview.jpg').exists():
            for m in needed[:-1]+['base_old']:assert exp.sha(OUT/r['outputs'][m]['mask_path'])==r['outputs'][m]['mask_sha256']
            comparison(row,r,repeat=False);made.append(row['sample_id']+'_A_preview')
    print(json.dumps(dict(created=made)),flush=True)


def report():
    import joblib
    p=exp.read(OUT/'protocol.json');exp.verify(p); assert exp.read(OUT/'status.json')['status']=='complete'
    parent=exp.read(exp.mixed.OUT/'protocol.json')
    used=[parent['training'][j['training_index']] for a in exp.ARMS for j in parent['schedules'][a]]
    chosen=[j['row'] for j in p['jobs']]
    assert not {r['content_group'] for r in used}&{r['content_group'] for r in chosen}
    assert not {r['files']['clean']['sha256'] for r in used}&{r['files']['clean']['sha256'] for r in chosen}
    s=exp.read(OUT/'selection.json'); assert exp.sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip()
    for f in (s['model'],s['calibration_scores'],s['feature_records']): assert exp.sha(f['path'])==f['sha256']
    classifier=joblib.load(s['model']['path']); old_selection=exp.read(exp.previous.OUT/'selection.json'); old_classifier=joblib.load(old_selection['model_path'])
    frows=exp.read(OUT/'feature_records.json'); assert len(frows)==288
    calibration=[]; arrays={}; regions=0; regenerated=0
    with np.load(s['calibration_scores']['path']) as saved_cal:
        for job,r in zip(p['jobs'],frows):
            assert job['id']==r['id'] and exp.sha(r['file']['path'])==r['file']['sha256']
            gray,truth,ignore,layers=exp.load_job(job)
            assert exp.hashlib.sha256(gray.tobytes()).hexdigest()==r['input_decoded_sha256']
            assert int((truth&~ignore).sum())==r['truth_pixels']; regenerated+=1
            with np.load(r['file']['path']) as z:d={k:z[k].copy() for k in z.files}
            assert d['x'].shape==(r['regions'],37) and np.isfinite(d['x']).all(); regions+=r['regions']
            assert int(d['tp'].sum())==r['baseline']['tp'] and int(d['fp'].sum())==r['baseline']['fp']
            if r['split']=='calibration':
                d['scores']=classifier.predict_proba(d['x'])[:,1] if len(d['x']) else np.zeros(0)
                np.testing.assert_array_equal(d['scores'],saved_cal[r['id']]);arrays[r['id']]=d;calibration.append(r)
    curves={str(t):exp.curve_entry(calibration,arrays,t) for t in exp.GATES};assert curves==s['curves']
    cc={str(t):exp.curve_entry(calibration,arrays,t,True) for t in exp.CONFIDENCES};assert cc==s['confidence_curves']
    assert s['balanced']==max(exp.GATES,key=lambda t:(curves[str(t)]['all']['f1'],-t))
    assert s['thin_safe']==max(t for t in exp.GATES if exp.feasible(curves[str(t)],curves['0.0']))
    assert s['confidence']==max(t for t in exp.CONFIDENCES if exp.feasible(cc[str(t)],curves['0.0']))
    # Label-dependent diagnostic only: theoretical FP removable by deleting
    # fragments with zero known TP. Never used to make an inference mask/gate.
    oracle={}
    for group,kinds in [('all',exp.CAL_KINDS),('thin',('thin_bright','thin_dark'))]:
        base_fp=removable=tp=0
        for r in calibration:
            if r['kind'] not in kinds:continue
            d=arrays[r['id']];base_fp+=int(d['fp'].sum());tp+=int(d['tp'].sum());removable+=int(d['fp'][d['tp']==0].sum())
        oracle[group]=dict(known_tp_preserved=tp,baseline_fp=base_fp,pure_false_region_fp=removable,
                           theoretical_fp_removable_fraction=removable/max(base_fp,1))
    records=exp.read(OUT/'records.json'); assert len(records)==205
    references={r['sample_id']:r for r in exp.read(exp.mixed.OUT/'records.json')}
    old_refs={r['sample_id']:r for r in exp.read(exp.previous.OUT/'records.json')}
    checked=reused=0; payload=[]
    (OUT/'overlays').mkdir(exist_ok=True)
    for row,record in zip(p['evaluation'],records):
        assert row['sample_id']==record['sample_id'] and set(record['outputs'])==set(exp.MODES)
        sid=row['sample_id']; predicted={}; baselines={}
        for arm in ('base',*exp.ARMS):
            ref=references[sid]['outputs'][arm+'_union']; baseline=exp.image(exp.mixed.OUT/ref['mask_path'])>0;baselines[arm]=baseline
            predicted['base_raw' if arm=='base' else arm+'_raw']=baseline
            if arm=='base' and sid in old_refs:
                predicted['base_old']=exp.image(exp.previous.OUT/old_refs[sid]['outputs']['balanced']['mask_path'])>0;continue
            region_file=record['regions'][arm];assert exp.sha(region_file['path'])==region_file['sha256']
            with np.load(region_file['path']) as z:d={k:z[k].copy() for k in z.files}
            labels=d['labels'];np.testing.assert_array_equal(labels>0,baseline)
            scores=classifier.predict_proba(d['x'])[:,1] if len(d['x']) else np.zeros(0)
            old_scores=old_classifier.predict_proba(d['x'])[:,1] if len(d['x']) else np.zeros(0)
            np.testing.assert_array_equal(scores,d['scores']);np.testing.assert_array_equal(old_scores,d['old_scores'])
            if arm=='base':predicted['base_old']=baseline&np.r_[False,old_scores>=s['old_transfer']][labels]
            else:
                for suffix in ('balanced','thin_safe'):predicted[arm+'_'+suffix]=baseline&np.r_[False,scores>=s[suffix]][labels]
                predicted[arm+'_old_transfer']=baseline&np.r_[False,old_scores>=s['old_transfer']][labels]
                predicted[arm+'_confidence']=baseline&d['confidence_keep']
        outputs={}
        for mode,o in record['outputs'].items():
            f=OUT/o['mask_path'];assert exp.sha(f)==o['mask_sha256'];raw=exp.image(f);assert set(np.unique(raw))<={0,255}
            mask=raw>0;np.testing.assert_array_equal(mask,predicted[mode])
            arm='base' if mode.startswith('base_') else ('mixed_repeat' if mode.startswith('mixed_repeat_') else 'mixed')
            baseline=baselines[arm];assert not np.any(mask&~baseline)
            stats=exp.mixed.score(raw,row);stats.update(removed_candidate_pixels=int((baseline&~mask).sum()),baseline_candidate_pixels=int(baseline.sum()))
            assert stats==o['scores'];checked+=1;reused+=int(o['reused'])
            rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[255,35,65,255]
            overlay=f'overlays/{sid}_{mode}.png';Image.fromarray(rgba).save(OUT/overlay)
            outputs[mode]=dict(mask=Path(o['mask_path']).as_posix(),overlay=overlay,scores=stats)
        truth=None
        if 'truth' in row['files']:truth=f'inputs/{sid}_truth.png';exp.link(row['files']['truth']['path'],OUT/truth)
        payload.append(dict(id=sid,source=row['source_id'],kind=row['kind'],input=f'inputs/{sid}.png',truth=truth,outputs=outputs))
        if row['kind']=='real':comparison(row,record)
    assert checked==2460 and reused==724
    groups=groups_for(records)
    stats=dict(groups={k:{m:aggregate(v,m) for m in exp.MODES} for k,v in groups.items()},
        paired={k:{m:paired(groups[k],m,'base_raw' if m.startswith('base_') else ('mixed_repeat_raw' if m.startswith('mixed_repeat_') else 'mixed_raw'))
                   for m in exp.MODES if not m.endswith('_raw')} for k in ('texture','new_lines','synthetic')},
        thresholds={k:s[k] for k in ('balanced','thin_safe','confidence','old_transfer')},
        calibration_label_dependent_diagnostic=dict(pure_false_region_oracle=oracle,used_for_selection_or_inference=False,
            explanation='Post-hoc calibration-only upper bound at exact known-TP retention; requires labels and is not an executable detector.'),
        feature_runtime=exp.read(OUT/'feature_runtime.json'),training_runtime=exp.read(OUT/'training_runtime.json'),evaluation_runtime=exp.read(OUT/'evaluation_runtime.json'))
    exp.write(OUT/'summary.json',stats);render(stats,payload)
    external=set()
    for row in [j['row'] for j in p['jobs']]+p['evaluation']:
        for f in row['files'].values(): st=Path(f['path']).stat();external.add((st.st_dev,st.st_ino))
    for f in p['dependencies']:st=Path(f).stat();external.add((st.st_dev,st.st_ino))
    seen=set();size=0
    for f in OUT.rglob('*'):
        if f.is_file():
            st=f.stat();key=(st.st_dev,st.st_ino)
            if key not in seen and key not in external:size+=st.st_size
            seen.add(key)
    exp.write(OUT/'audit.json',dict(status='passed',images=205,masks_verified=checked,reused_masks_verified=reused,
        regenerated_train_calibration_inputs=regenerated,training_calibration_regions=regions,
        calibration_curves_and_selection_reconstructed=True,region_predictions_recomputed=True,all_masks_subset_of_corresponding_raw=True,
        classifier_train_calibration_backgrounds_disjoint_from_both_backbone_runs=True,
        all_masks_and_scores_reconstructed=True,manual_masks_or_roi_used=False,
        protocol_sha256=exp.sha(OUT/'protocol.json'),selection_sha256=exp.sha(OUT/'selection.json'),records_sha256=exp.sha(OUT/'records.json'),
        summary_sha256=exp.sha(OUT/'summary.json'),index_sha256=exp.sha(OUT/'index.html'),report_script_sha256=exp.sha(__file__),
        new_bytes_deduplicated_against_external_hardlinks=size))
    print('Audit passed: 2460 masks, fixed selection, classifier scores and metrics reconstructed.',flush=True)


def render(stats,payload):
    pct=lambda v:f'{100*v:.2f}%';table=[]
    for group,title in [('texture','纹理 38 图'),('new_lines','新划痕 96 图'),('synthetic','旧划痕 32 图'),('thin_bright','细亮 24 图'),('thin_dark','细暗 24 图')]:
        for mode in exp.MODES:
            s=stats['groups'][group][mode];line=pct(s['line_90pct_fraction']) if 'line_count' in s else '—'
            table.append(f'<tr><td>{title}</td><td>{LABELS[mode]}</td><td>{s["f1"]:.4f}</td><td>{pct(s["precision"])}</td><td>{pct(s["recall"])}</td><td>{pct(s["tp_retention"])}</td><td>{line}</td></tr>')
    panels='<article><h3>输入照片</h3><div class="picture"><img id="input"></div><p id="name"></p></article>'
    for name,title in [('base','原检测器参考'),('raw','混合原候选'),('old','直接套旧筛选'),('balanced','新筛选·追求 F1'),('thin_safe','新筛选·保细线')]:
        panels+=f'<article><h3 id="{name}_title">{title}</h3><div class="picture"><img id="{name}"><img id="{name}_overlay" class="overlay"></div><p id="{name}_metric"></p></article>'
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>混合检测＋候选二次判断</title>
<style>body{margin:0;background:#f4f3ef;color:#243b3a;font:16px/1.6 system-ui}main{max-width:1480px;margin:auto;padding:24px}h1{font-size:28px;margin:0}.note{background:#fff1d8;padding:12px;border-left:4px solid #b78021}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;position:sticky;top:0;background:#f4f3ef;padding:12px 0;z-index:3}select,button{font:inherit;padding:7px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}article{background:white;padding:10px;border:1px solid #d5dcd6}h3{font-size:16px;margin:0 0 8px}.picture{position:relative;line-height:0}.picture img{width:100%;height:auto}.overlay{position:absolute;top:0;left:0;opacity:.55}article p{font-size:13px;min-height:45px;margin:8px 0}a{color:#226b6a}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #d5dcd6;text-align:left}details{margin:20px 0}#truth{width:100%;max-width:550px}small{color:#526560}@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:14px}}</style>
<main><h1>混合检测＋候选区域二次判断</h1><p>205 个输入 · 12 组固定结果 · 全部由算法自动生成 · <a href="findings.md">实验结论</a></p>
<p class="note">“保细线”是校准规则，不保证在其他照片上无误删。筛选只能保留或删除前级已有候选，无法补回漏检。真实照片没有像素真值；红色少了不等于修复更好。</p>
<p>从两次混合训练均未使用的来源中选择 64 个训练、16 个校准。只在混合 A 上训练一个新分类器；同一分类器与阈值用于混合 B 复验。目标图是弱负样本，可能自带旧损伤；验证背景已参与开发。新筛选阈值：F1 __BAL__，保细线 __SAFE__，置信对照 __CONF__。</p>
<div class="controls"><label>组别 <select id="kind"><option value="real">真实照片 · 7 张</option><option value="new_lines">新划痕验证</option><option value="texture">纹理验证</option><option value="synthetic">旧划痕复验</option><option value="texture_control">纹理来源对照</option><option value="source_control">旧来源对照</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>检测器 <select id="arm"><option value="mixed">混合 A</option><option value="mixed_repeat">混合 B·相同筛选器</option></select></label><label>原模型参考 <select id="baseMode"><option value="base_old">含旧筛选</option><option value="base_raw">未经筛选</option></select></label><label>末栏 <select id="safeMode"><option value="thin_safe">保细线筛选</option><option value="confidence">仅提高置信阈值</option></select></label><label>透明度 <input id="opacity" type="range" min="0" max="100" value="55"></label><label><input id="rawMask" type="checkbox">黑白掩码</label></div>
<div class="grid">__PANELS__</div><details id="truthWrap"><summary>程序注入真值</summary><img id="truth"></details>
<details open><summary>全部固定结果</summary><p>F1、精确率和召回率根据组内像素汇总。已检出真值保留率以各自未经筛选的检测器为参考，不等于全部损伤召回。整线覆盖指一条注入线至少 90% 的已知像素被覆盖。</p><div style="overflow:auto"><table><thead><tr><th>组别</th><th>方法</th><th>F1</th><th>精确率</th><th>召回率</th><th>已检出真值保留</th><th>整线 ≥90%</th></tr></thead><tbody>__TABLE__</tbody></table></div></details>
<p><small>没有下载、手绘掩码、人工选框、SDXL 推理或更改默认模型。<a href="summary.json">完整指标</a> · <a href="selection.json">校准曲线</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">核验</a> · <a href="observations.json">助手定性观察</a></small></p></main>
<script>const data=__DATA__;const $=id=>document.getElementById(id);const pct=v=>(100*v).toFixed(2)+'%';let subset=[];
function fill(){subset=data.filter(r=>r.kind===$('kind').value);$('sample').innerHTML=subset.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');draw()}
function draw(){const r=subset[Number($('sample').value)||0];if(!r)return;const arm=$('arm').value;$('input').src=r.input;$('name').textContent=r.source+' · '+r.id;const branches={base:$('baseMode').value,raw:arm+'_raw',old:arm+'_old_transfer',balanced:arm+'_balanced',thin_safe:arm+'_'+$('safeMode').value};$('thin_safe_title').textContent=$('safeMode').value==='confidence'?'仅提高置信阈值':'新筛选·保细线';$('base_title').textContent=$('baseMode').value==='base_raw'?'原检测器·未筛选':'原检测器＋旧筛选';for(const [branch,mode] of Object.entries(branches)){const o=r.outputs[mode],s=o.scores;const reference=r.outputs[branch==='base'?'base_raw':arm+'_raw'].scores;$(branch).src=$('rawMask').checked?o.mask:r.input;$(branch+'_overlay').src=o.overlay;$(branch+'_overlay').style.opacity=$('rawMask').checked?'0':String(Number($('opacity').value)/100);$(branch+'_metric').textContent='选中面积 '+pct(s.coverage)+(s.f1===undefined?' · 无像素真值':' · F1 '+s.f1.toFixed(3)+' / 召回 '+pct(s.recall)+' / 已检出真值保留 '+pct(s.tp/Math.max(reference.tp,1)))+(s.line_count?' · 整线 '+s.lines_90pct+'/'+s.line_count:'')}$('truthWrap').hidden=!r.truth;if(r.truth)$('truth').src=r.truth}
$('kind').onchange=fill;for(const id of ['sample','arm','baseMode','safeMode','rawMask'])$(id).onchange=draw;$('opacity').oninput=draw;for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('sample').value=(Number($('sample').value)+d+subset.length)%subset.length;draw()};fill();</script></html>'''
    for key,value in [('__BAL__',str(stats['thresholds']['balanced'])),('__SAFE__',str(stats['thresholds']['thin_safe'])),('__CONF__',str(stats['thresholds']['confidence'])),('__PANELS__',panels),('__TABLE__',''.join(table)),('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))]:doc=doc.replace(key,value)
    (OUT/'index.html').write_text(doc,encoding='utf-8')


def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    assert (OUT/'audit.json').is_file()
    server=ThreadingHTTPServer(('127.0.0.1',8888),partial(SimpleHTTPRequestHandler,directory=str(OUT)))
    print('Review at http://127.0.0.1:8888/index.html',flush=True);server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('report','progress','preview','serve'))
    action=parser.parse_args().action;globals()[action]()
