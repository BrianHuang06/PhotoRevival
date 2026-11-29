"""Reconstruct hard-negative weights, calibration decisions and saved masks."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import time
import joblib
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits
import paired_hard_negative as exp

OUT = exp.OUT
LABELS = {'baseline':'普通训练','single_hard':'单图难例训练','paired_hard':'配对难例训练'}
GROUP_NAMES = {'development/new_lines':'主开发集 · 连续划痕','development/texture':'主开发集 · 纹理磨损',
               'development/synthetic':'历史合成划痕','development/texture_control':'纹理来源原图对照',
               'development/source_control':'划痕来源原图对照','development/real':'历史真实照片',
               'followup_development/new_lines':'最近复验 · 连续划痕','followup_development/texture':'最近复验 · 纹理磨损',
               'followup_development/real':'最近复验 · 真实照片'}


def group_rows(records):
    result = {}
    for cohort in ('development','followup_development'):
        rr = [r for r in records if r['cohort'] == cohort]
        for kind in ('new_lines','texture','synthetic','texture_control','source_control','real'):
            part = [r for r in rr if r['kind'] == kind]
            if part: result[cohort+'/'+kind] = part
        for polarity in ('bright','dark'):
            part = [r for r in rr if r['kind']=='new_lines' and r['width_class']=='thin' and r['polarity']==polarity]
            if part: result[cohort+'/thin_'+polarity] = part
    return result


def aggregate(rows, mode):
    values = [r['outputs'][mode]['scores'] for r in rows]
    out = dict(images=len(rows),sources=len({r['source_id'] for r in rows}),mean_candidate_coverage=float(np.mean([r['coverage'] for r in values])))
    if values and 'tp' in values[0]:
        tp,fp,fn = [sum(r[k] for r in values) for k in ('tp','fp','fn')]
        out.update(exp.context.parent.previous.totals(tp,fp,tp+fn))
        out['noninjected_candidate_pixels'] = fp
    if values and 'line_count' in values[0]:
        out.update(line_count=sum(r['line_count'] for r in values),lines_90pct=sum(r['lines_90pct'] for r in values),
                   connected_lines_90pct=sum(r['connected_lines_90pct'] for r in values))
    return out


def paired(rows, mode):
    by_source = {}
    for source in sorted({r['source_id'] for r in rows}):
        rr=[r for r in rows if r['source_id']==source]
        a,b=aggregate(rr,mode),aggregate(rr,'baseline_safe')
        by_source[source]=dict(tp_delta=a['tp']-b['tp'],outside_delta=a['fp']-b['fp'],f1_delta=a['f1']-b['f1'],
                               baseline_tp=b['tp'],baseline_outside=b['fp'],truth=b['tp']+b['fn'])
    vv=list(by_source.values());rng=np.random.default_rng(exp.SEED)
    draws=rng.integers(0,len(vv),(2000,len(vv)))
    diffs=np.array([r['outside_delta'] for r in vv]);base=np.array([r['baseline_outside'] for r in vv])
    reduction=-diffs[draws].sum(axis=1)/np.maximum(base[draws].sum(axis=1),1)
    td=np.array([r['tp_delta'] for r in vv]);bt=np.array([r['baseline_tp'] for r in vv])
    retention=1+td[draws].sum(axis=1)/np.maximum(bt[draws].sum(axis=1),1)
    return dict(sources=len(vv),outside_improved=sum(r['outside_delta']<0 for r in vv),outside_worsened=sum(r['outside_delta']>0 for r in vv),
                outside_unchanged=sum(r['outside_delta']==0 for r in vv),outside_reduction_bootstrap95=np.quantile(reduction,[.025,.975]).tolist(),
                detected_tp_retention_bootstrap95=np.quantile(retention,[.025,.975]).tolist(),per_source=by_source,
                caveat='Exploratory paired bootstrap by photo source, 2000 draws; not independent real-world confirmation.')


def audit_training(p,s):
    rows=p['feature_records']; arrays={r['id']:exp.load_npz(r['file']['path']) for r in rows}
    jobs={j['id']:j for j in p['jobs']};tr=[r for r in rows if r['split']=='train'];cal=[r for r in rows if r['split']=='calibration']
    controls={r['source_id']:r for r in tr if r['kind']=='control'}
    oof=exp.load_npz(s['oof_scores']['path']);teachers=exp.read(OUT/'teachers.json')
    assert len(teachers)==4 and set(oof)=={r['id'] for r in tr}
    for t in teachers:
        assert not set(t['train_sources'])&set(t['held_sources'])
        assert len(t['train_sources'])==48 and len(t['held_sources'])==16
        assert exp.sha(t['model']['path'])==t['model']['sha256']
        model=joblib.load(t['model']['path'])
        for r in tr:
            if p['folds'][r['source_id']]==t['fold']:
                assert r['source_id'] in t['held_sources']
                np.testing.assert_array_equal(exp.probabilities(model,arrays[r['id']]['x']),oof[r['id']])
    weight_records={r['id']:r for r in exp.read(OUT/'weight_records.json')}
    factors={a:{} for a in exp.ARMS[1:]}
    per_image=[]
    for r in tr:
        d=arrays[r['id']];c=controls[r['source_id']];cd=arrays[c['id']]
        score_map=np.zeros(cd['labels'].shape,np.float32)
        for label,score in enumerate(oof[c['id']],1): score_map[cd['labels']==label]=score
        score_map=cv2.dilate(score_map,np.ones((5,5),np.uint8))
        _,truth,ignore,_=exp.context.parent.load_job(jobs[r['id']])
        summed=np.bincount(d['labels'][~truth&~ignore],weights=score_map[~truth&~ignore],minlength=len(d['x'])+1)[1:]
        pair=summed/np.maximum(d['fp'],1)
        file=weight_records[r['id']]['file'];assert exp.sha(file['path'])==file['sha256'];saved=exp.load_npz(file['path'])
        np.testing.assert_array_equal(pair,saved['pair_score'])
        np.testing.assert_array_equal(1+4*oof[r['id']],saved['single'])
        np.testing.assert_array_equal(1+4*pair,saved['paired'])
        factors['single_hard'][r['id']]=saved['single'];factors['paired_hard'][r['id']]=saved['paired']
        _,y,w0=exp.dataset([r],arrays)
        for arm in exp.ARMS[1:]:
            _,_,w=exp.dataset([r],arrays,factors[arm])
            np.testing.assert_array_equal(w[y==1],w0[y==1])
            np.testing.assert_allclose(w[y==0].sum(),w0[y==0].sum(),rtol=1e-12)
        per_image.append(dict(id=r['id'],candidate_regions=len(d['x']),paired_regions=int(np.count_nonzero((pair>0)&(d['fp']>0)))))
    for arm in exp.ARMS:
        a=s['arms'][arm];assert exp.sha(a['model']['path'])==a['model']['sha256'];model=joblib.load(a['model']['path'])
        saved=exp.load_npz(a['scores']['path'])
        for r in cal:
            scores=exp.probabilities(model,arrays[r['id']]['x'])
            np.testing.assert_array_equal(scores,saved[r['id']]);arrays[r['id']]['scores']=scores
        curves=exp.context.curves_for(cal,arrays,False);assert curves==a['curves']
        assert a['safe']==max(t for t in exp.context.GATES if exp.context.parent.feasible(curves[str(t)],curves['0.0']))
        assert a['f1']==max(exp.context.GATES,key=lambda t:(curves[str(t)]['all']['f1'],-t))
    return dict(oof_images_verified=len(oof),training_weight_maps_verified=len(per_image),negative_weight_totals_preserved_per_image=True,
                positive_weights_unchanged=True,calibration_images_verified=len(cal),pair_weight_region_counts=per_image)


def overlay(rgb,mask):
    result=rgb.copy()
    result[mask]=np.rint(.5*result[mask]+.5*np.array([255,35,65])).astype(np.uint8)
    return Image.fromarray(result)


def comparison(row,record):
    rgb=exp.image(row['files']['input']['path'],'RGB')
    canvas=Image.new('RGB',(1440,880),'#f6f5f1');draw=ImageDraw.Draw(canvas)
    panels=[Image.fromarray(rgb)]
    for arm in exp.ARMS: panels.append(overlay(rgb,exp.image(OUT/record['outputs'][arm+'_safe']['mask_path'])>0))
    for i,panel in enumerate(panels):
        thumb=ImageOps.contain(panel,(352,750));canvas.paste(thumb,(i*360+(360-thumb.width)//2,45))
        draw.text((i*360+8,10),['Input','Baseline safe','Single hard safe','Paired hard safe'][i],fill='black')
    draw.text((10,815),row['sample_id']+' | Red: kept automatic candidates. No manual masks.',fill='black')
    draw.text((10,840),'Development diagnostic only. Original photos may already contain damage.',fill='black')
    path=OUT/'comparisons'/f'{row["sample_id"]}.jpg';canvas.save(path,quality=93)


def render(summary,payload):
    table=[]
    for group in ('development/new_lines','development/texture','followup_development/new_lines','followup_development/texture'):
        for arm in exp.ARMS:
            v=summary['groups'][group][arm+'_safe']
            table.append(f'<tr><td>{GROUP_NAMES[group]}</td><td>{LABELS[arm]}</td><td>{v["f1"]:.3f}</td><td>{v["recall"]:.1%}</td><td>{v["fp"]:,}</td><td>{v.get("lines_90pct","—")}</td></tr>')
    status='达到预设检测门槛，仍需单独修复验证' if summary['downstream_gate']['passed'] else '未达到预设检测门槛，暂不进入修复实验'
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>配对难例训练对照</title>
<style>body{margin:0;background:#f5f4ee;color:#222;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto;padding:26px}h1{font-size:28px;margin:0 0 10px}.notice{padding:16px 20px;background:#fff4d9;border-left:5px solid #ad7328;border-radius:8px}.toolbar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;padding:20px 0}select,button{font:inherit;padding:8px;border:1px solid #aaa;border-radius:6px;background:white}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.panel{background:white;padding:10px;border-radius:10px;min-width:0}.photo{position:relative;display:block}.photo img{display:block;width:100%;height:auto}.photo .layer{position:absolute;top:0;left:0;opacity:.5;pointer-events:none}.metric{font-size:13px;min-height:66px}.title{font-weight:650;padding-bottom:8px}table{width:100%;border-collapse:collapse;background:white;font-size:14px;margin-top:18px}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:left}.scroll{overflow:auto}.note{color:#555}a{color:#17616b}@media(max-width:850px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style>
<main><h1>正常结构误检：配对难例训练对照</h1><div class="notice"><b>STATUS</b><br>固定检测器、71 个图像特征和分类器，只改变训练难例权重。217 张已查看过的开发输入；真实照片无像素真值。掩码与推理全部自动。</div>
<p class="note">红色：自动保留的候选。绿色：已知新增破损（仅合成图）。真值外候选不等同于正常结构误检，原图可能已有旧损伤。没有运行本轮 SDXL 修复。</p>
<div class="toolbar"><label>图片组 <select id="group"></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>筛选标准 <select id="gate"><option value="safe">保细线</option><option value="f1">F1 优先</option></select></label><label>叠加强度 <input type="range" id="opacity" min="0" max="100" value="50"></label><label><input type="checkbox" id="truth">显示新增破损真值</label></div>
<p id="sampleInfo"></p><p><a id="cleanLink" target="_blank">打开合成前原图</a></p><div class="grid">
<div class="panel"><div class="title">输入原图</div><a class="photo" id="link_input" target="_blank"><img id="img_input"><img class="layer" id="layer_input"></a><p class="metric" id="metric_input"></p></div>
PANELS
</div><div class="scroll"><table><thead><tr><th>评价组</th><th>保细线方案</th><th>注入 F1</th><th>注入召回</th><th>真值外候选像素</th><th>覆盖≥90%划痕条数</th></tr></thead><tbody>TABLE</tbody></table></div>
<p class="note">同一原图的退化版本按来源分组；评价没有参与阈值选择。三组每张训练图的正、负样本总权重相同。配对原图仅用于训练权重与合成评分，推理只读取输入图的自动检测特征。</p>
<p><a href="findings.md">实验结论</a> · <a href="summary.json">完整统计</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">核验记录</a> · <a href="observations.json">逐图观察</a></p>
<script>const data=PAYLOAD;const $=id=>document.getElementById(id);const arms=['baseline','single_hard','paired_hard'];const groupNames=GROUP_NAMES_JSON;
const groups=[...new Set(data.map(r=>r.group))];$('group').innerHTML=groups.map(g=>`<option value="${g}">${groupNames[g]||g}</option>`).join('');$('group').value='followup_development/real';
function subset(){return data.filter(r=>r.group===$('group').value)}
function draw(){const rows=subset();const r=rows[Number($('sample').value)||0];if(!r)return;const gate=$('gate').value;const alpha=Number($('opacity').value)/100;
$('sampleInfo').textContent=r.id+' · '+(r.truth?'可评价已知新增破损':'无新增破损像素真值');$('cleanLink').hidden=!r.clean;$('cleanLink').href=r.clean||'';$('img_input').src=r.input;$('link_input').href=r.input;$('layer_input').src=r.truthOverlay||'';$('layer_input').hidden=!r.truthOverlay||!$('truth').checked;$('layer_input').style.opacity=alpha;$('metric_input').textContent=r.truth?'绿色仅表示实际合成的新增破损，可打开原始目标图核对。':'候选面积变化仅作诊断，不能代替真实误检率。';
for(const arm of arms){const o=r.outputs[arm+'_'+gate];$('img_'+arm).src=r.input;$('layer_'+arm).src=o.overlay;$('layer_'+arm).style.opacity=alpha;$('link_'+arm).href=o.mask;const v=o.scores;$('metric_'+arm).textContent=('tp'in v?`注入召回 ${(100*v.recall).toFixed(2)}% · 真值外候选 ${v.fp} 像素`:`候选面积 ${(100*v.coverage).toFixed(3)}% · 无真实像素真值`)+(v.line_count?` · ≥90%覆盖 ${v.lines_90pct}/${v.line_count} 条`:'');}}
function fill(){const rows=subset();$('sample').innerHTML=rows.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');$('sample').value='0';draw()}
$('group').onchange=fill;$('sample').onchange=draw;$('gate').onchange=draw;$('opacity').oninput=draw;$('truth').onchange=draw;$('prev').onclick=()=>{const n=subset().length;$('sample').value=String((Number($('sample').value)+n-1)%n);draw()};$('next').onclick=()=>{const n=subset().length;$('sample').value=String((Number($('sample').value)+1)%n);draw()};fill();
</script></main></html>'''
    panels=''.join(f'<div class="panel"><div class="title">{LABELS[a]}</div><a class="photo" id="link_{a}" target="_blank"><img id="img_{a}"><img class="layer" id="layer_{a}"></a><p class="metric" id="metric_{a}"></p></div>' for a in exp.ARMS)
    html=html.replace('STATUS',status).replace('PANELS',panels).replace('TABLE',''.join(table)).replace('GROUP_NAMES_JSON',json.dumps(GROUP_NAMES,ensure_ascii=False)).replace('PAYLOAD',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (OUT/'index.html').write_text(html,encoding='utf-8')


def report():
    start=time.perf_counter();p=exp.read(OUT/'protocol.json');exp.verify(p)
    assert exp.read(OUT/'status.json')['status']=='complete'
    s=exp.read(OUT/'selection.json');assert exp.sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip()
    training_audit=audit_training(p,s)
    models={a:joblib.load(s['arms'][a]['model']['path']) for a in exp.ARMS}
    records=exp.read(OUT/'records.json');assert len(records)==len(p['evaluation'])==217
    for d in ('overlays','comparisons'):(OUT/d).mkdir(exist_ok=True)
    payload=[];count=0;reproduced=0
    for row,record in zip(p['evaluation'],records):
        sid=row['sample_id'];assert sid==record['sample_id'];x,labels=exp.features_for(row);raw=labels>0
        f=record['region_scores'];assert exp.sha(f['path'])==f['sha256'];saved=exp.load_npz(f['path'])
        for a in exp.ARMS:np.testing.assert_array_equal(exp.probabilities(models[a],x),saved[a])
        outputs={}
        for mode in exp.MODES:
            o=record['outputs'][mode];assert exp.sha(OUT/o['mask_path'])==o['mask_sha256'];mask=exp.image(OUT/o['mask_path'])>0
            expected=raw
            if mode!='raw':
                arm,gate=mode.rsplit('_',1);expected=np.r_[False,saved[arm]>=s['arms'][arm][gate]][labels]
            np.testing.assert_array_equal(mask,expected);assert not np.any(mask&~raw)
            assert exp.context.score(mask,row,raw)==o['scores']
            if mode.startswith('baseline_'):
                g=mode.split('_')[-1]
                if g in row['reference_masks']:
                    np.testing.assert_array_equal(mask,exp.image(row['reference_masks'][g]['path'])>0);reproduced+=1
            rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[255,35,65,255]
            overlay_path=f'overlays/{sid}_{mode}.png';Image.fromarray(rgba).save(OUT/overlay_path)
            outputs[mode]=dict(mask=Path(o['mask_path']).as_posix(),overlay=overlay_path,scores=o['scores']);count+=1
        truth_overlay=None
        if 'truth' in row['files']:
            truth=exp.image(row['files']['truth']['path'])>0
            rgba=np.zeros((*truth.shape,4),np.uint8);rgba[truth]=[0,210,110,255]
            truth_overlay=f'overlays/{sid}_truth.png';Image.fromarray(rgba).save(OUT/truth_overlay)
        payload.append(dict(id=sid,group=row['cohort']+'/'+row['kind'],input=f'inputs/{sid}.png',
                            truth=bool(truth_overlay),truthOverlay=truth_overlay,
                            clean=f'inputs/{sid}_clean.png' if 'clean' in row['files'] else None,outputs=outputs))
        if row['kind']=='real' or row['cohort']=='followup_development':comparison(row,record)
    groups=group_rows(records)
    summary=dict(groups={g:{m:aggregate(rr,m) for m in exp.MODES} for g,rr in groups.items()},
                 thresholds={a:{k:s['arms'][a][k] for k in ('safe','f1')} for a in exp.ARMS},
                 paired={g:{a:paired(rr,a+'_safe') for a in exp.ARMS[1:]} for g,rr in groups.items() if 'tp' in rr[0]['outputs']['raw']['scores']},
                 training_runtime=exp.read(OUT/'training_runtime.json'),evaluation_runtime=exp.read(OUT/'evaluation_runtime.json'))
    checks={}
    for group in ('development/new_lines','development/texture'):
        a=summary['groups'][group]['paired_hard_safe'];b=summary['groups'][group]['baseline_safe']
        checks[group]=dict(outside_reduction=1-a['fp']/max(b['fp'],1),detected_tp_retention=a['tp']/max(b['tp'],1))
        checks[group]['passed']=checks[group]['outside_reduction']>=.05 and checks[group]['detected_tp_retention']>=.99
    for polarity in ('bright','dark'):
        group='development/thin_'+polarity;a=summary['groups'][group]['paired_hard_safe'];b=summary['groups'][group]['baseline_safe']
        checks[group]=dict(detected_tp_retention=a['tp']/max(b['tp'],1),lines_90pct=a['lines_90pct'],baseline_lines_90pct=b['lines_90pct'])
        checks[group]['passed']=checks[group]['detected_tp_retention']>=.99 and a['lines_90pct']>=b['lines_90pct']
    summary['downstream_gate']=dict(passed=all(c['passed'] for c in checks.values()),checks=checks,selected_after_evaluation=False,
                                    predeclared_primary='paired_hard_safe',restoration_run=False)
    exp.write(OUT/'summary.json',summary);render(summary,payload)
    if not (OUT/'observations.json').exists():exp.write(OUT/'observations.json',dict(status='pending_visual_review',notes={}))
    lines=['# 配对难例训练对照','',f'217 个开发输入，{count} 份自动掩码。固定混合 A 检测器、71 个特征和分类器，只改变负样本权重分配。',
           '', '所有评价图都曾被查看，不是独立盲测；没有使用原 test。原目标可能已有损伤，真值外候选不是严格正常结构误检。',
           '', '## 保细线结果', '', '| 组 | 方案 | 注入 F1 | 注入召回 | 真值外候选像素 | ≥90% 覆盖条数 |','|---|---|---:|---:|---:|---:|']
    for group in ('development/new_lines','development/texture','followup_development/new_lines','followup_development/texture'):
        for a in exp.ARMS:
            v=summary['groups'][group][a+'_safe'];lines.append(f'| {group} | {LABELS[a]} | {v["f1"]:.4f} | {v["recall"]:.2%} | {v["fp"]} | {v.get("lines_90pct","—")} |')
    lines+=['','## 预先规定的修复验证门槛','',json.dumps(summary['downstream_gate'],ensure_ascii=False,indent=2),
            '', '## 方法与限制','',
            '- 原图与合成图只用于训练标签、训练权重及评价；推理不读取参考图、真值或人工区域。',
            '- 64 个训练来源按来源交叉分成四折，教师只训练其余 48 个来源；16 个校准来源只用于固定阈值。',
            '- 三个最终模型使用相同数据、模型容量、随机种子；每张图的正样本权重完全相同，负样本总权重也相同。',
            '- 单图难例按教师在退化图上的分数加权；配对难例按教师在原图候选上的分数投影，只加权新增破损之外的像素。',
            '- 基线训练和阈值精确复现上一轮上下文方案；共享缓存表示本轮未重复运行检测网络。',
            '- 合成指标针对新增破损；原有划痕、霉斑也可能落在保留原图的负标签里。本轮没有将这些标签升级成人工金标准。',
            '- 主要开发纹理文件与训练隔离；最近 8 张合成图的纹理可能复用，另列为 followup_development。',
            '- 仅一套最终训练随机种子。四折教师用于避免训练来源自评分，不是四次独立复验。',
            '- 此实验改变二次判断的训练权重，没有训练 SDXL LoRA、增加图像分类网络或改变生产默认。',
            '', '逐图观察见 observations.json。检测门槛通过也不等于已经证明修复收益。']
    (OUT/'findings.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    size=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file() and f.parent.name!='inputs')
    audit=dict(status='passed',**training_audit,images=217,masks_verified=count,historical_baseline_masks_exact=reproduced,
               saved_scores_masks_metrics_recomputed=True,all_masks_subset_raw=True,manual_masks_used=False,gpu_used=False,
               protocol_sha256=exp.sha(OUT/'protocol.json'),selection_sha256=exp.sha(OUT/'selection.json'),
               records_sha256=exp.sha(OUT/'records.json'),summary_sha256=exp.sha(OUT/'summary.json'),index_sha256=exp.sha(OUT/'index.html'),
               report_script_sha256=exp.sha(__file__),seconds=time.perf_counter()-start,new_bytes_excluding_linked_inputs=size,
               visual_review_status='See observations.json; programmatic checks do not establish visual quality.')
    exp.write(OUT/'audit.json',audit)
    print(json.dumps(dict(audit='passed',masks=count,reproduced_baselines=reproduced,thresholds=summary['thresholds'],downstream_gate=summary['downstream_gate'],new_MiB=size/2**20),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4): report()
