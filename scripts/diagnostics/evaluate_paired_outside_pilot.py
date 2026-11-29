"""Streaming fixed-endpoint evaluation and verification for the paired pilot."""
from __future__ import annotations
import argparse
import html
import io
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.training import pilot_paired_outside_consistency as train
from scripts.diagnostics import evaluate_cross_renderer_development as base

OUT=train.OUT
ARMS=('control','paired')
MODES=('selected','common077')
read,write,sha=train.read,train.write,train.sha


def save_bytes(name,data):
    path=OUT/name; assert not path.exists(); train.disk_check(len(data))
    path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(data)


def save_npz(name,**arrays):
    s=io.BytesIO(); np.savez_compressed(s,**arrays); save_bytes(name,s.getvalue())


def cases(p):
    r0=[dict(id='r0__'+r['id'],r0_id=r['id'],source_id=r['source_id'],dataset='r0_controls' if r['control'] else 'r0',group=r['group']) for r in p['evaluation']]
    return sorted(r0,key=lambda c:(c['dataset']!='r0_controls',c['id']))+read(p['cross_cases'])


def inputs(c,p):
    source=p['sources'][c['source_id']]; clean=base.image(source['clean_path']); native=base.image(source['ignore_path'],'L')>0
    assert not native.any()
    original={r['id']:r for r in p['evaluation']}
    if c['dataset'].startswith('r0'):
        row=original[c['r0_id']]; x=base.image(row['files']['input']['path'])
        truth=base.image(row['files']['truth']['path'],'L')>0; invisible=base.image(row['files']['ignore']['path'],'L')>0
    else:
        x,truth,invisible,instances,_=base.generate(c,clean,original)
        assert (base.digest(x),base.digest(truth),base.digest(invisible))==(c['image_digest'],c['truth_digest'],c['invisible_digest'])
        if instances is not None: assert base.digest(instances)==c['instance_digest']
    regions=base.validate_input(x,clean,truth,invisible,native)
    return x,clean,truth,invisible,regions


def measure(x,clean,mask,truth,invisible,regions):
    repaired=base.repair(x,mask)
    value=dict(counts=base.counts(mask,truth,invisible),selected_pixels=int(mask.sum()),mask_digest=base.digest(mask),
        repair_digest=base.digest(repaired),repair=base.regional(base.error_map(repaired,clean),regions))
    return value,repaired


def board(c,x,clean,truth,masks,repairs):
    panels=[('合成前底图',clean),('输入',x),('绿：可见注入真值',base.overlay(x,truth,(20,225,90))),
        ('同预算多绘制预测',base.overlay(x,masks['control_selected'],(245,65,55))),
        ('成对约束预测',base.overlay(x,masks['paired_selected'],(245,65,55))),
        ('同预算多绘制 → Telea',repairs['control']),('成对约束 → Telea',repairs['paired']),
        ('黄：减少 / 蓝：新增选区',base.overlay(base.overlay(x,masks['control_selected'] & ~masks['paired_selected'],(240,200,30)),
            masks['paired_selected'] & ~masks['control_selected'],(30,130,255)))]
    canvas=Image.new('RGB',(2048,1088),(24,29,28)); draw=ImageDraw.Draw(canvas); font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    for i,(label,data) in enumerate(panels):
        left,top=i%4*512,i//4*544; draw.text((left+7,top+6),label,font=font,fill='white'); canvas.paste(Image.fromarray(data),(left,top+32))
    stream=io.BytesIO(); canvas.save(stream,format='PNG'); save_bytes('examples/'+c['id']+'.png',stream.getvalue())


def evaluate():
    import torch
    p=train.frozen(); train.old.configure()
    assert not (OUT/'evaluation_spec.json').exists()
    for f,h in read(OUT/'reference_manifest.json').items(): assert sha(f)==h,f
    choices=read(OUT/'frozen_selections.json'); items=cases(p); sid=sorted(p['sources'])[0]
    examples=[f'{ds}__{sid}_{g}' for ds in ('r0','r1_matched') for g in ('faint_bright','faint_dark')]
    examples += [f'r2_withheld__{sid}_w1_d6_bright', f'r2_withheld__{sid}_w2_d24_dark']
    write('evaluation_spec.json',dict(created_utc=base.now(),script_sha256=sha(__file__),selections_sha256=sha(OUT/'frozen_selections.json'),
        cases=[c['id'] for c in items],examples=examples,fp32=True,score_cache=False,models=list(ARMS),modes=list(MODES),
        note='Main guards follow frozen training plan; common077 descriptive only. No 54-source evaluation.'))
    models={}
    for arm in ARMS:
        f=OUT/arm/'endpoint.pt'; assert sha(f)==choices[arm]['checkpoint_sha256']
        models[arm]=train.old.base.previous.load_model(f).eval().requires_grad_(False)
    records=[]; base_masks={}; r0_records={a:{r['id']:r for r in read(OUT/a/'development_records.json')} for a in ARMS}
    with torch.inference_mode():
        for index,c in enumerate(items,1):
            x,clean,y,ig,regions=inputs(c,p); masks={}; values={}; repairs={}
            for arm in ARMS:
                score=models[arm](train.models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
                assert score.dtype==np.float32 and np.isfinite(score).all()
                values[arm]={}
                for mode in MODES:
                    threshold=choices[arm]['threshold'] if mode=='selected' else .77
                    mask=score>=threshold; masks[arm+'_'+mode]=mask
                    value,repaired=measure(x,clean,mask,y,ig,regions)
                    if c['dataset']=='r0_controls': base_masks[(arm,mode,c['source_id'])]=mask.copy()
                    else:
                        value['new_outside_vs_base']=int((mask & ~base_masks[(arm,mode,c['source_id'])] & regions['outside']).sum())
                    values[arm][mode]=value
                    if mode=='selected':
                        repairs[arm]=repaired
                        if c['dataset'].startswith('r0'):
                            ref=r0_records[arm][c['r0_id']]; key=str(threshold)
                            assert (value['selected_pixels']==ref['selected'][key]) if c['dataset']=='r0_controls' else (value['counts']==ref['curve'][key])
            save_npz('masks/'+c['id']+'.npz',truth=y,invisible=ig,**masks)
            records.append(dict(case=c,image_digest=base.digest(x),truth_digest=base.digest(y),invisible_digest=base.digest(ig),
                input_repair=base.regional(base.error_map(x,clean),regions),variants=values,mask_file_sha256=sha(OUT/'masks'/(c['id']+'.npz'))))
            if c['id'] in examples: board(c,x,clean,y,masks,repairs)
            if index%60==0: print('EVALUATED',index,'/',len(items),flush=True)
    assert len(records)==444
    write('records.json',records)
    print('EVALUATION COMPLETE',len(records),flush=True)


def aggregate(rows,arm,mode):
    cells=[r['variants'][arm][mode] for r in rows]
    totals={k:sum(c['counts'][k] for c in cells) for k in ('tp','fp','fn','tn')}
    recalls=[]
    for sid in sorted({r['case']['source_id'] for r in rows}):
        local=[r['variants'][arm][mode]['counts'] for r in rows if r['case']['source_id']==sid]
        tp,fn=sum(r['tp'] for r in local),sum(r['fn'] for r in local)
        if tp+fn: recalls.append(tp/(tp+fn))
    repair={}
    for k in cells[0]['repair']:
        vals=[c['repair'][k] for c in cells if c['repair'][k] is not None]
        repair[k]=float(np.mean(vals)) if vals else None
    return dict(case_count=len(rows),counts=totals,source_macro_recall=float(np.mean(recalls)) if recalls else None,
        pixel_precision=totals['tp']/(totals['tp']+totals['fp']) if totals['tp']+totals['fp'] else None,repair=repair,
        worse_than_input_cases=sum(c['repair']['whole_mse']>r['input_repair']['whole_mse']+1e-12 for r,c in zip(rows,cells)),
        new_outside_vs_base=sum(c.get('new_outside_vs_base',0) for c in cells))


def summarize():
    records=read(OUT/'records.json'); plan=read(OUT/'plan.json'); choices=read(OUT/'frozen_selections.json')
    analysis={}
    for ds in ('r0','r1_matched','r2_withheld','r0_controls'):
        rows=[r for r in records if r['case']['dataset']==ds]
        analysis[ds]={mode:{a:aggregate(rows,a,mode) for a in ARMS} for mode in MODES}
        analysis[ds]['input_whole_mse']=float(np.mean([r['input_repair']['whole_mse'] for r in rows]))
        analysis[ds]['groups']={g:{a:aggregate([r for r in rows if r['case']['group']==g],a,'selected') for a in ARMS}
            for g in sorted({r['case']['group'] for r in rows})}
        analysis[ds]['families']={g:{a:aggregate([r for r in rows if r['case']['group'].startswith(g+'_')],a,'selected') for a in ARMS}
            for g in ('faint','short','thick') if any(r['case']['group'].startswith(g+'_') for r in rows)}
    faint=[r for r in records if r['case']['dataset'] in ('r0','r1_matched') and r['case']['group'].startswith('faint_')]
    primary={a:aggregate(faint,a,'selected') for a in ARMS}
    effect=primary['control']['repair']['whole_mse']-primary['paired']['repair']['whole_mse']
    per_source={}
    for sid in sorted({r['case']['source_id'] for r in faint}):
        local=[r for r in faint if r['case']['source_id']==sid]
        per_source[sid]={a:aggregate(local,a,'selected')['repair']['whole_mse'] for a in ARMS}
    improving=sum(v['paired']<v['control'] for v in per_source.values())
    checks=[]
    def guard(name,scope,c,v,tolerance,direction='increase',relative=False):
        change=(v-c)/c if relative else v-c
        regression=change if direction=='increase' else -change
        checks.append(dict(name=name,scope=scope,control=c,paired=v,regression=regression,max_regression=tolerance,passed=regression<=tolerance+1e-12))
    for ds in ('r0','r1_matched','r2_withheld'):
        c,v=[analysis[ds]['selected'][a] for a in ARMS]
        guard('injection_precision',ds,c['pixel_precision'],v['pixel_precision'],.005,'decrease')
        guard('injection_recall',ds,c['source_macro_recall'],v['source_macro_recall'],.005,'decrease')
        guard('whole_repair_mse',ds,c['repair']['whole_mse'],v['repair']['whole_mse'],.01,relative=True)
        guard('uninjected_change_mse',ds,c['repair']['outside_mse'],v['repair']['outside_mse'],.01,relative=True)
        for g,arms in analysis[ds]['families'].items():
            guard('subgroup_recall',ds+'/'+g,arms['control']['source_macro_recall'],arms['paired']['source_macro_recall'],.01,'decrease')
            if g=='faint': guard('faint_dataset_mse',ds,arms['control']['repair']['whole_mse'],arms['paired']['repair']['whole_mse'],0.)
    c,v=[analysis['r0_controls']['selected'][a]['repair']['whole_mse'] for a in ARMS]
    guard('control_change_mse','r0_controls',c,v,.0001)
    # Check hardcoded evaluation guards against the preregistration.
    for check in checks: assert check['max_regression']==plan['guardrails'][check['name']]['max_regression']
    primary_pass=effect>=plan['primary']['minimum_effect']; guards_pass=all(c['passed'] for c in checks)
    coverage_pass=improving>=plan['coverage']['primary_improving_sources_min']; feasible=all(v['eligible'] for v in choices.values())
    decision=dict(status='pass' if primary_pass and guards_pass and coverage_pass and feasible else 'fail',primary=primary,
        primary_improvement_mse=effect,primary_improvement_percent=100*effect/primary['control']['repair']['whole_mse'],
        minimum_effect=plan['primary']['minimum_effect'],primary_pass=primary_pass,source_improvements=improving,
        source_total=len(per_source),coverage_pass=coverage_pass,per_source=per_source,guardrails=checks,
        guardrails_pass=guards_pass,thresholds_feasible=feasible,training_orders=1,product_default_changed=False,
        historical54_evaluated=False,decision_rule='Primary + all guards + >=8/12 source directions + feasible thresholds; fixed before training.',
        next_step='Prepare two additional matched seeds only after review of this pilot.' if primary_pass and guards_pass and coverage_pass and feasible else
            'Retain partial gains, stop this fixed loss recipe; no automatic coefficient/threshold/seed sweep. Inspect failure modes before proposing a different mechanism.')
    write('analysis.json',analysis); write('decision.json',decision)
    print('DECISION',decision['status'],'primary delta',effect,'sources',improving,'failed guards',[(c['name'],c['scope']) for c in checks if not c['passed']],flush=True)


def verify():
    p=train.frozen(); spec=read(OUT/'evaluation_spec.json'); assert sha(__file__)==spec['script_sha256']
    assert sha(OUT/'frozen_selections.json')==spec['selections_sha256']
    records=read(OUT/'records.json'); assert [r['case']['id'] for r in records]==spec['cases']
    replayed=0
    for i,r in enumerate(records,1):
        c=r['case']; x,clean,y,ig,regions=inputs(c,p)
        assert base.digest(x)==r['image_digest']; f=OUT/'masks'/(c['id']+'.npz'); assert sha(f)==r['mask_file_sha256']
        with np.load(f) as z:
            assert np.array_equal(z['truth'],y) and np.array_equal(z['invisible'],ig)
            for a in ARMS:
                for mode in MODES:
                    value,_=measure(x,clean,z[a+'_'+mode],y,ig,regions)
                    for k,v in value.items(): assert v==r['variants'][a][mode][k],(c['id'],a,mode,k)
                    replayed+=1
        if i%120==0: print('REPLAY',i,flush=True)
    logs={a:read(OUT/a/'training_log.json') for a in ARMS}
    for a in ARMS:
        assert len(logs[a])==2284
        assert sha(OUT/a/'endpoint.pt')==read(OUT/a/'runtime.json')['checkpoint_sha256']
    assert [(r['key'],r['version'],r['cache_sha256']) for r in logs['control']]==[(r['key'],r['version'],r['cache_sha256']) for r in logs['paired']]
    historical=read(train.MATCHED/'matched_s1/training_log.json')
    control_loss_delta=max(abs(a['loss']-b['loss']) for a,b in zip(logs['control'],historical))
    write('verification.json',dict(status='passed',case_count=len(records),repair_replays=replayed,matched_training_order=True,
        updates_each=2284,new_float_score_files=0,historical_control_max_loss_difference=control_loss_delta,
        historical_state_replay=read(OUT/'historical_control_replay.json'),numerical_check=read(OUT/'numerical_check.json'),
        verified_utc=base.now(),output_bytes=train.disk_check(),browser_layout_verified=False))
    print('VERIFIED',replayed,'repairs',flush=True)


def report():
    a=read(OUT/'analysis.json'); d=read(OUT/'decision.json'); v=read(OUT/'verification.json'); s=read(OUT/'frozen_selections.json')
    body=['<h1>支持外成对约束：同预算小试</h1>',
        '<p>固定流程：检测 → 预测掩膜 → Telea（半径3）。同起点、同2284次更新；候选只增加成对约束。未增加真实标注。</p>',
        '<p><strong>'+('通过本轮研究筛选' if d['status']=='pass' else '未通过全部预设保护条件')+'</strong>。细弱整图误差变化：'+f"{d['primary_improvement_percent']:+.2f}% 改善；{d['source_improvements']}/12 来源改善。"+'</p>',
        '<p>仅一个训练顺序、12个反复使用的开发来源，不代表真实照片效果。R2不参与训练和选阈值，但已在此前诊断中看过。未评54来源，未修改产品默认。</p>',
        f"<p>选定阈值：对照 {s['control']['threshold']}，候选 {s['paired']['threshold']}。误差越低越好。</p>"]
    for mode,title in [('selected','按原规则各自选阈值（主要判断）'),('common077','统一阈值0.77（补充诊断）')]:
        body.append('<h2>'+title+'</h2><table><tr><th>任务</th><th>模型</th><th>召回率</th><th>精确率</th><th>整图MSE</th><th>支持外MSE</th></tr>')
        for ds in ('r0','r1_matched','r2_withheld'):
            for arm in ARMS:
                c=a[ds][mode][arm]
                body.append(f"<tr><td>{ds}</td><td>{'对照' if arm=='control' else '成对约束'}</td><td>{c['source_macro_recall']*100:.2f}%</td><td>{c['pixel_precision']*100:.2f}%</td><td>{c['repair']['whole_mse']:.5f}</td><td>{c['repair']['outside_mse']:.5f}</td></tr>")
        body.append('</table>')
    body.append('<h2>预设保护条件</h2><table><tr><th>指标 / 范围</th><th>对照</th><th>候选</th><th>结果</th></tr>')
    for c in d['guardrails']:
        body.append(f"<tr><td>{html.escape(c['name']+' / '+c['scope'])}</td><td>{c['control']:.6f}</td><td>{c['paired']:.6f}</td><td>{'通过' if c['passed'] else '未通过'}</td></tr>")
    body.append('</table><h2>事先固定的示例</h2><p>均为原生像素裁块；可打开图片放大。示例不用于挑选阈值或结论。</p>')
    for ident in read(OUT/'evaluation_spec.json')['examples']:
        body.append(f'<h3>{html.escape(ident)}</h3><a href="examples/{ident}.png"><img src="examples/{ident}.png" alt="{ident}"></a>')
    body.append(f"<h2>核验与文件</h2><p>{v['repair_replays']}次修复重放一致；两组样本顺序与缓存相同。控制分支历史权重完全一致：{v['historical_state_replay']['exact_state_match']}。</p>")
    for path,label in [('plan.json','训练前冻结计划'),('decision.json','完整判定'),('analysis.json','逐组指标'),('verification.json','核验记录')]: body.append(f'<p><a href="{path}">{label}</a></p>')
    doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>支持外成对约束小试</title><style>body{font:16px/1.65 system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#20302c;background:#f5f8f5}h1,h2{line-height:1.3}table{width:100%;border-collapse:collapse;background:white;margin:16px 0}td,th{padding:9px;border:1px solid #ccd8d0;text-align:left}img{width:100%;height:auto}a{color:#126a52}</style>'+''.join(body)+'</html>'
    save_bytes('index.html',doc.encode('utf-8'))
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,path in attrs:
                if k in ('href','src'): assert (OUT/path).is_file(),path
    Links().feed(doc)
    write('report_verification.json',dict(static_links_valid=True,example_images=6,browser_layout_verified=False,output_bytes=train.disk_check()))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['evaluate','summarize','verify','report','all']); args=p.parse_args()
    for name,fn in [('evaluate',evaluate),('summarize',summarize),('verify',verify),('report',report)]:
        if args.stage in (name,'all'): fn()
