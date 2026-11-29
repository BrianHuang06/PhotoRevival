"""Read-only-mask R2 diagnosis: exact renderer axes, shared misses and repair costs."""
from __future__ import annotations
import argparse
from functools import lru_cache
import io
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
from scripts.diagnostics import evaluate_paired_outside_pilot as previous
from scripts.diagnostics.experiment_preflight import check

PARENT=previous.OUT
OUT=ROOT/'artifacts/evaluations/segformer_r2_miss_geometry_20261026'
CAP,RESERVE=30_000_000,10*2**30
read,sha,digest=previous.read,previous.sha,previous.base.digest
ARMS=('control','paired')
EVENTS=('both_detect','shared_miss','lost','gained')
PARTS=('axis','main_side','opposite_shoulder')
VARIANTS=('control','paired','restore_lost_visible','oracle_visible')
CROSS=np.array([[0,1,0],[1,1,1],[0,1,0]],np.uint8)


def size():
    return sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) if OUT.exists() else 0


def store(name,data):
    p=OUT/name; assert not p.exists(),str(p)
    assert size()+len(data)<CAP and shutil.disk_usage(ROOT).free-len(data)>RESERVE
    p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(data)


def write(name,value):
    store(name,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))


@lru_cache(maxsize=24)
def geometry(source_id,width):
    """Trace the frozen generator, adding axis/station maps without changing its math."""
    render=previous.base.render
    rng=np.random.default_rng(render.seed_for('withheld:'+source_id))
    effect=np.zeros((512,512),np.float32); instances=np.zeros((512,512),np.uint8)
    axes=np.zeros((512,512),bool); distances=np.zeros((512,512),np.float32)
    stations=np.full((512,512),255,np.uint8)
    yy,xx=np.indices((512,512)); sigma=width/2.355
    for ident,(cx,cy) in enumerate(((128,128),(384,128),(128,384),(384,384)),1):
        angle=rng.uniform(0,np.pi); direction=np.array([np.cos(angle),np.sin(angle)])
        normal=np.array([-direction[1],direction[0]])
        t=np.linspace(-76,76,77); phase=rng.uniform(0,2*np.pi)
        drift=4*np.sin(np.linspace(0,2*np.pi,len(t))+phase)
        points=np.rint(np.array([cx,cy])+t[:,None]*direction+drift[:,None]*normal).astype(int)
        canvas=Image.new('L',(512,512)); draw=ImageDraw.Draw(canvas)
        for j in range(len(points)-1):
            if ident>=3 and j%12>=7: continue
            draw.line([tuple(points[j]),tuple(points[j+1])],fill=255,width=1)
        center=np.asarray(canvas)>0
        dist,nearest=distance_transform_edt(~center,return_indices=True)
        dx,dy=xx-nearest[1],yy-nearest[0]
        transverse=dx*normal[0]+dy*normal[1]; along=dx*direction[0]+dy*direction[1]
        shoulder=np.sqrt((transverse-2*sigma)**2+along**2)
        support=(dist<=3*sigma)|(shoulder<=3*1.4*sigma)
        field=np.where(dist<=3*sigma,np.exp(-.5*(dist/sigma)**2),0)
        field-=.35*np.where(shoulder<=3*1.4*sigma,np.exp(-.5*(shoulder/(1.4*sigma))**2),0)
        field/=np.max(np.abs(field))
        assert not (support & (instances>0)).any()
        effect+=field.astype(np.float32); instances[support]=ident; axes|=center
        distances[support]=dist[support]
        pos=(nearest[1]-cx)*direction[0]+(nearest[0]-cy)*direction[1]
        station=np.floor((pos+84)/8).astype(int)
        assert station[support].min()>=0 and station[support].max()<21
        stations[support]=station[support].astype(np.uint8)
    return dict(effect=effect,instances=instances,axis=axes,distance=distances,station=stations)


def load_inputs(case,p):
    src=p['sources'][case['source_id']]
    clean=previous.base.image(src['clean_path']); g=geometry(case['source_id'],case['width'])
    x=np.rint(clean.astype(np.float32)+(case['delta'] if case['polarity']=='bright' else -case['delta'])*g['effect'][...,None]).clip(0,255).astype(np.uint8)
    truth,invisible=previous.base.render.labels(clean,x,g['instances']>0)
    assert (digest(x),digest(truth),digest(invisible),digest(g['instances']))==(case['image_digest'],case['truth_digest'],case['invisible_digest'],case['instance_digest'])
    native=previous.base.image(src['ignore_path'],'L')>0; assert not native.any()
    regions=previous.base.validate_input(x,clean,truth,invisible,native)
    parts=dict(axis=truth & g['axis'],main_side=truth & ~g['axis'] & (g['effect']>0),opposite_shoulder=truth & (g['effect']<0))
    assert np.array_equal(sum(v.astype(np.uint8) for v in parts.values()),truth.astype(np.uint8))
    return x,clean,truth,invisible,regions,parts,g


def events(a,b,y):
    return dict(both_detect=a & b & y,shared_miss=~a & ~b & y,lost=a & ~b & y,gained=~a & b & y)


def near_axis(mask,truth,axis):
    return axis & truth & (cv2.dilate((mask & truth).astype(np.uint8),CROSS)>0)


def numerical_check():
    truth=np.zeros((7,7),bool); truth[2:5,3]=True; truth[3,4]=True
    axis=np.zeros_like(truth); axis[2:5,3]=True
    pred=np.zeros_like(truth); pred[3,4]=True; pred[2,2]=True
    hit=near_axis(pred,truth,axis)
    assert int(hit.sum())==1 and hit[3,3]
    assert not (near_axis(np.zeros_like(pred),truth,axis)).any()
    ee=events(pred,np.zeros_like(pred),truth)
    assert sum(int(x.sum()) for x in ee.values())==int(truth.sum()) and int(ee['lost'].sum())==1
    return dict(status='passed',radius1_uses_true_positive_only=True,diagonal_not_in_radius1=True,event_partition=True)


def prepare():
    assert not OUT.exists()
    p=previous.train.frozen(); oldplan=read(PARENT/'plan.json'); rows=read(PARENT/'records.json')
    selected=[r for r in rows if r['case']['dataset']=='r2_withheld']; assert len(selected)==144
    plan=dict(schema='scratch-experiment-plan-v1',stage='diagnostic',id=OUT.name,
        question='R2低召回主要是两版共有的划痕主体漏检、生成器反向旁带少覆盖，还是候选新增主体丢失？这些区域对固定Telea结果有什么影响？',
        decision_if_supported='共有主体漏检优先核查训练覆盖及探针代表性；仅在候选新增主体损失具有实际修复代价时考虑保留约束。',
        decision_if_rejected='若差异主要是边缘/旁带像素且修复受益，保留取舍，不为补分直接增加训练。任何分支均须另做必要性判断。',
        hypothesis_evidence=[str((PARENT/f).relative_to(ROOT)) for f in ('necessity_review_20261026.json','decision.json','posthoc_tradeoffs.json')],
        pipeline='detect_then_repair',new_real_annotations=False,teacher_is_ground_truth=False,historical54_role='regression_only',
        source_lineage_check='复用12原生裁块、144输入和实例hash、已有二值mask与repair digest；生成器追踪新增几何图必须与原输入逐字节一致。',
        label_semantics='truth=maxRGB差>=3；中心轴为原生成器栅格线；同号主带外围与反号旁带均为准确注入标签，不能因难修复改标正常。native-ignore为空；底图旧伤未知。',
        sources=oldplan['sources'],sources_verified_against_manifest=True,run_count=0,runs=[],total_updates=0,
        cache_inputs=[str((PARENT/f).relative_to(ROOT)) for f in ('masks','records.json','protocol.json')],
        resources=dict(estimated_new_bytes=12_000_000,max_new_bytes=CAP,minimum_free_bytes=RESERVE,
            cache_retention='仅标量/实例统计、6个局部图和报告；复用原mask，几何图仅内存，无新权重/浮点分数缓存。'),
        overwrite_historical_outputs=False,stop_conditions=['输入/实例/mask/原修复hash不符即停','新增30MB或空余低于10GiB即停',
            '不改变已有阈值、模型、标签、Telea半径或通过判定','不运行模型推理、训练或54来源评估'],
        scope=dict(cases=144,sources=12,tracks_per_case=4,tracks=576),
        modes=dict(primary='selected: control0.77 / paired0.24',supplement='common077 detection geometry only; not a new threshold search'),
        geometry=dict(parts=list(PARTS),axis_exact='visible raster centerline selected exactly',axis_radius1='visible axis pixel within Euclidean1 of a true-positive predicted pixel',
            stations='21 fixed8px nominal-axis bins over[-84,84); bin eligible only if visible raster axis exists; hit if TP within1px of original centerline maps to same bin',
            no_detection='zero predicted TP in entire instance',mostly_missed_axis='<=10% visible centerline coverage with radius1',
            substantial_new_axis_loss='candidate minus control radius1 axis coverage <= -10 percentage points; descriptor only, not significance gate'),
        repair_variants=dict(control='cached actual mask',paired='cached actual mask',restore_lost_visible='paired | (control & truth)',oracle_visible='truth'),
        repair_limit='后两项使用诊断真值、不可部署；Telea邻域会改变，补回的效果不是训练收益、独立因果效应或误差界。',
        examples='six explicitly selected case/track pairs: shared center miss max; new center loss max; lost shoulder max; maximum whole repair gain; fixed first-source w2_d24_dark track1; fixed second-source w1_d6_bright track1; ties ID, deduplicate',
        reporting='Report all width/delta/polarity/source strata, pixel and axis coverage, strict-zero tracks, shared/lost/gained pixels, input-energy and actual/counterfactual repair contributions; no pass/fail redefinition.',
        necessity_review=str((PARENT/'necessity_review_20261026.json').relative_to(ROOT)),
        limitations=['重复开发来源、一个训练顺序，576轨迹并非576独立来源。','R2双极旁带是合成探针设计，不能据此宣称真实划痕必有该形态。','宽度是生成器参数，不等于可见标签宽度。'])
    errors=check(plan); assert not errors,errors
    refs={str(PARENT/f):sha(PARENT/f) for f in ('protocol.json','records.json','frozen_selections.json','decision.json','necessity_review_20261026.json')}
    for r in selected:
        f=PARENT/'masks'/(r['case']['id']+'.npz'); assert sha(f)==r['mask_file_sha256']; refs[str(f)]=r['mask_file_sha256']
    for src in p['sources'].values():
        for name in ('clean','ignore','original'):
            assert sha(src[name+'_path'])==src[name+'_sha256']; refs[src[name+'_path']]=src[name+'_sha256']
        raw=previous.base.image(src['original_path']); l,t,rr,b=src['native_crop_box']
        assert np.array_equal(previous.base.image(src['clean_path']),raw[t:b,l:rr])
    OUT.mkdir(parents=True); write('plan.json',plan); write('input_manifest.json',[r['case'] for r in selected]); write('reference_manifest.json',refs)
    scripts={str(Path(f)):sha(f) for f in (__file__,previous.__file__,previous.base.__file__,previous.base.render.__file__)}
    protocol=dict(created_utc=previous.base.now(),sources=p['sources'],scripts=scripts,plan_sha256=sha(OUT/'plan.json'),
        input_manifest_sha256=sha(OUT/'input_manifest.json'),reference_manifest_sha256=sha(OUT/'reference_manifest.json'),
        thresholds=read(PARENT/'frozen_selections.json'),parent_protocol_sha256=sha(PARENT/'protocol.json'))
    write('protocol.json',protocol); store('protocol.sha256',sha(OUT/'protocol.json').encode('ascii'))
    write('preflight.json',dict(status='passed',errors=errors,source_count=12,case_count=144,no_training=True,numerical_check=numerical_check()))
    write('iteration_before_experiment.json',read(ROOT/'docs/scratch_detector_iteration.json'))
    print('PREPARED: 144 cases,576 tracks,no inference/training,cap30MB',flush=True)


def frozen():
    p=read(OUT/'protocol.json'); assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    for name in ('plan','input_manifest','reference_manifest'): assert sha(OUT/(name+'.json'))==p[name+'_sha256']
    for f,h in p['scripts'].items(): assert sha(f)==h,f
    return p


def pack_error(error,regions,parts):
    return dict(**previous.base.regional(error,regions),**{k+'_contribution':float(error[v].sum()/error.size) for k,v in parts.items()})


def longest_run(eligible,hit):
    best=current=0
    for k in range(21):
        current=current+1 if k in eligible and k not in hit else 0
        best=max(best,current)
    return best


def instance_stats(case,g,truth,parts,masks,mode):
    a,b=masks['control_'+mode],masks['paired_'+mode]; ev=events(a,b,truth)
    near={arm:near_axis(masks[arm+'_'+mode],truth,g['axis']) for arm in ARMS}
    values=[]
    for ident in range(1,5):
        area=truth & (g['instances']==ident); axis=parts['axis'] & area
        eligible=set(np.unique(g['station'][axis]).tolist()); assert eligible
        row=dict(id=case['id'],source_id=case['source_id'],width=case['width'],delta=case['delta'],polarity=case['polarity'],
            instance=ident,interrupted=ident>=3,truth_pixels=int(area.sum()),axis_pixels=int(axis.sum()),eligible_stations=len(eligible),
            events={name:int((mask & area).sum()) for name,mask in ev.items()},
            event_parts={name:{part:int((mask & area & region).sum()) for part,region in parts.items()} for name,mask in ev.items()},arms={})
        for arm in ARMS:
            mask=masks[arm+'_'+mode]; tp=area & mask
            hit_stations=set(np.unique(g['station'][tp & (g['distance']<=1)]).tolist()) & eligible
            row['arms'][arm]=dict(tp=int(tp.sum()),axis_exact_hits=int((mask & axis).sum()),axis_radius1_hits=int((near[arm] & axis).sum()),
                covered_stations=len(hit_stations),longest_uncovered_bins=longest_run(eligible,hit_stations),
                no_tp=not bool(tp.any()),mostly_missed_axis=int((near[arm] & axis).sum())/int(axis.sum())<=.1)
        row['axis_radius1_shared_miss']=int((axis & ~near['control'] & ~near['paired']).sum())
        row['axis_radius1_lost']=int((axis & near['control'] & ~near['paired']).sum())
        row['axis_radius1_gained']=int((axis & ~near['control'] & near['paired']).sum())
        values.append(row)
    return values


def analyze():
    cv2.setNumThreads(1); p=frozen(); assert not (OUT/'records.json').exists()
    for f,h in read(OUT/'reference_manifest.json').items(): assert sha(f)==h,f
    originals={r['case']['id']:r for r in read(PARENT/'records.json')}
    results=[]; tracks={mode:[] for mode in previous.MODES}; replays=0
    for i,case in enumerate(read(OUT/'input_manifest.json'),1):
        x,clean,truth,inv,regions,parts,g=load_inputs(case,p)
        with np.load(PARENT/'masks'/(case['id']+'.npz')) as z:
            assert np.array_equal(z['truth'],truth) and np.array_equal(z['invisible'],inv)
            masks={arm+'_'+mode:z[arm+'_'+mode] for arm in ARMS for mode in previous.MODES}
        old=originals[case['id']]; pixel_events=events(masks['control_selected'],masks['paired_selected'],truth)
        assert sum(int(m.sum()) for m in pixel_events.values())==int(truth.sum())
        initial=previous.base.error_map(x,clean)
        row=dict(case=case,truth_pixels=int(truth.sum()),part_pixels={k:int(v.sum()) for k,v in parts.items()},
            events={k:int(v.sum()) for k,v in pixel_events.items()},event_parts={k:{part:int((v & region).sum()) for part,region in parts.items()} for k,v in pixel_events.items()},
            event_input_energy={k:float(initial[v].sum()/initial.size) for k,v in pixel_events.items()},
            input=pack_error(initial,regions,parts),repair={})
        variants=dict(control=masks['control_selected'],paired=masks['paired_selected'],
            restore_lost_visible=masks['paired_selected'] | pixel_events['lost'],oracle_visible=truth)
        for name,mask in variants.items():
            repaired=previous.base.repair(x,mask); error=previous.base.error_map(repaired,clean)
            row['repair'][name]=dict(mask_digest=digest(mask),repair_digest=digest(repaired),errors=pack_error(error,regions,parts),
                event_error_contributions={k:float(error[v].sum()/error.size) for k,v in pixel_events.items()})
            if name in ARMS:
                ref=old['variants'][name]['selected']; assert digest(mask)==ref['mask_digest'] and digest(repaired)==ref['repair_digest']
                for key,value in ref['repair'].items():
                    actual=row['repair'][name]['errors'][key]
                    assert actual is None if value is None else abs(actual-value)<1e-12
                replays+=1
        assert np.array_equal(variants['restore_lost_visible'] & ~truth,variants['paired'] & ~truth)
        for mode in previous.MODES: tracks[mode].extend(instance_stats(case,g,truth,parts,masks,mode))
        results.append(row)
        if i%24==0: print('ANALYZED',i,'/144',flush=True)
    write('records.json',results); write('instances.json',tracks)
    write('execution_verification.json',dict(status='passed',input_trace_exact=144,instance_trace_exact=144,mask_truth_verified=144,
        original_repair_replays=replays,diagnostic_repair_evaluations=288,visible_partition_exact=True,
        lost_tp_restoration_preserves_all_nontruth_mask_pixels=True,training_updates=0,model_forward_calls=0,new_float_score_files=0,
        completed_utc=previous.base.now(),output_bytes=size()))


def source_ratio(rows,numerator,denominator):
    vals=[]
    for sid in sorted({r['source_id'] for r in rows}):
        subset=[r for r in rows if r['source_id']==sid]
        den=sum(denominator(r) for r in subset)
        if den: vals.append(sum(numerator(r) for r in subset)/den)
    return float(np.mean(vals)) if vals else None


def summarize_tracks(rows):
    result=dict(tracks=len(rows),sources=len({r['source_id'] for r in rows}),truth_pixels=sum(r['truth_pixels'] for r in rows),axis_pixels=sum(r['axis_pixels'] for r in rows),
        events={k:sum(r['events'][k] for r in rows) for k in EVENTS},
        event_parts={k:{part:sum(r['event_parts'][k][part] for r in rows) for part in PARTS} for k in EVENTS},
        axis_radius1_events={k:sum(r['axis_radius1_'+k] for r in rows) for k in ('shared_miss','lost','gained')},arms={})
    for arm in ARMS:
        values=[r['arms'][arm] for r in rows]
        result['arms'][arm]=dict(
            pixel_recall_source_macro=source_ratio(rows,lambda r:r['arms'][arm]['tp'],lambda r:r['truth_pixels']),
            axis_exact_source_macro=source_ratio(rows,lambda r:r['arms'][arm]['axis_exact_hits'],lambda r:r['axis_pixels']),
            axis_radius1_source_macro=source_ratio(rows,lambda r:r['arms'][arm]['axis_radius1_hits'],lambda r:r['axis_pixels']),
            station_coverage_source_macro=source_ratio(rows,lambda r:r['arms'][arm]['covered_stations'],lambda r:r['eligible_stations']),
            no_tp_tracks=sum(r['no_tp'] for r in values),mostly_missed_axis_tracks=sum(r['mostly_missed_axis'] for r in values),
            uncovered_3plus_bins_tracks=sum(r['longest_uncovered_bins']>=3 for r in values))
    result['both_no_tp_tracks']=sum(r['arms']['control']['no_tp'] and r['arms']['paired']['no_tp'] for r in rows)
    result['both_mostly_missed_axis_tracks']=sum(r['arms']['control']['mostly_missed_axis'] and r['arms']['paired']['mostly_missed_axis'] for r in rows)
    result['new_no_tp_tracks']=sum(not r['arms']['control']['no_tp'] and r['arms']['paired']['no_tp'] for r in rows)
    result['recovered_no_tp_tracks']=sum(r['arms']['control']['no_tp'] and not r['arms']['paired']['no_tp'] for r in rows)
    result['substantial_new_axis_loss_tracks']=sum((r['arms']['paired']['axis_radius1_hits']-r['arms']['control']['axis_radius1_hits'])/r['axis_pixels']<=-.1 for r in rows)
    return result


def summarize_cases(rows):
    result=dict(cases=len(rows),sources=len({r['case']['source_id'] for r in rows}),
        input_whole_mse=float(np.mean([r['input']['whole_mse'] for r in rows])),repair={})
    for name in VARIANTS:
        cells=[r['repair'][name]['errors'] for r in rows]
        result['repair'][name]={k:float(np.mean([c[k] for c in cells])) if cells[0][k] is not None else None for k in cells[0]}
        result['repair'][name]['worse_than_input_cases']=sum(r['repair'][name]['errors']['whole_mse']>r['input']['whole_mse']+1e-12 for r in rows)
    result['restore_vs_paired_better_cases']=sum(r['repair']['restore_lost_visible']['errors']['whole_mse']<r['repair']['paired']['errors']['whole_mse']-1e-12 for r in rows)
    result['restore_vs_paired_worse_cases']=sum(r['repair']['restore_lost_visible']['errors']['whole_mse']>r['repair']['paired']['errors']['whole_mse']+1e-12 for r in rows)
    result['restore_changes_mask_cases']=sum(r['events']['lost']>0 for r in rows)
    result['event_input_energy']={k:sum(r['event_input_energy'][k] for r in rows) for k in EVENTS}
    result['paired_event_error_contributions']={k:sum(r['repair']['paired']['event_error_contributions'][k] for r in rows) for k in EVENTS}
    return result


def summarize():
    rows=read(OUT/'records.json'); tracks=read(OUT/'instances.json')
    result=dict(overall={mode:summarize_tracks(rr) for mode,rr in tracks.items()},repair=summarize_cases(rows),groups={},by_source={},by_width={})
    for key in sorted({r['case']['group'] for r in rows}):
        subset=[r for r in rows if r['case']['group']==key]; ids={r['case']['id'] for r in subset}
        result['groups'][key]=dict(geometry=summarize_tracks([t for t in tracks['selected'] if t['id'] in ids]),repair=summarize_cases(subset))
    for sid in sorted({r['case']['source_id'] for r in rows}):
        subset=[r for r in rows if r['case']['source_id']==sid]
        result['by_source'][sid]=dict(geometry=summarize_tracks([t for t in tracks['selected'] if t['source_id']==sid]),repair=summarize_cases(subset))
    for width in (1,2):
        subset=[r for r in rows if r['case']['width']==width]
        result['by_width'][str(width)]=dict(geometry=summarize_tracks([t for t in tracks['selected'] if t['width']==width]),repair=summarize_cases(subset))
    old=read(PARENT/'analysis.json')['r2_withheld']['selected']
    for arm in ARMS:
        assert abs(result['overall']['selected']['arms'][arm]['pixel_recall_source_macro']-old[arm]['source_macro_recall'])<1e-12
        assert abs(result['repair']['repair'][arm]['whole_mse']-old[arm]['repair']['whole_mse'])<1e-12
    write('analysis.json',result)
    print(json.dumps({'overall':result['overall']['selected'],'repair':result['repair']},ensure_ascii=False),flush=True)


def examples():
    p=frozen(); rows=read(OUT/'records.json'); tracks=read(OUT/'instances.json')['selected']; by_id={r['case']['id']:r for r in rows}
    ordered=sorted(tracks,key=lambda r:(r['id'],r['instance']))
    rules=[('共有中心漏检最多',max(ordered,key=lambda r:r['axis_radius1_shared_miss'])),
        ('新版新增中心漏检最多',max(ordered,key=lambda r:r['axis_radius1_lost'])),
        ('新版减少反向旁带最多',max(ordered,key=lambda r:r['event_parts']['lost']['opposite_shoulder'])),
        ('整图修复改善最大病例的第一轨迹',next(t for t in ordered if t['id']==max(rows,key=lambda r:r['repair']['control']['errors']['whole_mse']-r['repair']['paired']['errors']['whole_mse'])['case']['id'] and t['instance']==1))]
    sources=sorted(p['sources'])
    rules += [('固定例：首来源宽2峰值24暗划痕',next(t for t in ordered if t['id']==f'r2_withheld__{sources[0]}_w2_d24_dark' and t['instance']==1)),
        ('固定例：次来源宽1峰值6亮划痕',next(t for t in ordered if t['id']==f'r2_withheld__{sources[1]}_w1_d6_bright' and t['instance']==1))]
    manifests=[]; seen=set()
    for label,t in rules:
        key=(t['id'],t['instance'])
        if key in seen: continue
        seen.add(key); r=by_id[t['id']]; case=r['case']; x,clean,y,ig,regions,parts,g=load_inputs(case,p)
        with np.load(PARENT/'masks'/(case['id']+'.npz')) as z: a,b=z['control_selected'],z['paired_selected']
        ee=events(a,b,y); color=x.copy()
        for event,shade in [('shared_miss',(240,165,25)),('lost',(245,50,55)),('gained',(40,130,255))]: color=previous.base.overlay(color,ee[event],shade)
        semantics=previous.base.overlay(previous.base.overlay(previous.base.overlay(x,parts['main_side'],(20,180,95)),parts['opposite_shoulder'],(165,80,230)),parts['axis'],(25,210,230))
        panels=[('合成前底图',clean),('R2输入',x),('青：中心／绿：主带／紫：旁带',semantics),('橙：共有漏检／红：新增／蓝：恢复',color),
            ('对照预测',previous.base.overlay(x,a,(245,60,60))),('候选预测',previous.base.overlay(x,b,(245,60,60))),
            ('对照 → Telea',previous.base.repair(x,a)),('候选 → Telea',previous.base.repair(x,b))]
        left,top=((t['instance']-1)%2*256,(t['instance']-1)//2*256)
        board=Image.new('RGB',(2048,1120),(25,30,29)); draw=ImageDraw.Draw(board); font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
        draw.text((8,5),label+' | '+t['id']+' | track '+str(t['instance'])+' | 原生256区域放大2倍',font=font,fill='white')
        for i,(title,im) in enumerate(panels):
            xx,yy=i%4*512,32+i//4*544
            draw.text((xx+6,yy+6),title,font=font,fill='white')
            crop=Image.fromarray(im[top:top+256,left:left+256]).resize((512,512),Image.Resampling.NEAREST)
            board.paste(crop,(xx,yy+32))
        name=f'examples/{len(manifests)+1:02d}.png'; stream=io.BytesIO(); board.save(stream,format='PNG'); store(name,stream.getvalue())
        manifests.append(dict(label=label,file=name,id=t['id'],instance=t['instance'],stats=t))
    write('examples.json',manifests)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','analyze','summarize','examples','all']); args=parser.parse_args()
    for name,fn in [('prepare',prepare),('analyze',analyze),('summarize',summarize),('examples',examples)]:
        if args.stage in (name,'all'): fn()
