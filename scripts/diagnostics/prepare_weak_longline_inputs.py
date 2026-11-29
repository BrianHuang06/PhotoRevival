"""One frozen training-only contrast compression; exact visible support, bounded slots."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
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
from scripts.diagnostics import audit_scratch_coverage as audit
from scripts.diagnostics.experiment_preflight import check
base,read,sha,digest=audit.base,audit.read,audit.sha,audit.digest
OUT=ROOT/'artifacts/evaluations/segformer_weak_longline_inputs_20261026'
CAP,RESERVE=8_000_000,10*2**30
STRATA=[('thin_complex',0,2,40),('wide_low',1,0,30),('wide_mid',1,1,50),('wide_complex',1,2,50)]
GAP_CELLS=[2,12,13,14,16,17]


def size():return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0


def store(name,data):
    f=OUT/name;assert not f.exists(),f
    assert size()+len(data)<CAP and shutil.disk_usage(ROOT).free-len(data)>RESERVE
    f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(data)


def write(name,value):store(name,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))


def compress(x,clean,truth,ignore,peak):
    """Compress only visible training residuals monotonically, preserving their RGB direction."""
    assert peak in (7,13) and truth.any()
    residual=x.astype(np.int16)-clean.astype(np.int16);magnitude=np.abs(residual).max(2)
    assert np.array_equal(truth,magnitude>=3) and not (truth&ignore).any()
    maximum=int(magnitude[truth].max());assert maximum>peak
    target=np.rint(3+(magnitude[truth].astype(np.float64)-3)*(peak-3)/(maximum-3)).astype(np.int16)
    assert target.min()>=3 and target.max()==peak and np.all(target<=magnitude[truth])
    delta=np.rint(residual[truth].astype(np.float64)*target[:,None]/magnitude[truth,None]).astype(np.int16)
    raw=clean[truth].astype(np.int16)+delta;assert raw.min()>=0 and raw.max()<=255
    output=x.copy();output[truth]=raw.astype(np.uint8)
    actual=np.abs(output.astype(np.int16)-clean.astype(np.int16)).max(2)
    assert np.array_equal(actual>=3,truth) and np.array_equal(actual[truth],target)
    assert np.array_equal(output[~truth],x[~truth])
    assert np.all(actual<=magnitude)
    return output,dict(original_peak=maximum,new_peak=peak,modified_pixels=int(np.any(output!=x,axis=2).sum()),
        visible_truth_unchanged=True,ignore_unchanged=True,outside_visible_unchanged=True)


def numerical_check():
    rng=np.random.default_rng(26001);clean=rng.integers(40,215,(64,64,3),dtype=np.uint8)
    x=clean.copy();y=np.zeros((64,64),bool);y[10:50,25:29]=True
    x[y]=(clean[y].astype(np.int16)+rng.integers(-35,36,(int(y.sum()),3))).astype(np.uint8)
    y=np.max(np.abs(x.astype(np.int16)-clean.astype(np.int16)),2)>=3
    ignore=np.zeros_like(y)
    for peak in (7,13):
        output,_=compress(x,clean,y,ignore,peak)
        assert np.array_equal(output[~y],x[~y])
    return dict(status='passed',rgb_and_sign_variation=True,exact_actual_visibility=True,no_clipping=True)


def select(jobs,counts):
    selected=[];used_sources=set()
    for name,w,t,quota in STRATA:
        eligible=[i for i,j in enumerate(jobs) if j['group']=='legacy_lines' and counts[i,[w*12+c*3+t for c in (2,3)]].sum()>=100]
        ranks=lambda i:hashlib.sha256(('weak-longline-input-v1:'+name+':'+jobs[i]['key']).encode()).hexdigest()
        ranked=sorted(eligible,key=ranks)
        for q in range(quota):
            version='r0' if q%2==0 else 'r1'
            i=next(i for i in ranked if jobs[i]['source_id'] not in used_sources and ('r1' if jobs[i]['r1'] else 'r0')==version)
            peak=7 if q%4 in (0,3) else 13
            j=jobs[i];used_sources.add(j['source_id'])
            selected.append(dict(index=i,key=j['key'],source_id=j['source_id'],stratum=name,version=version,peak=peak,
                old_cache=j['versions'][version]))
    assert len(selected)==len(used_sources)==170
    assert Counter(s['version'] for s in selected)=={'r0':85,'r1':85}
    # Alternation is fixed by slot, not chosen after measuring transformed images.
    return selected


def prepare():
    assert not OUT.exists();audit.frozen(False);p=read(audit.OUT/'protocol.json')
    jobs=read(p['training_manifest']);rows=read(audit.OUT/'training_records.json')
    assert [j['key'] for j in jobs]==[r['key'] for r in rows]
    with np.load(audit.OUT/'training_counts.npz') as z:counts=z['cells']
    selection=select(jobs,counts)
    plan=dict(schema='scratch-experiment-plan-v1',stage='diagnostic',id=OUT.name,
        question='在最多170个长线槽位中做一次固定的低对比变换，是否增加六个已识别联合组合而保持原可见几何及所有保护条目？',
        decision_if_supported='通过全部输入门槛后才另冻结同预算两臂训练；本输入协议本身不启动训练。',
        decision_if_rejected='不调整压缩强度或选样配额追门槛；停止此配方并记录为何未补到目标。',
        hypothesis_evidence=[str((audit.OUT/f).relative_to(ROOT)) for f in ('decision.json','analysis.json','training_slot_feasibility.json','next_step_brief.json')],
        pipeline='detect_then_repair',new_real_annotations=False,teacher_is_ground_truth=False,historical54_role='regression_only',
        sources=read(audit.OUT/'plan.json')['sources'],sources_verified_against_manifest=True,
        source_lineage_check='只选既有571训练来源中的170个不同来源；原生512、原rotate/flip，旧cache/底图hash逐条核验；不使用开发图、R2路径或生成器。',
        label_semantics='仅原可见truth像素允许变换；实际maxRGB差>=3严格保持原truth，其余原低可见/ignore/背景像素不变；真值只用于训练增强，不输入推理。',
        run_count=0,runs=[],total_updates=0,
        cache_inputs=[str(Path(p['training_manifest']).relative_to(ROOT)),str((audit.OUT/'training_counts.npz').relative_to(ROOT))],
        resources=dict(estimated_new_bytes=4_000_000,max_new_bytes=CAP,minimum_free_bytes=RESERVE,cache_retention='只存参数、hash、36格计数及4张预览；训练时按需内存重建，不存新全量输入或分数缓存。'),
        overwrite_historical_outputs=False,stop_conditions=['任意hash/像素/来源/标签检查失败即停','新增8MB或余量不足10GiB即停','任一输入覆盖门槛失败则不训练此配方，不自动调比例'],
        compression='For original visible magnitude d>=3 and job max M: d_new=round(3+(d-3)*(peak-3)/(M-3)); peak7 or13 by fixed slot. Preserve RGB residual direction by rounding(deltaRGB*d_new/d). No clipping needed; d_new<=d.',
        selection='strata quotas thin-complex40,wide-low30,wide-mid50,wide-complex50; each needs>=100 original Δ>=16 pixels in that width/texture bin. Hash-ranked by stratum+job key, alternate r0/r1, no source reused.',
        selected_jobs=170,unique_sources=170,peak_counts=dict(Counter(s['peak'] for s in selection)),
        protected_jobs=dict(control=571,short=269,broken=281,original_faint=310,unselected_legacy=683),
        gates=dict(all_input_invariants_exact=True,source_macro_combined_gap_gain_min=.015,all_six_cell_gains_strictly_positive=True,
                   cells_with_gain_at_least_0001_min=4,cell_gain_threshold=.001,
                   rationale='At least1.5pp total added exposure and4 meaningful cell gains; exact label support makes width preservation testable rather than assumed. This is input readiness, not expected detector improvement.'),
        preview_rule='first selected job from each of4 strata, no selection by model response',
        limitations=['Contrast floor3 preserves the visible label boundary intentionally; this is a training transformation, not a realistic scratch formation claim.',
            'Weakening only the originally visible band leaves original subvisible pixels intact; no production preprocessing.',
            'Coverage gains do not prove detection gains; training/evaluation need separately frozen gates.'])
    errors=check(plan);assert not errors,errors
    sources={s['source_id']:s for s in p['training_sources']}
    references={str(audit.OUT/f):sha(audit.OUT/f) for f in ('protocol.json','analysis.json','training_records.json','training_counts.npz','decision.json')}
    references[p['training_manifest']]=sha(p['training_manifest'])
    for s in selection:
        j=jobs[s['index']];assert j['key']==s['key'] and j['group']=='legacy_lines'
        assert sha(s['old_cache']['path'])==s['old_cache']['sha256'];references[s['old_cache']['path']]=s['old_cache']['sha256']
        src=sources[s['source_id']]
        for k in ('clean','ignore'):
            assert sha(src[k+'_path'])==src[k+'_sha256'];references[src[k+'_path']]=src[k+'_sha256']
    toy=numerical_check();OUT.mkdir(parents=True)
    write('plan.json',plan);write('selection.json',selection);write('reference_manifest.json',references)
    write('iteration_before_experiment.json',read(ROOT/'docs/scratch_detector_iteration.json'))
    write('protocol.json',dict(created_utc=base.now(),training_manifest=p['training_manifest'],training_sources=p['training_sources'],
        **{k+'_sha256':sha(OUT/(k+'.json')) for k in ('plan','selection','reference_manifest')},
        scripts={str(Path(f)):sha(f) for f in (__file__,audit.__file__,base.render.__file__)},gap_cells=GAP_CELLS))
    store('protocol.sha256',sha(OUT/'protocol.json').encode('ascii'))
    write('preflight.json',dict(status='passed',numerical_check=toy,errors=errors,unique_sources=170))
    print('INPUT PLAN FROZEN:170 slots,170 training sources',flush=True)


def frozen():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    for k in ('plan','selection','reference_manifest'):assert sha(OUT/(k+'.json'))==p[k+'_sha256']
    for f,h in p['scripts'].items():assert sha(f)==h,f
    for f,h in read(OUT/'reference_manifest.json').items():assert sha(f)==h,f
    return p


def inputs(s,p,jobs=None):
    jobs=jobs if jobs is not None else read(p['training_manifest']);j=jobs[s['index']]
    src=next(src for src in p['training_sources'] if src['source_id']==s['source_id'])
    clean=base.render.transformed(base.image(src['clean_path']),j)
    with np.load(s['old_cache']['path']) as z:x,y,ignore=z['image'],z['truth'],z['ignore']
    assert (digest(x),digest(y),digest(ignore))==(s['old_cache']['image_digest'],s['old_cache']['truth_digest'],s['old_cache']['ignore_digest'])
    new,meta=compress(x,clean,y,ignore,s['peak'])
    return x,new,clean,y,ignore,meta


def run():
    p=frozen();assert not (OUT/'records.json').exists();cv2.setNumThreads(1)
    jobs=read(p['training_manifest']);selection=read(OUT/'selection.json');oldrows=read(audit.OUT/'training_records.json')
    with np.load(audit.OUT/'training_counts.npz') as z:oldcounts=z['cells']
    newcounts=oldcounts.copy();records=[];previewed=set();previews=[]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    for i,s in enumerate(selection,1):
        x,new,clean,y,ignore,meta=inputs(s,p,jobs)
        oldf=audit.features(x,clean,y);newf=audit.features(new,clean,y)
        oldh=audit.histogram(oldf['cell'],y);newh=audit.histogram(newf['cell'],y)
        assert np.array_equal(oldh,oldcounts[s['index']])
        assert np.array_equal(oldf['width'],newf['width']) and np.array_equal(oldf['texture'],newf['texture'])
        newcounts[s['index']]=newh
        records.append(dict(**s,new_image_digest=digest(new),truth_digest=digest(y),ignore_digest=digest(ignore),base_digest=digest(clean),
                            old_counts=oldh.tolist(),new_counts=newh.tolist(),meta=meta))
        if s['stratum'] not in previewed:
            previewed.add(s['stratum']);board=Image.new('RGB',(2048,585),'#14252b');draw=ImageDraw.Draw(board)
            draw.text((12,10),s['key']+' | '+s['source_id']+' | '+s['stratum']+f' | peak {meta["original_peak"]} → {s["peak"]}',font=font,fill='white')
            panels=[('原训练输入',x),('固定低对比变换',new),('注入前底图',clean),('同一可见真值（绿）',base.overlay(new,y,(30,220,130)))]
            for col,(label,im) in enumerate(panels):draw.text((col*512+8,40),label,font=font,fill='white');board.paste(Image.fromarray(im),(col*512,72))
            f=f'previews/{len(previews)+1:02d}.png';data=io.BytesIO();board.save(data,format='PNG');store(f,data.getvalue())
            previews.append(dict(key=s['key'],stratum=s['stratum'],path=f))
        if i%40==0:print('INPUT CHECK',i,'/170',flush=True)
    selected_indices={s['index'] for s in selection}
    assert all(np.array_equal(oldcounts[i],newcounts[i]) for i in range(len(jobs)) if i not in selected_indices)
    before=[];after=[]
    for sid in sorted({j['source_id'] for j in jobs}):
        ids=[i for i,j in enumerate(jobs) if j['source_id']==sid and not j['control']]
        a,b=oldcounts[ids].sum(0),newcounts[ids].sum(0);assert a.sum()==b.sum()
        before.append(a/a.sum());after.append(b/b.sum())
    before=np.mean(before,axis=0);after=np.mean(after,axis=0);gains=after-before
    gates=dict(all_170_exact=True,all_protected_exact=True,total_gain=float(gains[GAP_CELLS].sum())>=.015,
               all_six_positive=bool(np.all(gains[GAP_CELLS]>0)),four_cells_above_0001=int((gains[GAP_CELLS]>=.001).sum())>=4)
    result=dict(before_gap_share=float(before[GAP_CELLS].sum()),after_gap_share=float(after[GAP_CELLS].sum()),gap_gain=float(gains[GAP_CELLS].sum()),
        cell_gains={str(k):dict(before=float(before[k]),after=float(after[k]),gain=float(gains[k])) for k in GAP_CELLS},
        checks=gates,passed=all(gates.values()),changed_jobs=170,unchanged_jobs=2114,unique_sources=170,
        model_forwards=0,training_updates=0,downloads=0)
    write('records.json',records);write('previews.json',previews);write('analysis.json',result)
    write('decision.json',dict(status='input_ready_for_separate_pilot_protocol' if result['passed'] else 'stop_this_input_recipe',passed=result['passed'],
        training_started=False,protocol_frozen_before_generation=True,no_tuning_after_input_outcome=True))
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run']);globals()[ap.parse_args().action]()
