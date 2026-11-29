"""Decision-bearing coverage audit of frozen recent training and cached development masks."""
from __future__ import annotations
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from scripts.diagnostics import ablate_r2_shoulder as prior
from scripts.diagnostics.experiment_preflight import check

base,previous,train=prior.base,prior.previous,prior.train
read,sha,digest=prior.read,prior.sha,prior.digest
PARENT=prior.PARENT
MATCHED=base.MATCHED
OUT=ROOT/'artifacts/evaluations/segformer_training_coverage_audit_20261026'
CAP,RESERVE=15_000_000,10*2**30
WIDTH_NAMES=['w_le2','w_2to4','w_gt4']
CONTRAST_NAMES=['c3to7','c8to15','c16to31','c32plus']
TEXTURE_NAMES=['t_lt2','t2to6','t_ge6']
CELL_NAMES=[f'{w}/{c}/{t}' for w in WIDTH_NAMES for c in CONTRAST_NAMES for t in TEXTURE_NAMES]
N=36
ARMS=prior.ARMS


def size(): return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0


def store(name,data):
    p=OUT/name
    assert not p.exists(),p
    assert size()+len(data)<CAP and shutil.disk_usage(ROOT).free-len(data)>RESERVE
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)


def write(name,value): store(name,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))


def save_npz(name,**values):
    data=io.BytesIO();np.savez_compressed(data,**values);store(name,data.getvalue())


def features(x,clean,truth):
    """Only visible injection contributes to label width; texture uses pre-injection base."""
    diff=np.abs(x.astype(np.int16)-clean.astype(np.int16)).max(2)
    assert not (truth & (diff<3)).any()
    gray=clean.astype(np.float64).mean(2)
    residual=gray-cv2.GaussianBlur(gray,(7,7),1.,borderType=cv2.BORDER_REFLECT_101)
    texture=np.sqrt(np.maximum(0,cv2.boxFilter(residual**2,-1,(7,7),normalize=True,borderType=cv2.BORDER_REFLECT_101)))
    width=np.zeros(truth.shape,np.float64)
    if truth.any():
        skeleton=skeletonize(truth)
        assert skeleton.any()
        distance=distance_transform_edt(truth)
        _,near=distance_transform_edt(~skeleton,return_indices=True)
        width[truth]=(2*distance[tuple(near[:,truth])]-1).clip(1)
    wbin=np.searchsorted([2.,4.],width,side='left')
    cbin=np.searchsorted([8,16,32],diff,side='right')
    tbin=np.searchsorted([2.,6.],texture,side='right')
    cell=(wbin*12+cbin*3+tbin).astype(np.uint8)
    ratio=diff/np.maximum(3.,texture)
    return dict(cell=cell,width=width,contrast=diff,texture=texture,ratio=ratio)


def histogram(cell,region,weights=None):
    return np.bincount(cell[region],weights=None if weights is None else weights[region],minlength=N)


def numerical_check():
    clean=np.full((64,64,3),100,np.uint8);x=clean.copy();x[8:56,24:27]=112
    y=np.any(x!=clean,axis=2); f=features(x,clean,y)
    assert np.max(f['texture'])<1e-10 and set(np.unique(f['contrast'][y]))=={12}
    assert set(np.unique(f['cell'][y])) <= {3,15}
    assert np.median(f['width'][y])==3
    assert histogram(f['cell'],y).sum()==144
    # One-pixel lines map to thin bin, zero noise uses a fixed denominator floor.
    x2=clean.copy();x2[8:56,32]=106;y2=np.any(x2!=clean,axis=2);f2=features(x2,clean,y2)
    assert np.all(f2['width'][y2]==1) and np.all(f2['ratio'][y2]==2)
    return dict(status='passed',known_line_width=True,contrast_known=True,texture_excludes_injection=True,zero_texture_floor=True)


def prepare():
    assert not OUT.exists()
    p=train.frozen(); m=read(MATCHED/'protocol.json'); jobs=read(p['training_manifest'])
    rows=read(PARENT/'records.json')
    assert len(jobs)==2284 and len(rows)==444 and sum(j['control'] for j in jobs)==571
    assert {j['source_id'] for j in jobs}=={s['source_id'] for s in m['train']}
    assert not ({s['source_id'] for s in m['train']} & set(p['sources']))
    plan=dict(schema='scratch-experiment-plan-v1',id=OUT.name,stage='diagnostic',
        question='近期训练在可见宽度×注入对比度×背景高频纹理组合上的相对覆盖不足，是否对应两版共有漏检和实质主带残差？',
        decision_if_supported='仅当事前覆盖缺口规则及漏检/误差占比均满足，才另拟保留短/断及控制样本配额的独立训练来源同预算对照。',
        decision_if_rejected='若缺口不成立或无法解释主要残差，不重复泛化弱样本过采样；保留描述性关联，不自动训练。',
        hypothesis_evidence=[str((prior.OUT/'decision.json').relative_to(ROOT)),str((prior.OUT/'next_step_brief.json').relative_to(ROOT)),
                             'artifacts/evaluations/segformer_synthetic_faint_sampling_20261025/observations.json'],
        pipeline='detect_then_repair',teacher_is_ground_truth=False,new_real_annotations=False,historical54_role='regression_only',
        source_lineage_check='冻结四轮2284条实际生效r0/r1缓存及571训练底图；12开发来源444已有输入/hash/mask。严格区分训练与开发角色；图像原生512无缩放。',
        label_semantics='训练和R0/R1使用原可见注入真值；R2主分析只用同号主带(原truth且effect>0)，另保留全标签描述。native ignore不作正负金标准；底图旧伤未知。',
        sources=read(PARENT/'plan.json')['sources'],sources_verified_against_manifest=True,
        run_count=0,runs=[],total_updates=0,
        cache_inputs=[str(Path(p['training_manifest']).relative_to(ROOT)),str((PARENT/'masks').relative_to(ROOT)),str((PARENT/'records.json').relative_to(ROOT))],
        resources=dict(estimated_new_bytes=7_000_000,max_new_bytes=CAP,minimum_free_bytes=RESERVE,
                       cache_retention='只存每条36格汇总、摘要、标量和报告，不新增图像/mask/权重/浮点预测缓存；现有图像按条流式读取。'),
        overwrite_historical_outputs=False,
        stop_conditions=['任意输入/缓存/mask/修复hash或来源角色不一致即停','新增15MB或余量不足10GiB即停','0训练/0模型推理/0下载，不调阈值、不重测54来源'],
        scope=dict(training_jobs=2284,positive_jobs=1713,control_jobs=571,training_sources=571,development_cases=444,development_sources=12),
        measurements=dict(width='skeletonize visible binary truth; Euclidean interior EDT; width proxy at skeleton=maximum(1,2*distance-1); assign nearest skeleton value to each truth pixel',
          width_bins=WIDTH_NAMES,contrast='max(abs(injected RGB - pre-injection RGB)); same existing visibility quantity, not human perceptual contrast',
          contrast_bins=CONTRAST_NAMES,texture='pre-injection mean-RGB minus Gaussian(sigma1,kernel7,REFLECT_101), then RMS in7x7 REFLECT_101',
          texture_bins=TEXTURE_NAMES,effective_ratio='contrast / max(3,texture); descriptive proxy, not physical SNR',ratio_bins=['lt1','1to2','2to4','ge4'],
          width_caveat='digitized label-thickness proxy; not physical crack width, can be biased near ends/intersections. Both corpora use same algorithm.'),
        aggregation='Pool per-cell counts within each source, normalize by that source visible truth; then equal-source mean. Training recent4 rounds only; a source appears3 positive jobs. Report pooled counts and unique contributing sources too.',
        main_scope='r2_main; also r0,r1_matched,r0_faint,r1_faint descriptive checks; no combining overlapping scopes as independent data',
        gap_rule=dict(min_dev_fraction=.01,min_dev_sources_with_20_pixels=4,max_train_to_dev_ratio=.25,max_train_fraction=.02,
                      max_each_model_cell_recall=.5,
                      decision='Union of cells meeting all above must account for >=20% of source-macro shared misses and >=20% of source-macro residual MSE mass in BOTH models to justify drafting data intervention.',
                      rationale='Operational priority thresholds for a small descriptive audit, not significance tests; no tuning bins or thresholds after outcomes.'),
        limits=['Recent4-round exposure does not describe all previous training/pretraining.','Distribution association cannot prove background or sampling causes misses.',
                '12 repeatedly used development sources; no real-image accuracy or blind generalization claim.','Model-free audit cannot show that training these cells will help.',
                'Low-amplitude labels remain scratches even if Telea fails; do not relabel by repair error.'],
        no_automatic_training=True)
    errors=check(plan);assert not errors,errors
    references={str(PARENT/f):sha(PARENT/f) for f in ('protocol.json','records.json','pair_audit.json','frozen_selections.json')}
    references[str(MATCHED/'protocol.json')]=sha(MATCHED/'protocol.json')
    references[p['training_manifest']]=sha(p['training_manifest'])
    for src in list(m['train'])+list(p['sources'].values()):
        assert src['resize'] is False
        for key in ('clean','ignore'):
            assert sha(src[key+'_path'])==src[key+'_sha256']
            references[src[key+'_path']]=src[key+'_sha256']
    # Hashes for large active caches are already frozen in training manifest; check existence now, verify bytes during streaming.
    assert all(Path(j['versions']['r1' if j['r1'] else 'r0']['path']).is_file() for j in jobs)
    for r in rows:
        f=PARENT/'masks'/(r['case']['id']+'.npz');assert sha(f)==r['mask_file_sha256'];references[str(f)]=sha(f)
    check_result=numerical_check()
    OUT.mkdir(parents=True)
    write('equivalence_review.json',dict(equivalent_three_way_audit_found=False,
        existing_checks=['original_pixel data_verification: source crop/hash/native roles','matched renderer preflight/details: exact geometry and contrast histograms, no background or joint-width coverage',
                         'faint sampling observations: category-level tradeoffs only','20260914/19 region verifier: different images/models and classification features; not this training coverage audit'],
        reused='exact frozen training manifest,571 clean sources,active caches,444 existing development records/masks; no generated dataset'))
    write('plan.json',plan);write('reference_manifest.json',references)
    write('iteration_before_experiment.json',read(ROOT/'docs/scratch_detector_iteration.json'))
    write('policy_before_experiment.json',read(ROOT/'docs/experiment_retrospective_20261025.json'))
    dependencies=[Path(__file__),Path(prior.__file__),Path(prior.prior.__file__),Path(previous.__file__),Path(base.__file__),Path(base.render.__file__)]
    write('protocol.json',dict(created_utc=base.now(),plan_sha256=sha(OUT/'plan.json'),reference_manifest_sha256=sha(OUT/'reference_manifest.json'),
        scripts={str(f):sha(f) for f in dependencies},training_manifest=p['training_manifest'],training_sources=m['train'],development_protocol=str(PARENT/'protocol.json'),
        cell_names=CELL_NAMES,thresholds=read(PARENT/'frozen_selections.json')))
    store('protocol.sha256',sha(OUT/'protocol.json').encode('ascii'))
    write('preflight.json',dict(status='passed',errors=errors,numerical_check=check_result,active_caches_exist=2284,train_dev_sources_disjoint=True))
    print('PREPARED: all2284 recent training jobs /444 cached development cases;0 inference',flush=True)


def frozen(verify_sources=True):
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    for name in ('plan','reference_manifest'):assert sha(OUT/(name+'.json'))==p[name+'_sha256']
    for f,h in p['scripts'].items():assert sha(f)==h,f
    if verify_sources:
        for f,h in read(OUT/'reference_manifest.json').items():assert sha(f)==h,f
    train.frozen()
    return p


def desc(f,truth):
    return {key:[float(q) for q in np.percentile(value[truth],[10,50,90])] if truth.any() else None
            for key,value in f.items() if key!='cell'}


def run():
    p=frozen();cv2.setNumThreads(1);assert not (OUT/'started.json').exists()
    write('started.json',dict(utc=base.now(),script_sha256=sha(__file__),model_forwards=0))
    start=time.perf_counter();jobs=read(p['training_manifest']);sources={s['source_id']:s for s in p['training_sources']}
    pair_audit={r['key']:r for r in read(PARENT/'pair_audit.json')}
    training_rows=[];train_hist=[];ratio_hist=[];control_hist=[]
    for i,j in enumerate(jobs,1):
        version='r1' if j['r1'] else 'r0';cache=j['versions'][version];assert sha(cache['path'])==cache['sha256']
        src=sources[j['source_id']]
        clean=base.render.transformed(base.image(src['clean_path']),j)
        native=base.render.transformed(base.image(src['ignore_path'],'L')>0,j)
        assert digest(clean)==pair_audit[j['key']]['base_digest']
        with np.load(cache['path']) as z:x,y,ignore=z['image'],z['truth'],z['ignore']
        assert (digest(x),digest(y),digest(ignore))==(cache['image_digest'],cache['truth_digest'],cache['ignore_digest'])
        assert np.array_equal(np.abs(x.astype(np.int16)-clean.astype(np.int16)).max(2)>=3,y)
        assert not (y&ignore).any() and not (native&~y&~ignore).any()
        assert np.array_equal(x[~y&~ignore],clean[~y&~ignore])
        f=features(x,clean,y);h=histogram(f['cell'],y)
        assert int(h.sum())==cache['positive_pixels']
        train_hist.append(h);ratio_hist.append(np.bincount(np.searchsorted([1.,2.,4.],f['ratio'][y],side='right'),minlength=4))
        valid=~ignore if j['control'] else np.zeros_like(y)
        control_hist.append(np.bincount(np.searchsorted([2.,6.],f['texture'][valid],side='right'),minlength=3))
        training_rows.append(dict(key=j['key'],source_id=j['source_id'],group=j['group'],version=version,control=j['control'],
                                  positive_pixels=int(y.sum()),feature_quantiles=desc(f,y)))
        if i%300==0:print('TRAIN COVERAGE',i,'/2284',flush=True)
    save_npz('training_counts.npz',cells=np.array(train_hist,np.int64),ratio=np.array(ratio_hist,np.int64),controls_texture=np.array(control_hist,np.int64))
    write('training_records.json',training_rows)
    oldp=read(p['development_protocol']);original=read(PARENT/'records.json')
    rows=[];counts=[];shared=[];tp={a:[] for a in ARMS};error={a:[] for a in ARMS};initial=[];ratios=[];control_records=[]
    for i,r in enumerate(original,1):
        c=r['case'];x,clean,truth,invisible,regions=previous.inputs(c,oldp)
        with np.load(PARENT/'masks'/(c['id']+'.npz')) as z:
            assert np.array_equal(z['truth'],truth) and np.array_equal(z['invisible'],invisible)
            masks={a:z[a+'_selected'] for a in ARMS}
        errors={}
        for a in ARMS:
            assert digest(masks[a])==r['variants'][a]['selected']['mask_digest']
            repair=base.repair(x,masks[a]);assert digest(repair)==r['variants'][a]['selected']['repair_digest']
            errors[a]=base.error_map(repair,clean)
        if c['dataset']=='r0_controls':
            f=features(x,clean,truth);valid=regions['outside'];bins=np.searchsorted([2.,6.],f['texture'],side='right')
            control_records.append(dict(case=c,background_pixels=np.bincount(bins[valid],minlength=3).tolist(),
                models={a:dict(selected_pixels=np.bincount(bins[valid&masks[a]],minlength=3).tolist(),
                               repair_error_sum=np.bincount(bins[valid],weights=errors[a][valid],minlength=3).tolist()) for a in ARMS}))
            continue
        scopes=[(c['dataset'],truth)]
        if c['dataset']=='r2_withheld':
            g=prior.prior.geometry(c['source_id'],c['width']);scopes=[('r2_main',truth&(g['effect']>0)),('r2_full',truth)]
        for scope,area in scopes:
            f=features(x,clean,area);cell=f['cell'];h=histogram(cell,area)
            counts.append(h);shared.append(histogram(cell,area&~masks['control']&~masks['paired']))
            initial.append(histogram(cell,area,base.error_map(x,clean)))
            ratios.append(np.bincount(np.searchsorted([1.,2.,4.],f['ratio'][area],side='right'),minlength=4))
            for a in ARMS:
                tp[a].append(histogram(cell,area&masks[a]));error[a].append(histogram(cell,area,errors[a]))
            rows.append(dict(case=c,scope=scope,positive_pixels=int(area.sum()),feature_quantiles=desc(f,area),
                region_digest=digest(area),feature_cell_digest=digest(cell[area])))
        if i%90==0:print('DEVELOPMENT COVERAGE',i,'/444',flush=True)
    write('development_records.json',rows);write('controls.json',control_records)
    save_npz('development_counts.npz',cells=np.array(counts,np.int64),shared_miss=np.array(shared,np.int64),input_error=np.array(initial),ratio=np.array(ratios,np.int64),
        **{a+'_tp':np.array(tp[a],np.int64) for a in ARMS},**{a+'_error':np.array(error[a]) for a in ARMS})
    assert len(rows)==576 and len(control_records)==12
    write('execution.json',dict(status='complete',training_jobs=2284,training_positive_jobs=1713,training_control_jobs=571,development_cases=444,
        development_noncontrol_analysis_rows=576,overlapping_r2_scopes_not_independent=True,repair_replays=888,
        model_forwards=0,training_updates=0,downloads=0,new_images=0,float_scores_saved=False,seconds=time.perf_counter()-start))
    print('AUDIT COUNTS COMPLETE',flush=True)


def source_distribution(rows,arrays,indices):
    sids=sorted({rows[i].get('source_id',rows[i].get('case',{}).get('source_id')) for i in indices})
    result={k:[] for k in arrays};raw={k:[] for k in arrays}
    for sid in sids:
        ids=[i for i in indices if rows[i].get('source_id',rows[i].get('case',{}).get('source_id'))==sid]
        denominator=arrays['cells'][ids].sum()
        assert denominator>0
        for key,value in arrays.items():
            v=value[ids].sum(0);raw[key].append(v);result[key].append(v/denominator)
    return sids,{k:np.array(v) for k,v in result.items()},{k:np.array(v) for k,v in raw.items()}


def summarize():
    p=frozen(False);tr=read(OUT/'training_records.json');dr=read(OUT/'development_records.json')
    with np.load(OUT/'training_counts.npz') as z:ta={k:z[k] for k in ('cells','ratio')}
    with np.load(OUT/'development_counts.npz') as z:da={k:z[k] for k in z.files}
    ts,tm,rawtrain=source_distribution(tr,ta,[i for i,r in enumerate(tr) if not r['control']])
    trainshare=tm['cells'].mean(0)
    training=dict(jobs=len(tr),positive_jobs=sum(not r['control'] for r in tr),sources=len(ts),groups=dict(Counter(r['group'] for r in tr)),
                  cell_share=trainshare.tolist(),pooled_cell_pixels=ta['cells'].sum(0).tolist(),sources_with_20_pixels=(rawtrain['cells']>=20).sum(0).tolist(),
                  cell_jobs=(ta['cells']>=20).sum(0).tolist(),ratio_share=tm['ratio'].mean(0).tolist())
    scopes={name:[i for i,r in enumerate(dr) if r['scope']==name] for name in ['r0','r1_matched','r2_main','r2_full']}
    for scope,base_scope in [('r0_faint','r0'),('r1_faint','r1_matched')]:
        scopes[scope]=[i for i,r in enumerate(dr) if r['scope']==base_scope and r['case']['group'].startswith('faint_')]
    result={}
    for scope,ids in scopes.items():
        sids,mean,raw=source_distribution(dr,da,ids);h=mean['cells'].mean(0);sharedmass=mean['shared_miss'].mean(0)
        presence=(raw['cells']>=20).sum(0)
        tpmean={a:mean[a+'_tp'].mean(0) for a in ARMS};errmean={a:mean[a+'_error'].mean(0) for a in ARMS}
        recall={a:np.divide(tpmean[a],h,out=np.zeros(N),where=h>0) for a in ARMS}
        eligible=(h>=.01)&(presence>=4)&(trainshare<=.25*h)&(trainshare<=.02)
        low=eligible.copy()
        for a in ARMS:low &= recall[a]<=.5
        miss_fraction=float(sharedmass[low].sum()/sharedmass.sum())
        error_fraction={a:float(errmean[a][low].sum()/errmean[a].sum()) for a in ARMS}
        priority=miss_fraction>=.2 and all(v>=.2 for v in error_fraction.values())
        cells=[]
        for k,name in enumerate(CELL_NAMES):
            cells.append(dict(id=k,name=name,train_share=float(trainshare[k]),dev_share=float(h[k]),
                train_dev_ratio=float(trainshare[k]/h[k]) if h[k]>0 else None,dev_sources_with_20_pixels=int(presence[k]),
                train_sources_with_20_pixels=training['sources_with_20_pixels'][k],train_jobs_with_20_pixels=training['cell_jobs'][k],
                shared_miss_mass=float(sharedmass[k]),shared_miss_fraction=float(sharedmass[k]/sharedmass.sum()),
                recall={a:float(recall[a][k]) if h[k]>0 else None for a in ARMS},
                residual_mse_mass={a:float(errmean[a][k]) for a in ARMS},residual_mse_fraction={a:float(errmean[a][k]/errmean[a].sum()) for a in ARMS},
                relatively_undercovered=bool(eligible[k]),undercovered_and_missed=bool(low[k])))
        result[scope]=dict(cases=len(ids),sources=len(sids),cells=cells,ratio_share=mean['ratio'].mean(0).tolist(),
            mean_source_recall={a:float(tpmean[a].sum()) for a in ARMS},source_macro_shared_miss=float(sharedmass.sum()),
            gap_cells=[int(k) for k in np.flatnonzero(low)],coverage_only_cells=[int(k) for k in np.flatnonzero(eligible)],
            gap_shared_miss_fraction=miss_fraction,gap_residual_error_fraction=error_fraction,priority_gap=priority,
            by_source={sid:dict(recall={a:float(mean[a+'_tp'][i].sum()) for a in ARMS},shared_miss=float(mean['shared_miss'][i].sum()),
                gap_shared_miss_fraction=float(mean['shared_miss'][i,low].sum()/mean['shared_miss'][i].sum()) if mean['shared_miss'][i].sum()>0 else 0) for i,sid in enumerate(sids)})
    analysis=dict(training=training,scopes=result,cell_names=CELL_NAMES)
    write('analysis.json',analysis)
    outcome='priority_coverage_gap' if result['r2_main']['priority_gap'] else 'no_priority_coverage_gap'
    write('decision.json',dict(outcome=outcome,primary_scope='r2_main',frozen_rule_applied=True,
        training_started=False,product_default_changed=False,no_automatic_training=True,
        caveat='只判定近期四轮的相对覆盖与已有误差对应，不能证明训练因果或过去从未见过。',
        action='核查这些具体组合能否在独立训练来源可控补足，再另拟同预算对照。' if outcome=='priority_coverage_gap' else '不依据此审计重复泛化弱样本过采样；先总结现有覆盖内的漏检与监督/特征证据。'))
    print(json.dumps(dict(outcome=outcome,scopes={s:{k:v[k] for k in ('gap_cells','gap_shared_miss_fraction','gap_residual_error_fraction','priority_gap')} for s,v in result.items()}),ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run','summarize']);globals()[ap.parse_args().action]()
