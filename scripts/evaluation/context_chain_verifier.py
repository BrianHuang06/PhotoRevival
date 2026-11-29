"""Matched-data context features and directional candidate-chain ablation.

Image/geometry only at inference. No mask painting, ROI, download or SDXL.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import argparse
import copy
import hashlib
from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.morphology import skeletonize
import mixed_candidate_verifier as parent

ROOT=parent.ROOT
OUT=ROOT/'artifacts/evaluations/context_chain_verifier_20260915'
read,write,sha,image,stamp,link=parent.read,parent.write,parent.sha,parent.image,parent.stamp,parent.link
ARMS=parent.ARMS
SUFFIXES=('raw','previous_f1','previous_safe','context_f1','context_safe','chain_f1','chain_safe')
MODES=tuple(a+'_'+s for a in ARMS for s in SUFFIXES)
GATES=parent.GATES
LOW_RATIO=.25
EXTRA_NAMES=['component_log_area','component_max_span','component_fill','component_eccentricity',
             'component_skeleton_length','component_branch_density','component_endpoint_density','component_mean_width','component_log_fragments']
for distance in (2,4,8):
    EXTRA_NAMES += [f'normal_{distance}_{key}' for key in ('ridge_mean','ridge_std','step_mean','step_std','two_sided_fraction','margin_mean','margin_std')]
EXTRA_NAMES += ['graph_log_degree','neighbor_union_mean','neighbor_union_max','graph_log_component_nodes']


def moments(labels):
    yy,xx=np.nonzero(labels); ids=labels[yy,xx]; n=int(labels.max())+1
    count=np.bincount(ids,minlength=n).astype(float); safe=np.maximum(count,1)
    mx=np.bincount(ids,weights=xx,minlength=n)/safe; my=np.bincount(ids,weights=yy,minlength=n)/safe
    vx=np.maximum(0,np.bincount(ids,weights=xx*xx,minlength=n)/safe-mx*mx)
    vy=np.maximum(0,np.bincount(ids,weights=yy*yy,minlength=n)/safe-my*my)
    cov=np.bincount(ids,weights=xx*yy,minlength=n)/safe-mx*my
    theta=.5*np.arctan2(2*cov,vx-vy); eccentricity=np.sqrt((vx-vy)**2+4*cov*cov)/(vx+vy+1e-8)
    return yy,xx,ids,count,mx,my,theta,eccentricity


def sample(gray,x,y):
    h,w=gray.shape; x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
    x0=x.astype(np.int32);y0=y.astype(np.int32);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    wx=x-x0;wy=y-y0
    return gray[y0,x0]*(1-wx)*(1-wy)+gray[y0,x1]*wx*(1-wy)+gray[y1,x0]*(1-wx)*wy+gray[y1,x1]*wx*wy


def edges_for(labels,x,scale,stats=None):
    stats=moments(labels) if stats is None else stats
    yy,xx,ids,count,mx,my,theta,ecc=stats;n=len(x)
    if not n:return np.empty((0,2),np.int32)
    dx,dy=np.cos(theta),np.sin(theta)
    projected=(xx-mx[ids])*dx[ids]+(yy-my[ids])*dy[ids]
    lo=np.full(n+1,np.inf);hi=np.full(n+1,-np.inf);np.minimum.at(lo,ids,projected);np.maximum.at(hi,ids,projected)
    center=np.column_stack((mx[1:],my[1:]));directions=np.column_stack((dx[1:],dy[1:]))
    ends=np.concatenate((center+directions*lo[1:,None],center+directions*hi[1:,None]))
    eligible=(ecc[1:]>=.65)&(x[:,32]<=5.)&(np.maximum(x[:,25],x[:,26])>=3.)
    end_ids=np.tile(np.arange(n),2); use=np.flatnonzero(eligible[end_ids]);edges=set()
    if len(use)>1:
        pairs=cKDTree(ends[use]).query_pairs(r=4/scale,output_type='ndarray')
        for a,b in pairs:
            ea,eb=use[a],use[b];u,v=int(end_ids[ea]),int(end_ids[eb])
            if u==v or abs(float(directions[u]@directions[v]))<np.cos(np.deg2rad(35)):continue
            delta=ends[eb]-ends[ea];length=float(np.linalg.norm(delta))
            if length>1/scale:
                unit=delta/length
                if min(abs(float(unit@directions[u])),abs(float(unit@directions[v])))<np.cos(np.deg2rad(50)):continue
            edges.add((min(u,v),max(u,v)))
    return np.asarray(sorted(edges),np.int32).reshape(-1,2)


def context_features(gray,labels,x):
    """No clean reference, truth, label counts or image ID is accepted here."""
    n=len(x);assert x.shape==(n,37) and int(labels.max())==n
    if not n:return np.empty((0,71),np.float32),np.empty((0,2),np.int32)
    h,w=gray.shape;scale=min(256/min(h,w),512/max(h,w));g=gray.astype(np.float32)/255
    st=moments(labels); yy,xx,ids,count,mx,my,theta,ecc=st
    mask=labels>0; total,components,box,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    cs=moments(components); component_ids=np.zeros(n+1,np.int32);component_ids[ids]=components[yy,xx]
    cid=component_ids[1:]; skel=skeletonize(mask)
    neighbors=cv2.filter2D(skel.astype(np.uint8),cv2.CV_16S,np.ones((3,3),np.int16),borderType=cv2.BORDER_CONSTANT)-skel.astype(np.int16)
    lengths=np.bincount(components[skel],minlength=total);safe_length=np.maximum(lengths,1)
    branches=np.bincount(components[skel&(neighbors>2)],minlength=total)/safe_length
    endpoints=np.bincount(components[skel&(neighbors==1)],minlength=total)/safe_length
    distance=cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),cv2.DIST_L2,3)[1:-1,1:-1]
    widths=np.bincount(components[mask],weights=2*distance[mask]*scale,minlength=total)/np.maximum(box[:,cv2.CC_STAT_AREA],1)
    member=np.bincount(cid,minlength=total);area=box[:,cv2.CC_STAT_AREA];bw=box[:,cv2.CC_STAT_WIDTH];bh=box[:,cv2.CC_STAT_HEIGHT]
    extras=[np.log1p(area[cid]*scale**2),np.maximum(bw,bh)[cid]*scale,area[cid]/np.maximum(bw[cid]*bh[cid],1),
            cs[-1][cid],lengths[cid]*scale,branches[cid],endpoints[cid],widths[cid],np.log1p(member[cid])]
    nx,ny=-np.sin(theta[ids]),np.cos(theta[ids]);center=g[yy,xx]
    def avg(values):return np.bincount(ids,weights=values,minlength=n+1)[1:]/np.maximum(count[1:],1)
    def mean_std(values):
        mean=avg(values);return [mean,np.sqrt(np.maximum(0,avg(values*values)-mean*mean))]
    for offset in (2,4,8):
        left=sample(g,xx+offset/scale*nx,yy+offset/scale*ny);right=sample(g,xx-offset/scale*nx,yy-offset/scale*ny)
        a,b=center-left,center-right;agreement=(a*b>0)&(np.minimum(np.abs(a),np.abs(b))>=1/255)
        ridge=np.abs(center-(left+right)/2);step=np.abs(left-right)
        margin=np.where(agreement,np.minimum(np.abs(a),np.abs(b)),-np.minimum(np.abs(a),np.abs(b)))
        extras+=mean_std(ridge)+mean_std(step)+[avg(agreement.astype(float))]+mean_std(margin)
    edges=edges_for(labels,x,scale,st);degree=np.zeros(n);neighbor_sum=np.zeros(n);neighbor_max=np.zeros(n)
    if len(edges):
        u,v=edges.T
        for a,b in ((u,v),(v,u)):
            np.add.at(degree,a,1);np.add.at(neighbor_sum,a,x[b,10]);np.maximum.at(neighbor_max,a,x[b,10])
        graph=csr_matrix((np.ones(2*len(edges)),(np.r_[u,v],np.r_[v,u])),shape=(n,n))
        _,groups=connected_components(graph,directed=False);component_nodes=np.bincount(groups)[groups]
    else:component_nodes=np.ones(n)
    extras += [np.log1p(degree),neighbor_sum/np.maximum(degree,1),neighbor_max,np.log1p(component_nodes)]
    assert len(extras)==len(EXTRA_NAMES)==34
    extended=np.column_stack((x,*extras)).astype(np.float32);assert np.isfinite(extended).all()
    return extended,edges


def kept(scores,edges,threshold,chain=False):
    seeds=scores>=threshold
    if not chain or not len(edges):return seeds
    eligible=scores>=threshold*LOW_RATIO;keep=seeds.copy();adj=[[] for _ in scores]
    for u,v in edges:adj[u].append(v);adj[v].append(u)
    queue=list(np.flatnonzero(seeds));i=0
    while i<len(queue):
        u=queue[i];i+=1
        for v in adj[u]:
            if eligible[v] and not keep[v]:keep[v]=True;queue.append(v)
    assert np.all(keep[seeds]) and not np.any(keep&~eligible)
    return keep


def self_check():
    labels=np.zeros((256,256),np.int32);labels[126:129,32:96]=1;labels[126:129,96:160]=2;labels[126:129,163:224]=3
    x=np.zeros((3,37),np.float32);x[:,25]=64;x[:,26]=3;x[:,32]=3
    ridge=np.full_like(labels,80,np.uint8);ridge[126:129,:]=200
    step=np.full_like(labels,80,np.uint8);step[:128,:]=200
    rx,edges=context_features(ridge,labels,x);sx,_=context_features(step,labels,x)
    assert {tuple(e) for e in edges}=={(0,1),(1,2)}
    assert np.all(rx[:,37+EXTRA_NAMES.index('normal_4_ridge_mean')]>sx[:,37+EXTRA_NAMES.index('normal_4_ridge_mean')])
    assert np.all(rx[:,37+EXTRA_NAMES.index('normal_4_step_mean')]<sx[:,37+EXTRA_NAMES.index('normal_4_step_mean')])
    inv,_=context_features(255-ridge,labels,x);np.testing.assert_allclose(rx[:,37:],inv[:,37:],atol=1e-6)
    np.testing.assert_array_equal(kept(np.array([.8,.15,.02]),edges,.4,True),[True,True,False])
    np.testing.assert_array_equal(kept(np.array([.8,.15,.02]),edges,.4,False),[True,False,False])
    np.testing.assert_array_equal(kept(np.array([.8,.15,.02]),np.empty((0,2),int),.4,True),[True,False,False])
    z,e=context_features(np.zeros((16,16),np.uint8),np.zeros((16,16),np.int32),np.empty((0,37),np.float32));assert z.shape==(0,71) and e.shape==(0,2)
    return dict(status='passed',checks=['ridge_vs_step','gray_inversion_extra_features','adjacent_and_short_gap_aligned_edges','weak_chain_retention','isolated_weak_rejection','empty_candidates'])


def prepare():
    checks=self_check();assert not OUT.exists(),'Preserve existing experiment'
    pp=read(parent.OUT/'protocol.json');parent.verify(pp);assert read(parent.OUT/'audit.json')['status']=='passed'
    jobs=copy.deepcopy(pp['jobs']);evaluation=copy.deepcopy(pp['evaluation'])
    deps=[Path(__file__),Path(parent.__file__),Path(parent.previous.__file__),Path(parent.mixed.__file__),Path(parent.mixed.old.__file__),
          Path(parent.detector.__file__),parent.detector.CHECKPOINT,parent.detector.MODEL_DIR/'detection_models/networks.py',parent.detector.MODEL_DIR/'detection_models/antialiasing.py',
          parent.OUT/'protocol.json',parent.OUT/'selection.json',parent.OUT/'audit.json',parent.OUT/'records.json',parent.OUT/'feature_records.json',parent.OUT/'feature_names.json',
          Path(read(parent.OUT/'selection.json')['model']['path'])]
    for arm in ARMS:
        runtime=read(parent.mixed.OUT/arm/'runtime.json');deps += [parent.mixed.OUT/arm/'runtime.json',Path(runtime['checkpoint']['path'])]
    for r in read(parent.OUT/'feature_records.json'):deps.append(Path(r['file']['path']))
    for r in read(parent.OUT/'records.json'):
        for arm in ARMS:
            deps.append(Path(r['regions'][arm]['path']))
            for suffix in ('raw','balanced','thin_safe'):deps.append(parent.OUT/r['outputs'][arm+'_'+suffix]['mask_path'])
    OUT.mkdir(parents=True)
    p=dict(experiment=OUT.name,jobs=jobs,evaluation=evaluation,modes=list(MODES),dependencies={str(f):sha(f) for f in deps},
        source_selection=pp['selection'],classifier=pp['classifier'],feature_names=read(parent.OUT/'feature_names.json')+EXTRA_NAMES,
        design='Same A backbone, 64 training/16 calibration sources, images, 120-tree classifier and weights as parent. Add 34 image-only features; same classifier/gates transfer to mixed B.',
        context='Whole candidate-component geometry, skeleton branching, bilateral cross-sections at 2/4/8 network pixels along fragment normal, and aligned neighbor geometry/confidence.',
        graph=dict(max_endpoint_gap_network_px=4,min_eccentricity=.65,max_width_network_px=5,min_span_network_px=3,max_direction_angle_deg=35,max_gap_alignment_angle_deg=50,
                   hysteresis='High-score fragments seed graph flood through nodes with score >= high threshold * 0.25; original candidate pixels only, gaps are not painted',low_ratio=LOW_RATIO),
        thresholds=dict(grid=list(GATES),f1='Maximize pooled calibration synthetic F1, ties choose smaller threshold',
                        safe=pp['thresholds']['thin_safe'],two_independent_selections='Context-only and graph hysteresis each select F1 and safe thresholds on the same calibration set, before evaluation'),
        evaluation_notes=['All images are previously viewed development data','Source controls and unmodified target pixels are weak negatives',
                          'Graph propagation can also preserve normal contours and branches','No manual labels or ROI used','Filtering never adds missing first-stage pixels','No SDXL restoration',
                          'Largest connected known-line fragment metric normalized by largest connected truth fragment; not whole-image restoration quality'])
    shutil.copyfile(__file__,OUT/'experiment_script_snapshot.py');write(OUT/'protocol.json',p);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    write(OUT/'self_check.json',checks);write(OUT/'status.json',dict(status='prepared'));print(dict(self_check=checks,features=71,training_images=192,calibration_images=96,evaluation_images=205),flush=True)


def verify(p):
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for f,d in p['dependencies'].items():assert sha(f)==d,f'Frozen dependency changed: {f}'
    seen=set()
    for r in [j['row'] for j in p['jobs']]+p['evaluation']:
        for f in r['files'].values():
            if f['path'] not in seen:assert sha(f['path'])==f['sha256'];seen.add(f['path'])


def extract():
    import torch
    import psutil
    p=read(OUT/'protocol.json');verify(p);assert read(OUT/'status.json')['status']=='prepared'
    torch.set_num_threads(4);cv2.setNumThreads(1);model=parent.load_model('mixed');started=time.perf_counter();peak=0;records=[]
    (OUT/'features').mkdir();old=read(parent.OUT/'feature_records.json')
    for i,(job,r) in enumerate(zip(p['jobs'],old)):
        assert job['id']==r['id'];gray,truth,ignore,layers=parent.load_job(job);first,second=parent.previous.predict(model,gray)
        assert np.isfinite(first).all() and np.isfinite(second).all()
        baseline=np.maximum(first,second)>=.4;x,labels,names=parent.previous.features(gray,first,second,baseline)
        with np.load(r['file']['path']) as z:d={k:z[k].copy() for k in z.files}
        np.testing.assert_array_equal(x,d['x']);tp,fp=parent.previous.region_counts(labels,truth,ignore)
        np.testing.assert_array_equal(tp,d['tp']);np.testing.assert_array_equal(fp,d['fp'])
        extended,edges=context_features(gray,labels,x);file=OUT/'features'/f'{job["id"]}.npz'
        np.savez_compressed(file,x=extended,labels=labels,edges=edges,tp=tp,fp=fp,line_counts=d['line_counts'],line_totals=d['line_totals'])
        row=copy.deepcopy(r);row['file']=stamp(file);row['edges']=len(edges);records.append(row);peak=max(peak,psutil.Process().memory_info().rss)
        if i==0 or (i+1)%16==0 or i+1==len(old):
            write(OUT/'feature_records.json',records);write(OUT/'status.json',dict(status='extracting',part='train_calibration',completed=i+1,total=len(old)))
            print(f'Context features {i+1}/{len(old)}; {time.perf_counter()-started:.1f}s',flush=True)
    parent.detector._load_model.cache_clear();del model
    cached=[];lookup={r['sample_id']:r for r in read(parent.OUT/'records.json')}
    for arm in ARMS:
        for i,row in enumerate(p['evaluation']):
            sid=row['sample_id'];r=lookup[sid];source=r['regions'][arm]
            with np.load(source['path']) as z:x=z['x'];labels=z['labels']
            baseline=image(parent.OUT/r['outputs'][arm+'_raw']['mask_path'])>0;np.testing.assert_array_equal(labels>0,baseline)
            gray=image(row['files']['input']['path']);extended,edges=context_features(gray,labels,x)
            file=OUT/'features'/f'{sid}_{arm}.npz';np.savez_compressed(file,x=extended,edges=edges)
            cached.append(dict(sample_id=sid,arm=arm,file=stamp(file),source=source,edges=len(edges)));peak=max(peak,psutil.Process().memory_info().rss)
            if i==0 or (i+1)%30==0 or i+1==len(p['evaluation']):
                write(OUT/'evaluation_features.json',cached);write(OUT/'status.json',dict(status='extracting',part=arm,completed=i+1,total=len(p['evaluation'])))
                print(f'Cached context {arm} {i+1}/205; {time.perf_counter()-started:.1f}s',flush=True)
    write(OUT/'feature_runtime.json',dict(seconds=time.perf_counter()-started,train_calibration_images=288,cached_evaluation_inputs=410,backbone_forward_images=288,peak_rss_bytes=peak,gpu_used=False))
    write(OUT/'status.json',dict(status='features_complete'))


def curves_for(cal,arrays,chain):
    curves={}
    for threshold in GATES:
        result={}
        for kind in parent.CAL_KINDS:
            tp=fp=truth=n90=0
            for r in cal:
                if r['kind']!=kind:continue
                d=arrays[r['id']];keep=kept(d['scores'],d['edges'],threshold,chain)
                tp+=int(d['tp'][keep].sum());fp+=int(d['fp'][keep].sum());truth+=r['truth_pixels']
                n90+=int(np.count_nonzero(d['line_counts'][:,keep].sum(axis=1)/np.maximum(d['line_totals'],1)>=.9))
            result[kind]=parent.previous.totals(tp,fp,truth);result[kind]['lines_90pct']=n90
        result['all']=parent.previous.totals(sum(v['tp'] for v in result.values()),sum(v['fp'] for v in result.values()),sum(v['tp']+v['fn'] for v in result.values()))
        curves[str(threshold)]=result
    return curves


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    p=read(OUT/'protocol.json');verify(p);assert read(OUT/'status.json')['status']=='features_complete'
    rows=read(OUT/'feature_records.json');xs=[];ys=[];ws=[];cal=[];arrays={}
    for r in rows:
        assert sha(r['file']['path'])==r['file']['sha256']
        with np.load(r['file']['path']) as z:d={k:z[k].copy() for k in z.files if k!='labels'}
        if r['split']=='calibration':cal.append(r);arrays[r['id']]=d;continue
        norm=max(float((d['tp']+d['fp']).sum()),1.)/1000
        for label,key in ((1,'tp'),(0,'fp')):
            valid=d[key]>0;xs.append(d['x'][valid]);ys.append(np.full(int(valid.sum()),label,np.int64));ws.append(d[key][valid]/norm)
    x,y,w=np.concatenate(xs),np.concatenate(ys),np.concatenate(ws);assert x.shape[1]==71 and np.isfinite(x).all()
    config={k:v for k,v in p['classifier'].items() if k in ('max_iter','max_leaf_nodes','learning_rate','min_samples_leaf','l2_regularization','max_bins','early_stopping','random_state')}
    model=HistGradientBoostingClassifier(**config);started=time.perf_counter();model.fit(x,y,sample_weight=w)
    for d in arrays.values():d['scores']=model.predict_proba(d['x'])[:,1] if len(d['x']) else np.zeros(0)
    curves={name:curves_for(cal,arrays,is_chain) for name,is_chain in [('context',False),('chain',True)]};selected={}
    for name,c in curves.items():
        selected[name+'_f1']=max(GATES,key=lambda t:(c[str(t)]['all']['f1'],-t))
        selected[name+'_safe']=max(t for t in GATES if parent.feasible(c[str(t)],c['0.0']))
    file=OUT/'context_classifier.joblib';joblib.dump(model,file,compress=3)
    cp=OUT/'calibration_scores.npz';np.savez_compressed(cp,**{r['id']:arrays[r['id']]['scores'] for r in cal})
    s=dict(thresholds=selected,curves=curves,model=stamp(file),calibration_scores=stamp(cp),feature_records=stamp(OUT/'feature_records.json'),
           protocol_sha256=sha(OUT/'protocol.json'),selected_without_evaluation=True)
    write(OUT/'selection.json',s);(OUT/'selection.sha256').write_text(sha(OUT/'selection.json'),encoding='ascii')
    write(OUT/'training_runtime.json',dict(seconds=time.perf_counter()-started,features=71,training_rows=len(y),model_bytes=file.stat().st_size,gpu_used=False))
    write(OUT/'status.json',dict(status='trained'));print(selected,flush=True)


def largest(binary):
    if not binary.any():return 0
    _,_,stats,_=cv2.connectedComponentsWithStats(binary.astype(np.uint8),8)
    return int(stats[1:,cv2.CC_STAT_AREA].max())


def score(mask,row,baseline):
    stats=parent.mixed.score(mask.astype(np.uint8)*255,row)
    stats.update(removed_candidate_pixels=int((baseline&~mask).sum()),baseline_candidate_pixels=int(baseline.sum()))
    if row['kind']=='new_lines':
        truth=image(row['files']['truth']['path'])>0
        with np.load(row['files']['segments']['path']) as z:layers=z['layers']
        ratios=[largest(mask&part&truth)/max(largest(part&truth),1) for part in layers]
        stats.update(connected_line_ratios=ratios,connected_line_ratio_sum=sum(ratios),connected_lines_90pct=sum(v>=.9 for v in ratios))
    return stats


def evaluate():
    import joblib
    import psutil
    p=read(OUT/'protocol.json');verify(p);assert read(OUT/'status.json')['status']=='trained'
    s=read(OUT/'selection.json');assert sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip();assert sha(s['model']['path'])==s['model']['sha256']
    model=joblib.load(s['model']['path']);old={r['sample_id']:r for r in read(parent.OUT/'records.json')}
    cache={(r['sample_id'],r['arm']):r for r in read(OUT/'evaluation_features.json')}
    for d in ('inputs','masks','region_scores'):(OUT/d).mkdir()
    records=[];started=time.perf_counter();peak=0
    for i,row in enumerate(p['evaluation']):
        sid=row['sample_id'];outputs={};region_files={}
        for arm in ARMS:
            baseline=image(parent.OUT/old[sid]['outputs'][arm+'_raw']['mask_path'])>0
            c=cache[sid,arm];assert sha(c['file']['path'])==c['file']['sha256']
            with np.load(c['file']['path']) as z:x=z['x'];edges=z['edges']
            with np.load(c['source']['path']) as z:labels=z['labels']
            scores=model.predict_proba(x)[:,1] if len(x) else np.zeros(0);assert np.isfinite(scores).all()
            f=OUT/'region_scores'/f'{sid}_{arm}.npz';np.savez_compressed(f,scores=scores);region_files[arm]=stamp(f)
            for suffix in SUFFIXES:
                mode=arm+'_'+suffix;target=OUT/'masks'/f'{sid}_{mode}.png';reused=suffix in ('raw','previous_f1','previous_safe')
                if reused:
                    ref={'raw':'raw','previous_f1':'balanced','previous_safe':'thin_safe'}[suffix];link(parent.OUT/old[sid]['outputs'][arm+'_'+ref]['mask_path'],target);mask=image(target)>0
                else:
                    selected=kept(scores,edges,s['thresholds'][suffix],suffix.startswith('chain'))
                    mask=baseline&np.r_[False,selected][labels];Image.fromarray(mask.astype(np.uint8)*255).save(target)
                assert not np.any(mask&~baseline)
                outputs[mode]=dict(mask_path=str(target.relative_to(OUT)),mask_sha256=sha(target),scores=score(mask,row,baseline),reused=reused)
        link(row['files']['input']['path'],OUT/'inputs'/f'{sid}.png')
        records.append(dict(sample_id=sid,source_id=row['source_id'],kind=row['kind'],width_class=row.get('width_class'),polarity=row.get('polarity'),outputs=outputs,region_scores=region_files))
        peak=max(peak,psutil.Process().memory_info().rss)
        if i==0 or (i+1)%15==0 or i+1==len(p['evaluation']):
            write(OUT/'records.json',records);write(OUT/'status.json',dict(status='evaluating',completed=i+1,total=205));print(f'Fixed evaluation {i+1}/205; {time.perf_counter()-started:.1f}s',flush=True)
    write(OUT/'evaluation_runtime.json',dict(seconds=time.perf_counter()-started,images=205,masks=2870,reused_masks=1230,backbone_forward_images=0,peak_rss_bytes=peak,gpu_used=False))
    write(OUT/'status.json',dict(status='complete'));print('Evaluation complete.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('self_check','prepare','extract','train','evaluate'))
    a=parser.parse_args().action;result=globals()[a]()
    if result is not None:print(result,flush=True)
