"""Independent texture/width checks and full source-aggregation verification, no model."""
from __future__ import annotations
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import cv2
import numpy as np
from scipy.ndimage import convolve1d,distance_transform_edt
from skimage.morphology import skeletonize
from scripts.diagnostics import audit_scratch_coverage as e


def alternative_features(x,clean,y):
    gray=np.mean(clean.astype(np.float64),axis=2)
    kernel=np.exp(-.5*np.arange(-3,4,dtype=np.float64)**2);kernel/=kernel.sum()
    smooth=convolve1d(convolve1d(gray,kernel,axis=0,mode='mirror'),kernel,axis=1,mode='mirror')
    residual=(gray-smooth)**2
    texture=np.sqrt(np.maximum(0,convolve1d(convolve1d(residual,np.ones(7)/7,axis=0,mode='mirror'),np.ones(7)/7,axis=1,mode='mirror')))
    contrast=np.max(np.abs(x.astype(np.int32)-clean.astype(np.int32)),axis=2)
    width=np.zeros(y.shape,np.float64)
    if y.any():
        skeleton=skeletonize(y)
        # OpenCV distance transform supplies an independent interior-distance implementation.
        interior=cv2.distanceTransform(y.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        _,near=distance_transform_edt(~skeleton,return_indices=True)
        width[y]=np.maximum(1,2*interior[tuple(near[:,y])]-1)
    cell=(np.digitize(width,[2,4],right=True)*12+np.digitize(contrast,[8,16,32])*3+np.digitize(texture,[2,6])).astype(np.uint8)
    return dict(texture=texture,contrast=contrast,width=width,cell=cell)


def main():
    p=e.frozen();cv2.setNumThreads(1)
    tr=e.read(e.OUT/'training_records.json');dr=e.read(e.OUT/'development_records.json');a=e.read(e.OUT/'analysis.json')
    with np.load(e.OUT/'training_counts.npz') as z:ta={k:z[k] for k in z.files}
    with np.load(e.OUT/'development_counts.npz') as z:da={k:z[k] for k in z.files}
    assert len(tr)==2284 and len(dr)==576
    assert np.array_equal(ta['cells'].sum(1),[r['positive_pixels'] for r in tr])
    assert np.array_equal(ta['ratio'].sum(1),ta['cells'].sum(1))
    assert np.array_equal(da['cells'].sum(1),[r['positive_pixels'] for r in dr])
    assert np.array_equal(da['ratio'].sum(1),da['cells'].sum(1))
    assert np.all(da['shared_miss']>=0)
    for arm in e.ARMS:
        assert np.all(da[arm+'_tp']>=0) and np.all(da[arm+'_tp']<=da['cells'])
        assert np.all(da['shared_miss']<=da['cells']-da[arm+'_tp'])
    jobs=e.read(p['training_manifest']);sources={s['source_id']:s for s in p['training_sources']}
    # Outcome-independent bounded selection: first two jobs of every scheduled category.
    picked=[]
    for group in sorted({j['group'] for j in jobs}):picked += [i for i,j in enumerate(jobs) if j['group']==group][:2]
    max_texture_error=0.;checks=[]
    for i in picked:
        j=jobs[i];src=sources[j['source_id']]
        clean=e.base.render.transformed(e.base.image(src['clean_path']),j)
        cache=j['versions']['r1' if j['r1'] else 'r0']
        with np.load(cache['path']) as z:x,y=z['image'],z['truth']
        f=e.features(x,clean,y);g=alternative_features(x,clean,y)
        err=float(np.max(np.abs(f['texture']-g['texture'])));max_texture_error=max(err,max_texture_error)
        # Sqrt near zero amplifies sub-1e-13 box-sum roundoff; require tight energy agreement and exact bins.
        assert err<1e-6 and np.max(np.abs(f['texture']**2-g['texture']**2))<1e-9
        assert np.array_equal(f['contrast'],g['contrast'])
        assert np.allclose(f['width'],g['width'],atol=1e-5,rtol=0)
        assert np.array_equal(f['cell'][y],g['cell'][y])
        assert np.array_equal(np.bincount(g['cell'][y],minlength=36),ta['cells'][i])
        checks.append(dict(kind='train',id=j['key']))
    oldp=e.read(p['development_protocol'])
    # First case of each native source in each distinct dataset scope, irrespective of prediction.
    selected=[]
    for scope in ['r0','r1_matched','r2_main','r2_full']:
        for sid in sorted(oldp['sources']):selected.append(next(i for i,r in enumerate(dr) if r['scope']==scope and r['case']['source_id']==sid))
    for i in selected:
        row=dr[i];c=row['case'];x,clean,y,_,_=e.previous.inputs(c,oldp)
        if row['scope']=='r2_main':y &= e.prior.prior.geometry(c['source_id'],c['width'])['effect']>0
        f=e.features(x,clean,y);g=alternative_features(x,clean,y)
        err=float(np.max(np.abs(f['texture']-g['texture'])));max_texture_error=max(err,max_texture_error)
        assert err<1e-6 and np.max(np.abs(f['texture']**2-g['texture']**2))<1e-9
        assert np.array_equal(f['contrast'],g['contrast'])
        assert np.allclose(f['width'],g['width'],atol=1e-5,rtol=0)
        assert np.array_equal(f['cell'][y],g['cell'][y])
        assert e.digest(g['cell'][y])==row['feature_cell_digest'] and e.digest(y)==row['region_digest']
        assert np.array_equal(np.bincount(g['cell'][y],minlength=36),da['cells'][i])
        with np.load(e.PARENT/'masks'/(c['id']+'.npz')) as z:
            assert np.array_equal(np.bincount(g['cell'][y & ~z['control_selected'] & ~z['paired_selected']],minlength=36),da['shared_miss'][i])
            for arm in e.ARMS:
                mask=z[arm+'_selected'];assert np.array_equal(np.bincount(g['cell'][y&mask],minlength=36),da[arm+'_tp'][i])
                rep=cv2.inpaint(x,mask.astype(np.uint8)*255,3,cv2.INPAINT_TELEA) if mask.any() else x.copy();rep[~mask]=x[~mask]
                error=np.mean((rep.astype(np.float64)-clean.astype(np.float64))**2,axis=2)
                assert np.allclose(np.bincount(g['cell'][y],weights=error[y],minlength=36),da[arm+'_error'][i],atol=1e-8,rtol=0)
        checks.append(dict(kind=row['scope'],id=c['id']))
    # Rebuild all aggregate vectors independently from a straightforward source loop.
    train_vectors=[]
    for sid in sorted(sources):
        ids=[i for i,r in enumerate(tr) if r['source_id']==sid and not r['control']]
        vector=ta['cells'][ids].sum(0);train_vectors.append(vector/vector.sum())
    train_share=np.mean(train_vectors,axis=0)
    assert np.allclose(train_share,a['training']['cell_share'],rtol=0,atol=1e-12)
    for scope,result in a['scopes'].items():
        base_scope={'r0_faint':'r0','r1_faint':'r1_matched'}.get(scope,scope)
        ids=[i for i,r in enumerate(dr) if r['scope']==base_scope and (not scope.endswith('_faint') or r['case']['group'].startswith('faint_'))]
        stats=[];presence=np.zeros(36,int)
        for sid in sorted(oldp['sources']):
            si=[i for i in ids if dr[i]['case']['source_id']==sid];v={k:ar[si].sum(0) for k,ar in da.items()}
            presence += v['cells']>=20
            stats.append({k:ar/v['cells'].sum() for k,ar in v.items()})
        avg={k:np.mean([s[k] for s in stats],axis=0) for k in da}
        h=avg['cells'];low=[]
        for k,c in enumerate(result['cells']):
            assert abs(float(h[k])-c['dev_share'])<1e-12 and int(presence[k])==c['dev_sources_with_20_pixels']
            flag=h[k]>=.01 and presence[k]>=4 and train_share[k]<=.25*h[k] and train_share[k]<=.02
            for arm in e.ARMS:
                rec=avg[arm+'_tp'][k]/h[k] if h[k]>0 else 0
                if h[k]>0:assert abs(rec-c['recall'][arm])<1e-12
                flag=flag and rec<=.5
            if flag:low.append(k)
        assert low==result['gap_cells']
        missed=avg['shared_miss'][low].sum()/avg['shared_miss'].sum()
        assert abs(missed-result['gap_shared_miss_fraction'])<1e-12
        error_shares=[avg[arm+'_error'][low].sum()/avg[arm+'_error'].sum() for arm in e.ARMS]
        assert bool(missed>=.2 and all(v>=.2 for v in error_shares))==result['priority_gap']
    decision=e.read(e.OUT/'decision.json')
    assert (decision['outcome']=='priority_coverage_gap')==a['scopes']['r2_main']['priority_gap']
    e.write('verification.json',dict(status='passed',script_sha256=e.sha(__file__),all_training_count_rows=2284,all_development_count_rows=576,
        independent_feature_cases=len(checks),feature_checks=checks,max_texture_abs_error=max_texture_error,
        independent_scipy_texture=True,independent_opencv_interior_distance=True,source_aggregation_scopes=6,
        frozen_decision_recomputed=True,independent_development_repair_splits=96,model_forwards=0))
    print('VERIFIED: all count rows,64 independent feature cases,6 scope decisions',flush=True)


if __name__=='__main__':main()
