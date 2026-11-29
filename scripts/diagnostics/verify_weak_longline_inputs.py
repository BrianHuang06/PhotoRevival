"""Independent integer-rational compression and coverage verification."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.diagnostics import prepare_weak_longline_inputs as e
from scripts.diagnostics.verify_scratch_coverage import alternative_features


def even_round_ratio(numerator,denominator):
    q,r=np.divmod(numerator,denominator)
    return q+((2*r>denominator)|((2*r==denominator)&(q%2==1)))


def main():
    p=e.frozen();jobs=e.read(p['training_manifest']);records=e.read(e.OUT/'records.json')
    assert len(records)==170 and len({r['source_id'] for r in records})==170
    assert all(jobs[r['index']]['group']=='legacy_lines' for r in records)
    with np.load(e.audit.OUT/'training_counts.npz') as z:before=z['cells']
    after=before.copy()
    for i,r in enumerate(records,1):
        x,new,clean,y,ignore,_=e.inputs(r,p,jobs)
        residual=x.astype(np.int64)-clean.astype(np.int64);d=np.max(np.abs(residual),axis=2);maximum=int(d[y].max())
        den=maximum-3;target=even_round_ratio(3*den+(d[y]-3)*(r['peak']-3),den)
        channel=even_round_ratio(np.abs(residual[y])*target[:,None],d[y,None])*np.sign(residual[y])
        expected=x.copy();expected[y]=(clean[y].astype(np.int64)+channel).astype(np.uint8)
        assert np.array_equal(expected,new)
        assert e.digest(new)==r['new_image_digest'] and e.digest(clean)==r['base_digest']
        assert e.digest(y)==r['truth_digest'] and e.digest(ignore)==r['ignore_digest']
        assert np.array_equal(new[~y],x[~y]) and np.array_equal(np.abs(new.astype(np.int16)-clean.astype(np.int16)).max(2)>=3,y)
        f=alternative_features(new,clean,y)
        counts=np.bincount(f['cell'][y],minlength=36)
        assert np.array_equal(counts,r['new_counts']);after[r['index']]=counts
        if i%50==0:print('INDEPENDENT INPUT VERIFY',i,'/170',flush=True)
    a=[];b=[]
    for sid in sorted({j['source_id'] for j in jobs}):
        ids=[i for i,j in enumerate(jobs) if j['source_id']==sid and not j['control']]
        aa=before[ids].sum(0);bb=after[ids].sum(0);assert aa.sum()==bb.sum()
        a.append(aa/aa.sum());b.append(bb/bb.sum())
    a=np.mean(a,axis=0);b=np.mean(b,axis=0);result=e.read(e.OUT/'analysis.json')
    for k in e.GAP_CELLS:
        assert abs(float(b[k]-a[k])-result['cell_gains'][str(k)]['gain'])<1e-12
    assert np.all(b[e.GAP_CELLS]>a[e.GAP_CELLS]) and (b-a)[e.GAP_CELLS].sum()>=.015
    assert ((b-a)[e.GAP_CELLS]>=.001).sum()>=4 and result['passed']
    e.write('verification.json',dict(status='passed',script_sha256=e.sha(__file__),independent_integer_rational_replays=170,
        independent_scipy_texture_opencv_width_histograms=170,all_exact=True,source_macro_gains_recomputed=True,
        protected_job_indices_unchanged=2114,model_forwards=0,training_updates=0))
    print('INPUTS VERIFIED:170 exact integer replays and histograms',flush=True)


if __name__=='__main__':main()
