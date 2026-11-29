"""Independently recover R2 main truth from actual signed pixel deltas, not geometry."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scipy.ndimage import distance_transform_edt
from scripts.diagnostics import evaluate_targeted_weak_longlines as e


def main():
    p=e.train.frozen();rows=e.read(e.OUT/'records.json');a=e.read(e.OUT/'analysis.json');decision=e.read(e.OUT/'decision.json')
    aggregate={mode:{arm:{} for arm in e.ARMS} for mode in e.MODES};checked=0
    for r in rows:
        c=r['case']
        if c['dataset']!='r2_withheld':continue
        x,clean,y,_,_=e.previous.inputs(c,p)
        sign=1 if c['polarity']=='bright' else -1
        main=np.max((x.astype(np.int16)-clean.astype(np.int16))*sign,axis=2)>=3
        axis=e.geo.geometry(c['source_id'],c['width'])['axis']&main
        with np.load(e.OUT/'masks'/(c['id']+'.npz')) as z:
            for mode in e.MODES:
                for arm in e.ARMS:
                    mask=z[arm+'_'+mode];tp=mask&main
                    near=distance_transform_edt(~tp)<=1 if tp.any() else np.zeros_like(tp)
                    v=r['variants'][arm][mode]['main']
                    assert int(main.sum())==v['truth_pixels'] and int(tp.sum())==v['tp']
                    assert int((near&axis).sum())==v['axis_radius1_tp']
                    counts=aggregate[mode][arm].setdefault(c['source_id'],[0,0]);counts[0]+=int(tp.sum());counts[1]+=int(main.sum());checked+=1
    source_values={}
    for mode in e.MODES:
        source_values[mode]={}
        for arm in e.ARMS:
            values={sid:counts[0]/counts[1] for sid,counts in aggregate[mode][arm].items()}
            source_values[mode][arm]=values
            macro=float(np.mean(list(values.values())))
            assert abs(macro-a['r2_main'][mode][arm]['source_macro_recall'])<1e-12
    deltas=np.array([source_values['selected']['weak'][sid]-source_values['selected']['control'][sid] for sid in sorted(p['sources'])])
    gain=float(deltas.mean());assert abs(gain-decision['primary_effect'])<1e-12
    assert int((deltas>0).sum())==decision['improving_sources']
    plan=e.read(e.OUT/'plan.json');assert (gain>=plan['primary']['minimum_effect'])==decision['primary_pass']
    rng=np.random.default_rng(2026102602);draws=rng.integers(0,12,(5000,12));ci=np.percentile(deltas[draws].mean(1),[2.5,97.5]).tolist()
    e.write('independent_primary_verification.json',dict(status='passed',script_sha256=e.sha(__file__),signed_pixel_main_truth_checks=144,
        independent_mask_and_EDT_counts=checked,source_macro_recall_recomputed=True,primary_gain=gain,improving_sources=int((deltas>0).sum()),
        source_bootstrap_95ci_descriptive=ci,bootstrap_draws=5000,bootstrap_seed=2026102602,
        caveat='CI is conditional on12 repeated development sources; one training seed, not fresh-test or real-world significance.',model_forwards=0))
    print('PRIMARY INDEPENDENTLY VERIFIED',gain,'CI',ci,flush=True)


if __name__=='__main__':main()
