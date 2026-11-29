"""Independent saved-pixel verification, original and expanded cohorts kept separate."""
import sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import analyze_thin_expansion_20261116_v2 as thin
a=thin.a;p=a.p;np=a.np
OUT=p.ROOT/'artifacts/evaluations/context_fusion_20261116'
ARMS=('current','eomt','fusion','candidate');a.ARMS=ARMS

def bootstrap(rows,value,comparator):
    sources=sorted({r['source'] for r in rows})
    if len(sources)<2:return None
    values=np.array([[sum(value(r,comparator) for r in rows if r['source']==s),sum(value(r,'candidate') for r in rows if r['source']==s),sum(r['source']==s for r in rows)] for s in sources])
    draw=values[np.random.default_rng(20261116).integers(0,len(sources),(10000,len(sources)))].sum(1)
    return dict(sources=len(sources),difference95=np.quantile((draw[:,1]-draw[:,0])/draw[:,2],[.025,.975]).tolist(),relative_pct95=np.quantile(100*(draw[:,1]/draw[:,0]-1),[.025,.975]).tolist() if (draw[:,0]>0).all() else None)

def aggregate(rows):
    result=dict(cases=len(rows),sources=len({r['source'] for r in rows}),regions={},normal={})
    for arm in ARMS:
        n=sum(r['normal_pixels'] for r in rows);z={k:sum(r['normal'][arm][k] for r in rows) for k in rows[0]['normal'][arm]}
        result['normal'][arm]=dict(**z,pixels=n,fpr=z['fp']/n,case_mean_mae=float(np.mean([r['normal'][arm]['absolute_error_sum']/(3*r['normal_pixels']) for r in rows])))
    result['normal_comparisons']={}
    for other in ARMS[:-1]:
        old=result['normal'][other]['case_mean_mae'];new=result['normal']['candidate']['case_mean_mae']
        result['normal_comparisons'][other]=dict(change_pct=100*(new/old-1) if old else None,bootstrap=bootstrap(rows,lambda r,arm:r['normal'][arm]['absolute_error_sum']/(3*r['normal_pixels']),other))
    for region in sorted({k for r in rows for k in r['regions']}):
        rr=[r for r in rows if region in r['regions']];n=sum(r['regions'][region]['pixels'] for r in rr)
        def metric(r,arm):z=r['regions'][region];return z[arm]['sse']/(3*z['pixels'])
        g=dict(cases=len(rr),sources=len({r['source'] for r in rr}),pixels=n,input_case_mean_mse=float(np.mean([r['regions'][region]['input_sse']/(3*r['regions'][region]['pixels']) for r in rr])),comparisons={})
        for arm in ARMS:
            z={k:sum(r['regions'][region][arm][k] for r in rr) for k in ('tp','sse','missed','missed_residual','selected_residual','below24')}
            g[arm]=dict(**z,recall=z['tp']/n,mse=z['sse']/(3*n),case_mean_mse=float(np.mean([metric(r,arm) for r in rr])),case_mean_recall=float(np.mean([r['regions'][region][arm]['tp']/r['regions'][region]['pixels'] for r in rr])))
        for other in ARMS[:-1]:
            cnt=Counter()
            for r in rr:
                z=r['regions'][region];dm=z['candidate']['sse']-z[other]['sse'];nm=r['normal']['candidate']['absolute_error_sum']-r['normal'][other]['absolute_error_sum']
                cnt['damage_better' if dm<0 else 'damage_worse' if dm>0 else 'damage_equal']+=1
                cnt['normal_better' if nm<0 else 'normal_worse' if nm>0 else 'normal_equal']+=1;cnt['both_no_worse']+=int(dm<=0 and nm<=0)
            old=g[other]['case_mean_mse'];new=g['candidate']['case_mean_mse']
            g['comparisons'][other]=dict(change_pct=100*(new/old-1) if old else None,counts=dict(cnt),bootstrap_mse=bootstrap(rr,metric,other),bootstrap_recall=bootstrap(rr,lambda r,arm:r['regions'][region][arm]['tp']/r['regions'][region]['pixels'],other))
        result['regions'][region]=g
    return result

def main():
    protocol=p.read(OUT/'repair_protocol.json');assert p.sha(__file__)==protocol['analysis_script_sha256'];assert p.read(OUT/'repair_complete.json')['inference_complete']
    assert p.sha(ROOT/'scripts/evaluation/repair_context_fusion_20261116.py')==protocol['script_sha256']
    assert p.sha(OUT/'protocol_v2.json')==protocol['detector_protocol_sha256'] and p.sha(OUT/'calibration.json')==protocol['calibration_sha256']
    for path,h in {**protocol['assets'],**protocol['shared_hashes']}.items():assert p.sha(path)==h,path
    inventory={r['id']:r for r in p.read(p.OUT/'morphology_inventory.json')};rows=[];real=[];fresh=empty=reused=0
    thresholds=p.read(OUT/'calibration.json')['thresholds']
    for c in protocol['cases']:
        lin=protocol['lineage'][c['id']];d=OUT/'repair'/c['id'];rec=p.read(d/'candidate.json');assert rec['protocol_sha256']==p.sha(OUT/'repair_protocol.json') and rec['input_sha256']==p.sha(c['input']) and rec['output_sha256']==p.sha(d/'candidate.png') and rec['mask_sha256']==p.sha(lin['candidate_mask'])
        assert rec['actual_steps'] in (0,28) and max(rec['working_size'])==1024
        reused+=int(rec['reused_from'] is not None);fresh+=int(rec['reused_from'] is None and rec['actual_steps']==28);empty+=int(rec['reused_from'] is None and rec['actual_steps']==0)
        outputs={'candidate':p.arr(d/'candidate.png')};masks={'candidate':p.mask(lin['candidate_mask'])};inp=p.arr(c['input'])
        for arm in ARMS[:-1]:
            br=lin[arm];assert p.sha(br['output'])==br['output_sha256'] and p.sha(br['mask'])==br['mask_sha256'] and p.sha(br['record'])==br['record_sha256'] and p.sha(br['protocol'])==br['protocol_sha256']
            outputs[arm]=p.arr(br['output']);masks[arm]=p.mask(br['mask'])
        if rec['reused_from']:
            arm=rec['reused_from'];assert rec['reuse_lineage']==lin[arm] and np.array_equal(outputs['candidate'],outputs[arm]) and np.array_equal(masks['candidate'],masks[arm])
        det=OUT/'detection'/c['id'];dr=p.read(det/'record.json');assert p.sha(det/'record.json')==lin['detection_record_sha256'] and p.sha(det/'scores.npz')==dr['scores_sha256']
        assert dr['input_sha256']==p.sha(c['input']) and dr['protocol_sha256']==protocol['detector_protocol_sha256']
        with np.load(det/'scores.npz') as z:
            for arm in ARMS:assert np.array_equal(masks[arm],z[arm]>=thresholds[arm]),(c['id'],arm)
        for arm in ARMS:assert np.array_equal(outputs[arm][~masks[arm]],inp[~masks[arm]])
        if c['group']=='real':real.append(c['id']);continue
        if c['scope']=='original':
            v=p.mask(c['mask']);iv=inventory[c['id']];assert p.sha(iv['thin'])==iv['thin_sha256'];th=p.mask(iv['thin']);support=p.mask(c['alpha_support']);effective=p.mask(c['effective_damage'])
        else:v=p.mask(c['visible']);th=v;support=p.mask(c['support']);effective=p.mask(c['effective'])
        normal=~support&p.mask(c['trusted_reference']);r=thin.compute(c,outputs,masks,th,normal,v,support)
        r.update(scope=c['scope'],group=c['group'],split='calibration' if c['source'] in protocol['calibration_sources'] else 'assessment')
        er=a.region_counts(effective,inp,p.arr(c['target']),outputs,masks)
        if er:r['regions']['all_damage']=er
        rows.append(r)
    definitions={
        'original250':[r for r in rows if r['scope']=='original'],
        'assessment':[r for r in rows if r['scope']=='original' and r['split']=='assessment'],
        'expanded96':[r for r in rows if r['scope']=='expanded' and r['tone']!='identity'],
        'identity24':[r for r in rows if r['tone']=='identity']}
    for name in ('original250','assessment','expanded96'):
        for tone in ('light','dark'):definitions[name+'_'+tone]=[r for r in definitions[name] if r['tone']==tone]
    for strength in ('low','high'):definitions['expanded_'+strength]=[r for r in definitions['expanded96'] if r['strength']==strength]
    groups={name:aggregate(rr) for name,rr in definitions.items()}
    assert len(rows)==370 and len(real)==8 and fresh+empty+reused==378
    p.write(OUT/'repair_analysis.json',dict(groups=groups,cases=rows,real_cases=real))
    # Reproduce previous primary means independently before interpreting candidate.
    previous=p.read(p.OUT/'new_analysis.json')['groups']['all_damage'];prior=p.read(p.OUT/'existing_analysis.json')['groups']['all']
    for name,ref in [('expanded96',previous),('original250',prior)]:
        for arm in ARMS[:-1]:
            for region in ('visible','thin'):
                assert abs(groups[name]['regions'][region][arm]['case_mean_mse']-ref['regions'][region][arm]['case_mean_mse'])<1e-9
            assert abs(groups[name]['normal'][arm]['case_mean_mae']-ref['normal'][arm]['case_mean_mae'])<1e-12
    p.write(OUT/'independent_verification.json',dict(passed=True,candidate_outputs=378,baseline_outputs=1134,fresh_repairs=fresh,empty_passthroughs=empty,exact_mask_reuse=reused,all_hashes=True,all_masks_rethresholded=True,outside_masks_unchanged=True,prior_metrics_exact=True,production_changed=False))
    print('CONTEXT_ANALYSIS_COMPLETE',flush=True)

if __name__=='__main__':main()
