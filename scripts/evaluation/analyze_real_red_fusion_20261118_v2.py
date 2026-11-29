"""Independently recompute paired metrics and saved-output provenance."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import analyze_context_fusion_20261116 as agg
from scripts.training import train_real_red_fusion_20261118 as t
np=t.np;read,write,sha,arr=t.read,t.write,t.sha,t.arr
OUT=t.OUT;ARMS=('fusion','control','candidate');agg.ARMS=ARMS;agg.a.ARMS=ARMS
def mask(p):return arr(p,'L')>0

def main():
    p=read(OUT/'repair_protocol_v2.json');assert sha(__file__)==p['analysis_script_sha256']
    assert sha(ROOT/'scripts/evaluation/repair_real_red_fusion_20261118_v2.py')==p['script_sha256']
    assert sha(OUT/'protocol_v2.json')==p['detector_protocol_sha256'] and sha(OUT/'calibration.json')==p['calibration_sha256']
    for path,h in {**p['assets'],**p['shared_hashes']}.items():assert sha(path)==h,path
    inventory={r['id']:r for r in read(t.EXPAND/'morphology_inventory.json')};rows=[];real=[];fresh=reused=empty=0
    for c in p['cases']:
        lin=p['lineage'][c['id']];inp=arr(c['input']);d=OUT/'repair'/c['id'];outputs={};masks={}
        det=OUT/'detection'/c['id'];dr=read(det/'record.json');assert sha(det/'scores.npz')==dr['scores_sha256'] and dr['input_sha256']==sha(c['input'])
        with np.load(det/'scores.npz') as z:
            for arm in ARMS:
                masks[arm]=mask(lin[arm]['mask']);assert sha(lin[arm]['mask'])==lin[arm]['mask_sha256'] and np.array_equal(masks[arm],z[arm]>=p['thresholds'][arm])
                if arm=='fusion':
                    op=lin[arm]['output'];assert sha(lin[arm]['record'])==lin[arm]['record_sha256'] and sha(lin[arm]['protocol'])==lin[arm]['protocol_sha256'];assert sha(op)==lin[arm]['output_sha256']
                else:
                    rec=read(d/(arm+'.json'));op=d/(arm+'.png')
                    assert rec['protocol_sha256']==sha(OUT/'repair_protocol_v2.json') and rec['input_sha256']==sha(c['input']) and rec['mask_sha256']==lin[arm]['mask_sha256'] and rec['output_sha256']==sha(op)
                    assert rec['actual_steps'] in (0,28) and max(rec['working_size'])==1024
                    if rec['reused_from']:
                        reused+=1;assert sha(rec['reused_path'])==rec['reused_sha256'];assert np.array_equal(arr(op),arr(rec['reused_path'])) and np.array_equal(masks[arm],masks[rec['reused_from']])
                    elif rec['actual_steps']:fresh+=1
                    else:empty+=1
                outputs[arm]=arr(op);assert np.array_equal(outputs[arm][~masks[arm]],inp[~masks[arm]])
        if c['group']=='real':real.append(c['id']);continue
        if c['scope']=='original':
            v=mask(c['mask']);iv=inventory[c['id']];assert sha(iv['thin'])==iv['thin_sha256'];thin=mask(iv['thin']);support=mask(c['alpha_support']);effective=mask(c['effective_damage'])
        else:v=mask(c['visible']);thin=v;support=mask(c['support']);effective=mask(c['effective'])
        normal=~support&mask(c['trusted_reference']);r=agg.thin.compute(c,outputs,masks,thin,normal,v,support)
        r.update(scope=c['scope'],group=c['group'],split='calibration' if c['source'] in p['calibration_sources'] else 'assessment')
        er=agg.a.region_counts(effective,inp,arr(c['target']),outputs,masks)
        if er:r['regions']['all_damage']=er
        rows.append(r)
    definitions={'original250':[r for r in rows if r['scope']=='original'],'assessment':[r for r in rows if r['scope']=='original' and r['split']=='assessment'],'expanded96':[r for r in rows if r['scope']=='expanded' and r['tone']!='identity'],'identity24':[r for r in rows if r['tone']=='identity']}
    for name in ('original250','assessment','expanded96'):
        for tone in ('light','dark'):definitions[name+'_'+tone]=[r for r in definitions[name] if r['tone']==tone]
    for strength in ('low','high'):definitions['expanded_'+strength]=[r for r in definitions['expanded96'] if r['strength']==strength]
    groups={name:agg.aggregate(rr) for name,rr in definitions.items()}
    assert len(rows)==370 and len(real)==8 and fresh+reused+empty==756
    previous=read(t.old.base.BASE/'context_fusion_20261116/repair_analysis.json')['groups']
    for name in ('original250','assessment','expanded96','identity24'):
        assert abs(groups[name]['normal']['fusion']['case_mean_mae']-previous[name]['normal']['fusion']['case_mean_mae'])<1e-12
        if name!='identity24':assert abs(groups[name]['regions']['visible']['fusion']['case_mean_mse']-previous[name]['regions']['visible']['fusion']['case_mean_mse'])<1e-9
    write(OUT/'repair_analysis.json',dict(groups=groups,cases=rows,real_cases=real))
    write(OUT/'independent_verification.json',dict(passed=True,candidate_control_outputs=756,baseline_outputs=378,fresh_repairs=fresh,empty_passthroughs=empty,exact_mask_reuse=reused,hashes_verified=True,outside_masks_unchanged=True,prior_metrics_exact=True,production_changed=False))
    print('ANALYSIS_COMPLETE',flush=True)

if __name__=='__main__':main()
