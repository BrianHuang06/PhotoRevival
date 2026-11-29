"""Complete-original-cohort snapshot while expanded repairs run; final audit remains mandatory."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import analyze_context_fusion_20261116 as a
p=a.p;OUT=a.OUT
def main():
    pr=p.read(OUT/'repair_protocol.json');inventory={r['id']:r for r in p.read(p.OUT/'morphology_inventory.json')};rows=[]
    for c in pr['cases']:
        if c['scope']!='original' or c['group']=='real':continue
        lin=pr['lineage'][c['id']];dest=OUT/'repair'/c['id'];rec=p.read(dest/'candidate.json')
        assert rec['protocol_sha256']==p.sha(OUT/'repair_protocol.json') and rec['output_sha256']==p.sha(dest/'candidate.png') and rec['input_sha256']==p.sha(c['input']) and rec['mask_sha256']==p.sha(lin['candidate_mask'])
        outputs={'candidate':p.arr(dest/'candidate.png')};masks={'candidate':p.mask(lin['candidate_mask'])}
        for arm in a.ARMS[:-1]:
            ref=lin[arm];assert p.sha(ref['output'])==ref['output_sha256'] and p.sha(ref['mask'])==ref['mask_sha256'];outputs[arm]=p.arr(ref['output']);masks[arm]=p.mask(ref['mask'])
        iv=inventory[c['id']];assert p.sha(iv['thin'])==iv['thin_sha256'];support=p.mask(c['alpha_support']);v=p.mask(c['mask']);normal=~support&p.mask(c['trusted_reference'])
        r=a.thin.compute(c,outputs,masks,p.mask(iv['thin']),normal,v,support);r['split']='assessment' if c['source'] in pr['assessment_sources'] else 'calibration';rows.append(r)
    assert len(rows)==250
    defs=dict(original250=rows,assessment=[r for r in rows if r['split']=='assessment'])
    for k in ('original250','assessment'):
        for tone in ('light','dark'):defs[k+'_'+tone]=[r for r in defs[k] if r['tone']==tone]
    groups={k:a.aggregate(rr) for k,rr in defs.items()}
    p.write(OUT/'original_cohort_snapshot.json',dict(cases=rows,groups=groups,expanded_pending=True,final_audit_pending=True))
    for k,g in groups.items():print(k,g['regions']['visible']['comparisons']['fusion']['change_pct'],g['normal_comparisons']['fusion']['change_pct'],flush=True)
if __name__=='__main__':main()
