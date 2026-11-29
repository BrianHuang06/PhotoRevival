"""Exercise original/expanded/identity metric paths before candidate repairs."""
from scripts.evaluation import analyze_context_fusion_20261116 as a
p=a.p
def main():
    rows=[]
    for root,cases in [(p.REP,p.read(p.REP/'protocol.json')['cases']),(p.OUT/'new',p.read(p.OUT/'protocol.json')['cases'])]:
        seq=[next(c for c in cases if c['group']=='materials')] if root==p.REP else [cases[0],next(c for c in cases if c['tone']=='identity')]
        for c in seq:
            d=root/c['id'];outputs={k:p.arr(d/(k+'.png')) for k in a.ARMS[:-1]};masks={k:p.mask(d/(k+'_mask.png')) for k in a.ARMS[:-1]}
            outputs['candidate']=outputs['fusion'];masks['candidate']=masks['fusion']
            visible=p.mask(c['mask'] if root==p.REP else c['visible']);support=p.mask(c['alpha_support'] if root==p.REP else c['support']);normal=~support&p.mask(c['trusted_reference'])
            r=a.thin.compute(c,outputs,masks,visible,normal,visible,support);g=a.aggregate([r]);assert g['normal']['candidate']==g['normal']['fusion']
            for z in g['regions'].values():assert z['candidate']==z['fusion'] and z['comparisons']['fusion']['change_pct']==0
            rows.append(c['id'])
    p.write(a.OUT/'analysis_implementation_check.json',dict(passed=True,cases=rows,unchanged_output_has_zero_delta=True,identity_path=True,original_and_expanded=True))
    print('METRIC_PATHS_PASSED',flush=True)
if __name__=='__main__':main()
