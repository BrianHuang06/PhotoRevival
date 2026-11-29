"""Read-only selected-region changes relative to the fixed prior fusion."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
OUT=ROOT/'artifacts/evaluations/context_fusion_20261116'
def main():
    pr=p.read(OUT/'repair_protocol.json');rows=[];inventory={r['id']:r for r in p.read(p.OUT/'morphology_inventory.json')};thin_counts=dict(pixels=0,fusion_tp=0,candidate_tp=0,cases=0)
    for c in pr['cases']:
        lin=pr['lineage'][c['id']];old=p.mask(lin['fusion']['mask']);new=p.mask(lin['candidate_mask']);added=new&~old;removed=old&~new
        r=dict(id=c['id'],scope=c['scope'],group=c['group'],tone=c.get('tone'),identical=bool(p.np.array_equal(old,new)),added=int(added.sum()),removed=int(removed.sum()))
        if c['group']!='real':
            v=p.mask(c['mask'] if c['scope']=='original' else c['visible']);n=~p.mask(c['alpha_support'] if c['scope']=='original' else c['support'])&p.mask(c['trusted_reference'])
            r.update(added_visible=int((added&v).sum()),removed_visible=int((removed&v).sum()),added_normal=int((added&n).sum()),removed_normal=int((removed&n).sum()))
            if c['scope']=='original':
                iv=inventory[c['id']];assert p.sha(iv['thin'])==iv['thin_sha256'];th=p.mask(iv['thin']);thin_counts['pixels']+=int(th.sum());thin_counts['cases']+=int(th.any());thin_counts['fusion_tp']+=int((th&old).sum());thin_counts['candidate_tp']+=int((th&new).sum())
        rows.append(r)
    groups={}
    for scope in ('original','expanded'):
        rr=[r for r in rows if r['scope']==scope and r['group']!='real'];groups[scope]=dict(cases=len(rr),**{k:sum(r[k] for r in rr) for k in ('identical','added','removed','added_visible','removed_visible','added_normal','removed_normal')})
    p.write(OUT/'mask_changes.json',dict(groups=groups,cases=rows,original_thin=thin_counts))
    print(groups,thin_counts,flush=True)
if __name__=='__main__':main()
