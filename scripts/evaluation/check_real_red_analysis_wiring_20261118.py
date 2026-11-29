"""Small scoring integration check, no model selection or full-set claims."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import analyze_real_red_fusion_20261118_v2 as a
OUT=a.OUT;p=a.read(OUT/'repair_protocol_v2.json');cid='material_tex037_v00_light';c=next(c for c in p['cases'] if c['id']==cid)
lin=p['lineage'][cid];outputs={arm:a.arr(lin[arm]['output'] if arm=='fusion' else OUT/'repair'/cid/(arm+'.png')) for arm in a.ARMS};masks={arm:a.mask(lin[arm]['mask']) for arm in a.ARMS}
inventory={r['id']:r for r in a.read(a.t.EXPAND/'morphology_inventory.json')};v=a.mask(c['mask']);thin=a.mask(inventory[cid]['thin']);support=a.mask(c['alpha_support']);normal=~support&a.mask(c['trusted_reference'])
r=a.agg.thin.compute(c,outputs,masks,thin,normal,v,support)
ref=next(r for r in a.read(a.t.old.base.BASE/'context_fusion_20261116/repair_analysis.json')['cases'] if r['id']==cid)
for region in r['regions']:
    assert r['regions'][region]['pixels']==ref['regions'][region]['pixels']
    assert r['regions'][region]['fusion']==ref['regions'][region]['fusion']
assert r['normal']['fusion']==ref['normal']['fusion']
g=a.agg.aggregate([r]);assert set(g['normal'])==set(a.ARMS)
a.write(OUT/'scoring_implementation_check.json',dict(passed=True,case=cid,baseline_region_counts_sse_normal_exact=True,three_arm_aggregation=True,full_evaluation=False,not_for_model_selection=True))
print('SCORING_IMPLEMENTATION_CHECK_PASSED')
