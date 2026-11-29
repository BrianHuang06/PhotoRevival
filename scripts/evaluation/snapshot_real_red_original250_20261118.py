"""Read the completed original250 cohort while expanded inference continues. No selection/tuning."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/real_red_fusion_20261118';ARMS=('fusion','control','candidate')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arr(p,mode='RGB'):return np.asarray(Image.open(p).convert(mode))
p=read(OUT/'repair_protocol_v2.json');cases=[c for c in p['cases'] if c['scope']=='original' and c['group']!='real'];assert len(cases)==250
assert all((OUT/'repair'/c['id']/'candidate.json').exists() for c in cases)
rows=[]
for c in cases:
    target=arr(c['target']);visible=arr(c['mask'],'L')>0;normal=(arr(c['alpha_support'],'L')==0)&(arr(c['trusted_reference'],'L')>0)
    r=dict(id=c['id'],source=c['source'],tone=c['tone'],split='calibration' if c['source'] in p['calibration_sources'] else 'assessment')
    for arm in ARMS:
        if arm=='fusion':path=p['lineage'][c['id']]['fusion']['output'];assert sha(path)==p['lineage'][c['id']]['fusion']['output_sha256']
        else:
            path=OUT/'repair'/c['id']/(arm+'.png');rec=read(path.with_suffix('.json'));assert sha(path)==rec['output_sha256'] and rec['protocol_sha256']==sha(OUT/'repair_protocol_v2.json')
        out=arr(path);diff=out.astype('float64')-target
        r[arm]=dict(visible_mse=float(np.square(diff[visible]).mean()),normal_mae=float(np.abs(diff[normal]).mean()))
    rows.append(r)
groups={}
for group,rr in [('original250',rows),('assessment',[r for r in rows if r['split']=='assessment']),('light',[r for r in rows if r['tone']=='light']),('dark',[r for r in rows if r['tone']=='dark'])]:
    g=dict(cases=len(rr),sources=len({r['source'] for r in rr}),**{arm:{metric:float(np.mean([r[arm][metric] for r in rr])) for metric in ('visible_mse','normal_mae')} for arm in ARMS})
    g['candidate_change_pct']={other:{metric:100*(g['candidate'][metric]/g[other][metric]-1) for metric in ('visible_mse','normal_mae')} for other in ('fusion','control')}
    groups[group]=g
previous=read(ROOT/'artifacts/evaluations/context_fusion_20261116/repair_analysis.json')['groups']
for key in ('original250','assessment'):
    assert abs(groups[key]['fusion']['visible_mse']-previous[key]['regions']['visible']['fusion']['case_mean_mse'])<1e-9
    assert abs(groups[key]['fusion']['normal_mae']-previous[key]['normal']['fusion']['case_mean_mae'])<1e-12
result=dict(scope='Completed original250 only; expanded cohort and full verification/visual review pending.',not_final=True,all_original250_complete=True,baseline_means_exact=True,groups=groups,rows=rows)
(OUT/'original250_interim_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(groups,ensure_ascii=False))
