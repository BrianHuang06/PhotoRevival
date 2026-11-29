"""Review original-cohort predeclared worst cases before expanded inference ends."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import preview_real_red_fusion_20261118_v2 as v
OUT=v.OUT;p=v.read(OUT/'repair_protocol_v2.json');cases={c['id']:c for c in p['cases']};rows=v.read(OUT/'original250_interim_analysis.json')['rows']
chosen=[];normals=[]
for other in ('fusion','control'):
    chosen += [r['id'] for r in sorted(rows,key=lambda r:r['candidate']['visible_mse']-r[other]['visible_mse'],reverse=True)[:3]]
    ids=[r['id'] for r in sorted(rows,key=lambda r:r['candidate']['normal_mae']-r[other]['normal_mae'],reverse=True)[:3]];chosen+=ids;normals+=ids
records=[];dest=OUT/'repair_visuals';dest.mkdir(exist_ok=True)
for cid in dict.fromkeys(chosen):
    c=cases[cid];lin=p['lineage'][cid];d=OUT/'repair'/cid;inp=v.arr(c['input']);ms={a:v.mask(lin[a]['mask']) for a in v.ARMS};union=v.np.logical_or.reduce(list(ms.values()))
    panels=[('Reference',v.arr(c['target'])),('Input',inp),('Original fusion',v.arr(lin['fusion']['output'])),('Replay-only',v.arr(d/'control.png')),('Real labels',v.arr(d/'candidate.png'))]
    choices=[('damage',v.crop(v.mask(c['mask'])))]
    if cid in normals:choices.append(('normal',v.crop(union&v.mask(c['trusted_reference'])&~v.mask(c['alpha_support']))))
    for name,box in choices:
        path=dest/(cid+'_'+name+'.png');v.board(panels,path,box);records.append(dict(id=cid+'_'+name,case=cid,path=str(path),sha256=v.sha(path),box=box))
v.write(OUT/'original_failure_visual_selection.json',records);v.pages(records,'original_failure_review');print('ORIGINAL_FAILURE_BOARDS',len(records),[r['id'] for r in records])
