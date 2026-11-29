"""Predeclared fixed materials, recall losses, normal false selections and old-line controls."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import preview_real_red_fusion_20261118_v2 as v
from scripts.evaluation.evaluate_context_fusion_20261116 import cases
np=v.np;read,write,arr,sha=v.read,v.write,v.arr,v.sha;OUT=v.OUT
p=read(OUT/'protocol_v2.json');seq={c['id']:c for c in cases(p)};rows=read(OUT/'detection_records.json');selected={cid:{'fixed'} for cid in v.FIXED}
for scope,group in [('original','materials'),('expanded','expanded')]:
    for tone in ('light','dark'):
        rr=[r for r in rows if r['group']==group and r['tone']==tone]
        for other in ('fusion','control'):
            for kind,fn in [('recall_loss',lambda r:(r['candidate']['tp']-r[other]['tp'])/max(1,r['candidate']['positive'])),('normal_increase',lambda r:-(r['candidate']['fp']-r[other]['fp'])/r['candidate']['normal'])]:
                for r in sorted(rr,key=fn)[:3]:selected.setdefault(r['id'],set()).add(kind)
for r in rows:
    if r['group']=='line':selected.setdefault(r['id'],set()).add('legacy_line')
ident=[r for r in rows if r['group']=='identity']
for r in sorted(ident,key=lambda r:r['candidate']['fp']/r['candidate']['normal'],reverse=True)[:3]:selected.setdefault(r['id'],set()).add('identity_normal')
records=[];dest=OUT/'material_detector_visuals';dest.mkdir(exist_ok=True)
for cid,rules in selected.items():
    c=seq[cid];inp=arr(c['input']);d=OUT/'detection'/cid;ms={a:v.mask(d/(a+'_mask.png')) for a in v.ARMS}
    if c['group']=='line':positive=v.mask(c['mask']);normal=v.mask(c['normal']);ref=inp
    elif c['scope']=='expanded':positive=v.mask(c['visible']);normal=~v.mask(c['support'])&v.mask(c['trusted_reference']);ref=arr(c['target'])
    else:positive=v.mask(c['mask']);normal=~v.mask(c['alpha_support'])&v.mask(c['trusted_reference']);ref=arr(c['target'])
    panels=[('Reference' if c['group']!='line' else 'Input (line control)',ref),('Input',inp)]+[(a,v.overlay(inp,ms[a])) for a in v.ARMS]
    regions={}
    if 'fixed' in rules or 'legacy_line' in rules:regions['damage']=positive
    if 'recall_loss' in rules:regions['lost']=positive&~ms['candidate']&(ms['fusion']|ms['control'])
    if 'normal_increase' in rules or 'identity_normal' in rules:regions['normal']=normal&ms['candidate']&~ms['fusion']
    for kind,region in regions.items():
        if not region.any():region=normal&ms['candidate'] if kind=='normal' else positive
        box=v.crop(region);path=dest/(cid+'_'+kind+'.png');v.board(panels,path,box)
        records.append(dict(id=cid+'_'+kind,case=cid,path=str(path),sha256=sha(path),box=box,rules=sorted(rules),region_pixels=int(region.sum())))
write(OUT/'detector_material_visual_selection.json',records);v.pages(records,'material_detector_review');print('MATERIAL_DETECTOR_BOARDS',len(records),flush=True)
