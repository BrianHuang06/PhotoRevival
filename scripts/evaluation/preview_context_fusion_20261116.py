"""Predeclared native crops; supports incremental review of completed repairs."""
import sys,hashlib,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
from scripts.evaluation.preview_thin_expansion_20261116 import crop
OUT=ROOT/'artifacts/evaluations/context_fusion_20261116';ARMS=('current','eomt','fusion','candidate')
FIXED=['material_tex'+v for v in ('037_v00_light','047_v00_light','056_v00_dark','173_v00_light','116_v00_dark','240_v00_dark')]

def board(c,protocol,normal=False,whole=False):
    cid=c['id'];lin=protocol['lineage'][cid];inp=p.arr(c['input'])
    masks={a:p.mask(lin[a]['mask']) for a in ARMS[:-1]};masks['candidate']=p.mask(lin['candidate_mask'])
    union=p.np.logical_or.reduce(list(masks.values()))
    if c['group']=='real':region=union;rule='maximum automatic-mask-union density; no real truth'
    elif normal:
        region=union&p.mask(c['trusted_reference'])&~p.mask(c['alpha_support'] if c['scope']=='original' else c['support']);rule='maximum selected trusted-normal density'
    else:region=p.mask(c['mask'] if c['scope']=='original' else c['visible']);rule='maximum visible-truth density; identity uses automatic-mask union'
    if not region.any():region=union
    box=crop(region);ref=p.arr(c['target']) if 'target' in c else inp
    panels=[('Reference' if 'target' in c else 'Input (no reference)',ref),('Input',inp)]
    panels += [(a,p.arr(lin[a]['output'])) for a in ARMS[:-1]]
    panels.append(('Context',p.arr(OUT/'repair'/cid/'candidate.png')))
    canvas=p.Image.new('RGB',(1536,280),'white');draw=p.ImageDraw.Draw(canvas)
    for j,(name,im) in enumerate(panels):
        pic=p.Image.fromarray(im)
        if whole:pic.thumbnail((256,256))
        else:pic=pic.crop(box)
        canvas.paste(pic,(j*256,0));draw.text((j*256+4,258),name,fill='black')
    suffix='__whole' if whole else '__normal' if normal else '';dest=OUT/'visuals'/(cid+suffix);dest.mkdir(parents=True,exist_ok=True);path=dest/'native.png';canvas.save(path)
    if whole:box=[0,0,inp.shape[1],inp.shape[0]];rule='whole-photo overview; complements native crop, not pixel-detail inspection'
    meta=dict(id=cid+suffix,parent_case=cid,path=str(path),sha256=p.sha(path),box=box,rule=rule,selected_pixels=int(region.sum()))
    p.write(dest/'crop.json',meta);return meta

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true');args=parser.parse_args()
    pr=p.read(OUT/'repair_protocol.json');cases={c['id']:c for c in pr['cases']};chosen=list(FIXED)+[c['id'] for c in cases.values() if c['group']=='real'];rules={}
    damage=[c for c in cases.values() if c['scope']=='expanded' and c['tone']!='identity']
    for s in sorted({c['source'] for c in damage}):chosen.append(min([c for c in damage if c['source']==s],key=lambda c:hashlib.sha256(c['id'].encode()).hexdigest())['id'])
    chosen += [c['id'] for c in cases.values() if c.get('tone')=='identity'];rules['fixed_and_source_representatives']=list(chosen);normal_ids=[]
    if args.final:
        rows=p.read(OUT/'repair_analysis.json')['cases']
        for scope in ('original','expanded'):
            rr=[r for r in rows if r['scope']==scope and r['tone']!='identity']
            def dm(r):z=r['regions']['visible'];return (z['candidate']['sse']-z['fusion']['sse'])/(3*z['pixels'])
            def nm(r):return (r['normal']['candidate']['absolute_error_sum']-r['normal']['fusion']['absolute_error_sum'])/(3*r['normal_pixels'])
            for name,fn in [('damage_regression',dm),('normal_regression',nm)]:
                ids=[r['id'] for r in sorted(rr,key=fn,reverse=True)[:3]];rules[scope+'_'+name]=ids;chosen+=ids
                if name=='normal_regression':normal_ids+=ids
    records=[]
    for cid in dict.fromkeys(chosen):
        if (OUT/'repair'/cid/'candidate.json').exists():records.append(board(cases[cid],pr))
    for c in cases.values():
        if c['group']=='real' and (OUT/'repair'/c['id']/'candidate.json').exists():records.append(board(c,pr,whole=True))
    for cid in dict.fromkeys(normal_ids):records.append(board(cases[cid],pr,True))
    p.write(OUT/('visual_selection.json' if args.final else 'visual_ready.json'),dict(final=args.final,rules=rules,records=records))
    for start in range(0,len(records),3):
        rr=records[start:start+3];can=p.Image.new('RGB',(1536,len(rr)*305),'white');draw=p.ImageDraw.Draw(can)
        for j,r in enumerate(rr):draw.text((3,j*305+3),r['id'],fill='black');can.paste(p.Image.open(r['path']),(0,j*305+25))
        can.save(OUT/f'review_{start//3:02}.jpg',quality=97)
    notes=p.read(OUT/'visual_notes_in_progress.json')['notes'] if (OUT/'visual_notes_in_progress.json').exists() else {}
    pending=[r for r in records if r['id'] not in notes]
    for start in range(0,len(pending),3):
        rr=pending[start:start+3];can=p.Image.new('RGB',(1536,len(rr)*305),'white');draw=p.ImageDraw.Draw(can)
        for j,r in enumerate(rr):draw.text((3,j*305+3),r['id'],fill='black');can.paste(p.Image.open(r['path']),(0,j*305+25))
        can.save(OUT/f'pending_review_{start//3:02}.jpg',quality=97)
    p.write(OUT/'pending_visuals.json',[r['id'] for r in pending]);print('PENDING',len(pending),[r['id'] for r in pending],flush=True)
    print('READY',len(records),'FINAL',args.final,flush=True)

if __name__=='__main__':main()
