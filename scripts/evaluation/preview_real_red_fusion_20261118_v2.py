"""Whole-photo context and native-pixel comparison crops for the real-label trial."""
import sys,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_real_red_fusion_20261118 as t
from PIL import Image,ImageDraw
from scipy.ndimage import uniform_filter
np=t.np;read,write,sha,arr=t.read,t.write,t.sha,t.arr
OUT=t.OUT;ARMS=('fusion','control','candidate');FIXED=['material_tex'+v for v in ('037_v00_light','047_v00_light','056_v00_dark','173_v00_light','116_v00_dark','240_v00_dark')]

def mask(p):return arr(p,'L')>0
def crop(region,k=256):
    h,w=region.shape;s=uniform_filter(region.astype('float32'),size=min(k,h,w),mode='constant');y,x=np.unravel_index(s.argmax(),s.shape)
    x=max(0,min(w-k,int(x)-k//2));y=max(0,min(h-k,int(y)-k//2));return [x,y,min(x+k,w),min(y+k,h)]
def overlay(a,m):
    b=a.copy();b[m]=(a[m]*.4+np.array([255,0,0])*.6).astype('uint8');return b
def board(panels,dest,box=None,width=256):
    canvas=Image.new('RGB',(width*len(panels),width+24),'white');draw=ImageDraw.Draw(canvas)
    for j,(name,a) in enumerate(panels):
        im=Image.fromarray(a)
        if box:im=im.crop(box)
        else:im.thumbnail((width,width))
        canvas.paste(im,(j*width,0));draw.text((j*width+3,width+3),name,fill='black')
    canvas.save(dest)
def pages(records,prefix):
    for i in range(0,len(records),3):
        rr=records[i:i+3];ims=[Image.open(r['path']) for r in rr];w=max(im.width for im in ims);h=sum(im.height+24 for im in ims)
        can=Image.new('RGB',(w,h),'white');draw=ImageDraw.Draw(can);y=0
        for r,im in zip(rr,ims):draw.text((2,y+3),r['id'],fill='black');can.paste(im,(0,y+24));y+=im.height+24
        can.save(OUT/f'{prefix}_{i//3:02}.jpg',quality=96)

def detection():
    data=read(t.DATA)['items'];records=[]
    for r in data:
        if r['role']=='train':continue
        cid=('real_' if r['id'].startswith(('D','N','P')) else 'annotated_')+r['id'];d=OUT/'detection'/cid
        if not (d/'candidate_mask.png').exists():continue
        inp=arr(r['source_path']);pos=arr(r['paths']['labels'],'L')==1;ms={a:mask(d/(a+'_mask.png')) for a in ARMS}
        panels=[('Labeled positive (partial)',overlay(inp,pos))]+[(a,overlay(inp,ms[a])) for a in ARMS]
        dest=OUT/'detector_visuals';dest.mkdir(exist_ok=True)
        choices=[('whole',None),('added',crop(ms['candidate']&~ms['fusion']))]
        if pos.any():choices.append(('missed',crop(pos&~ms['candidate'])))
        for name,box in choices:
            path=dest/(r['id']+'_'+name+'.png');board(panels,path,box)
            records.append(dict(id=r['id']+'_'+name,path=str(path),sha256=sha(path),box=box,role=r['role']))
    write(OUT/'detector_visual_selection.json',records);pages(records,'detector_review');print('DETECTOR_BOARDS',len(records),flush=True)

def repair(final=False):
    p=read(OUT/'repair_protocol_v2.json');cases={c['id']:c for c in p['cases']};chosen=FIXED+[c['id'] for c in cases.values() if c['group']=='real'];normals=[]
    expanded=[c for c in cases.values() if c['scope']=='expanded' and c['tone']!='identity']
    for s in sorted({c['source'] for c in expanded}):chosen.append(min([c for c in expanded if c['source']==s],key=lambda c:hashlib.sha256(c['id'].encode()).hexdigest())['id'])
    chosen += [c['id'] for c in cases.values() if c.get('tone')=='identity']
    if final:
        rows=read(OUT/'repair_analysis.json')['cases']
        for scope in ('original','expanded'):
            rr=[r for r in rows if r['scope']==scope and r['tone']!='identity']
            for other in ('fusion','control'):
                def dm(r):z=r['regions']['visible'];return (z['candidate']['sse']-z[other]['sse'])/(3*z['pixels'])
                def nm(r):return (r['normal']['candidate']['absolute_error_sum']-r['normal'][other]['absolute_error_sum'])/(3*r['normal_pixels'])
                chosen += [r['id'] for r in sorted(rr,key=dm,reverse=True)[:3]]
                ids=[r['id'] for r in sorted(rr,key=nm,reverse=True)[:3]];chosen+=ids;normals+=ids
    records=[];dest=OUT/'repair_visuals';dest.mkdir(exist_ok=True)
    for cid in dict.fromkeys(chosen):
        c=cases[cid];d=OUT/'repair'/cid
        if not (d/'candidate.json').exists():continue
        inp=arr(c['input']);lin=p['lineage'][cid];ms={a:mask(lin[a]['mask']) for a in ARMS};union=np.logical_or.reduce(list(ms.values()))
        panels=[('Reference' if 'target' in c else 'Input (no clean reference)',arr(c['target']) if 'target' in c else inp),('Input',inp),('Original fusion',arr(lin['fusion']['output'])),('Replay-only',arr(d/'control.png')),('Real labels',arr(d/'candidate.png'))]
        reg=union if c['group']=='real' or c.get('tone')=='identity' else mask(c['mask'] if c['scope']=='original' else c['visible'])
        choices=[('damage',crop(reg))]
        if c['group']=='real':choices += [('whole',None),('added',crop(ms['candidate']&~ms['fusion']))]
        if cid in normals:choices.append(('normal',crop(union&mask(c['trusted_reference'])&~mask(c['alpha_support'] if c['scope']=='original' else c['support']))))
        for name,box in choices:
            path=dest/(cid+'_'+name+'.png');board(panels,path,box)
            records.append(dict(id=cid+'_'+name,case=cid,path=str(path),sha256=sha(path),box=box))
    write(OUT/('repair_visual_selection.json' if final else 'repair_visual_ready.json'),records);pages(records,'repair_review')
    print('REPAIR_BOARDS',len(records),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['detection','repair','final']);a=ap.parse_args()
    detection() if a.stage=='detection' else repair(a.stage=='final')
