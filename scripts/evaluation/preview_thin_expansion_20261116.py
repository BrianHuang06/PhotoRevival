"""Output-independent crop locations, reproducible representative/failure selection."""
import sys,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
OUT=p.OUT;np=p.np
def crop(m):
    density=p.cv2.boxFilter(m.astype('float32'),-1,(256,256),normalize=False);y,x=np.unravel_index(density.argmax(),density.shape)
    x=max(0,min(m.shape[1]-256,int(x)-128));y=max(0,min(m.shape[0]-256,int(y)-128));return x,y,x+256,y+256
def board(c,d,truth,include_labels=False):
    if truth.any():box=crop(truth)
    else:box=crop(np.logical_or.reduce([p.mask(d/(a+'_mask.png')) for a in p.ARMS]))
    panels=[('Reference',p.arr(c['target'])),('Input',p.arr(c['input']))]
    if include_labels:
        overlay=panels[1][1].copy();overlay[truth]=[0,255,200];panels.append(('Thin label',overlay))
    panels += [(a,p.arr(d/(a+'.png'))) for a in p.ARMS]
    canvas=p.Image.new('RGB',(len(panels)*256,280),'white');draw=p.ImageDraw.Draw(canvas)
    for j,(label,a) in enumerate(panels):canvas.paste(p.Image.fromarray(a).crop(box),(j*256,0));draw.text((j*256+3,258),label,fill='black')
    dest=OUT/'visuals'/c['id'];dest.mkdir(parents=True,exist_ok=True);canvas.save(dest/'native.png');p.write(dest/'crop.json',dict(box=box,rule='max GT thin/visible density; identity uses automatic-mask union density',path=str(dest/'native.png')))
    return str(dest/'native.png')
def sheets(rows,prefix,per=3):
    for start in range(0,len(rows),per):
        subset=rows[start:start+per];ims=[p.Image.open(r['path']) for r in subset];width=max(im.width for im in ims);can=p.Image.new('RGB',(width,len(ims)*305),'white');draw=p.ImageDraw.Draw(can)
        for j,(r,im) in enumerate(zip(subset,ims)):draw.text((3,j*305+3),r['id'],fill='black');can.paste(im,(0,j*305+25))
        can.save(OUT/f'{prefix}_{start//per:02}.jpg',quality=97)
def existing():
    inventory=[r for r in p.read(OUT/'morphology_inventory.json') if r['thin_pixels']];byid={c['id']:c for c in p.read(p.REP/'protocol.json')['cases']};selected=[]
    for source in sorted({r['source'] for r in inventory}):selected.append(min([r for r in inventory if r['source']==source],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()))
    rows=[dict(id=r['id'],path=board(byid[r['id']],p.REP/r['id'],p.mask(r['thin']),True)) for r in selected]
    p.write(OUT/'existing_visual_selection.json',rows);sheets(rows,'existing_review')
    print('existing review',len(rows))
def new():
    a=p.read(OUT/'new_analysis.json');damage=[r for r in a['cases'] if r['tone']!='identity'];byid={c['id']:c for c in p.read(OUT/'cases.json')};chosen=[]
    for source in sorted({r['source'] for r in damage}):chosen.append(min([r for r in damage if r['source']==source],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())['id'])
    rules=dict(one_per_source=list(chosen))
    for arm in ('current','eomt'):
        def dm(r):z=r['regions']['thin'];return (z['fusion']['sse']-z[arm]['sse'])/(3*z['pixels'])
        def nm(r):return (r['normal']['fusion']['absolute_error_sum']-r['normal'][arm]['absolute_error_sum'])/(3*r['normal_pixels'])
        for key,fn in [('damage_regression',dm),('normal_harm',nm)]:
            ids=[r['id'] for r in sorted(damage,key=fn,reverse=True)[:3]];rules[arm+'_'+key]=ids;chosen+=ids
    chosen=list(dict.fromkeys(chosen));rows=[]
    for cid in chosen:rows.append(dict(id=cid,path=board(byid[cid],OUT/'new'/cid,p.mask(byid[cid]['visible']))))
    controls=[]
    for c in byid.values():
        if c['tone']=='identity':controls.append(dict(id=c['id'],path=board(c,OUT/'new'/c['id'],p.mask(c['visible']))))
    normal_ids=list(dict.fromkeys(rules['current_normal_harm']+rules['eomt_normal_harm']));normal_rows=[]
    for cid in normal_ids:
        c=byid[cid];d=OUT/'new'/cid;union=np.logical_or.reduce([p.mask(d/(a+'_mask.png')) for a in p.ARMS]);region=union&p.mask(c['trusted_reference'])&~p.mask(c['support']);label=cid+'__normal'
        path=board(dict(c,id=label),d,region);cp=OUT/'visuals'/label/'crop.json';meta=p.read(cp);meta['rule']='max automatic-mask-union density within trusted normal; if none, union fallback';p.write(cp,meta)
        normal_rows.append(dict(id=label,parent_case=cid,path=path,selected_normal_pixels=int(region.sum())))
    p.write(OUT/'new_visual_selection.json',dict(rules=rules,damage=rows,identity=controls,supplementary_normal=normal_rows));sheets(rows,'new_review');sheets(controls,'identity_review');sheets(normal_rows,'normal_review')
    print('new review',len(rows),'controls',len(controls),'normal detail',len(normal_rows))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['existing','new']);args=parser.parse_args();{'existing':existing,'new':new}[args.stage]()
