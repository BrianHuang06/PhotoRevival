"""Frozen integrated repair, matched per-photo scores, native hard-region comparisons."""
import time
from pathlib import Path
from PIL import Image
import numpy as np,cv2
from integrated_repair_20261118 import Selector,process,transitions,blend,torch,im,read,write,sha,BASE,ROOT
OUT=BASE/'hard22_fusion_20261119';OLD=BASE/'integrated_repair_20261118'
DATA=ROOT/'data/work/wide_damage_hard_cases_20261118'

def combined(a,m,base,selector):
    _,route,inv,_,_=selector.apply(a,m,base)
    corrected,_,_,_=process(a,m,base)
    w,_=transitions(m,route,base)
    return blend(inv,corrected,m,w)

def error(image,target,valid,squared):
    if not valid.any():return None
    delta=image[valid].astype('float64')-target[valid]
    return float((np.square(delta) if squared else np.abs(delta)).mean())

def compare_board(images,rect,path,overview=False):
    x,y,X,Y=rect
    panels=[]
    for a in images:
        im0=Image.fromarray(a);part=im0.crop((x,y,X,Y));part.thumbnail((320,320))
        if overview:part=im0.copy();part.thumbnail((300,300))
        panels.append(part)
    b=Image.new('RGB',(sum(p.width for p in panels),max(p.height for p in panels)),'white')
    x=0
    for part in panels:b.paste(part,(x,0));x+=part.width
    b.save(path,quality=93)

def main():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    selector=Selector();pr=read(OUT/'repair_protocol.json')
    hard=[dict(r,label=str(DATA/r['paths']['labels'])) for r in read(DATA/'dataset.json')['items']]+read(OUT/'heldout_review/validation.json')
    thin={r['id']:r['thin'] for r in read(BASE/'thin_expansion_20261116/v2/morphology_inventory.json')}
    previous={}
    for group in ['material_candidate','thin_candidate','line_candidate']:
        for r in read(OLD/(group+'.json')):
            cid=('material_' if group=='material_candidate' else '')+r['id']
            previous[cid]=r
    out=OUT/'results';out.mkdir(exist_ok=True)
    pending=list(pr['cases'])
    while pending:
        made=False
        for c in pending.copy():
            cid=c['id'];d=OUT/'repair'/cid
            if not (d/'new.json').is_file():continue
            dest=out/cid;dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():pending.remove(c);continue
            made=True;g=c['group'];y=im(c['input']);real=g in ('real','artefact')
            base_old=c['previous_base'] or d/'previous.png'
            assert sha(base_old)==(c['previous_hash'] or read(d/'previous.json')['sha256'])
            assert sha(d/'new.png')==read(d/'new.json')['sha256']
            ob,nb=im(base_old),im(d/'new.png')
            om,nm=[im(OUT/'detection'/cid/(name+'.png'),'L')>0 for name in ('previous','new')]
            assert np.array_equal(ob[~om],y[~om]) and np.array_equal(nb[~nm],y[~nm])
            co=combined(y,om,ob,selector);cn=combined(y,nm,nb,selector)
            assert np.array_equal(co[~om],y[~om]) and np.array_equal(cn[~nm],y[~nm])
            row=dict(id=cid,group=g,source=c['source'],tone=c.get('tone'),hard=[],mode=read(d/'new.json')['mode'])
            if real:
                if g=='real':
                    assert np.array_equal(co,im(OLD/'real_candidate'/(c['source']+'_combined.png')))
                for tag,img in [('previous',co),('new',cn)]:Image.fromarray(img).save(dest/(tag+'.png'))
                compare_board([y,co,cn],(0,0,y.shape[1],y.shape[0]),dest/'whole.jpg',True)
                for r in [r for r in hard if r['id']==c['source']]:
                    x,y0,X,Y=r['bbox_xyxy'];s=np.s_[y0:Y,x:X];lab=im(r['label'],'L');keep=lab!=255
                    measures={}
                    for arm,img in [('previous',co),('new',cn)]:
                        delta=np.abs(img[s][keep].astype('int16')-y[s][keep])
                        measures[arm]=dict(change=float(delta.mean()),strong=int((delta.max(1)>=24).sum()))
                    row['hard'].append(dict(key=r['key'],role=r['role'],kind=r['kind'],n=int(keep.sum()),**measures))
                    cut=r.get('review_xyxy',r['bbox_xyxy'])
                    compare_board([y,co,cn],cut,dest/(r['key']+'.jpg'))
            else:
                if g=='line':
                    target=im(Path(c['input']).with_name('clean.png'));v=im(c['mask'],'L')>0;n=im(c['normal'],'L')>0;tm=v
                else:
                    target=im(c['target']);v=im(c['mask'] if g=='materials' else c['visible'],'L')>0
                    n=(im(c['alpha'],'L')==0)&(im(c['trusted_reference'],'L')>0)
                    tm=(im(thin[cid],'L')>0)&v if g=='materials' else v
                for arm,combined_image,base in [('previous',co,ob),('new',cn,nb)]:
                    row[arm]=dict(visible=error(combined_image,target,v,True),normal=error(combined_image,target,n,False),thin=error(combined_image,target,tm,True),sdxl=error(base,target,v,True),sdxl_normal=error(base,target,n,False))
                hist=previous[cid]['metrics']
                for key,metric in [('visible','visible'),('normal','normal')]:
                    assert row['previous'][key]==hist['Combined'][metric],(cid,key,row['previous'][key],hist['Combined'][metric])
                assert row['previous']['sdxl']==hist['SDXL']['visible']
                # Show the zone of highest visible error in the initial damaged input.
                mass=np.abs(y.astype('int16')-target).mean(2)*v
                yy,xx=np.unravel_index(cv2.boxFilter(mass.astype('float32'),-1,(160,160)).argmax(),mass.shape)
                x=int(np.clip(xx-80,0,y.shape[1]-160));y0=int(np.clip(yy-80,0,y.shape[0]-160))
                compare_board([y,co,cn,target],(x,y0,x+160,y0+160),dest/'compare.jpg')
            write(dest/'result.json',row);pending.remove(c)
        if pending and not made:time.sleep(8)
    write(OUT/'scores.json',[read(out/c['id']/'result.json') for c in pr['cases']])
if __name__=='__main__':main()
