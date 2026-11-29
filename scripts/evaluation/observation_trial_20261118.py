"""Fixed, training-free observation correction; reference-free estimator and separate scorer."""
from pathlib import Path
import hashlib
import json
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/evaluations'
OUT=BASE/'observation_constraint_20261118'
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def im(p,mode='RGB'): return np.array(Image.open(p).convert(mode))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def u8(a): return np.rint(a).clip(0,255).astype('uint8')

def estimate(y,m):
    """Estimate local background with normalized convolutions excluding selected pixels.
    Local signed residual chooses the line polarity. Estimate endmembers from masked
    channel tails, extrapolated toward the display endpoints, independently per image.
    """
    known=(~m).astype('float32')
    values=y.astype('float32')*known[...,None]
    background=np.zeros((int(m.sum()),3),'float32')
    remaining=np.ones(len(background),bool)
    support=np.zeros(len(background),'float32')
    for size in (7,21,63,151):
        density=cv2.boxFilter(known,-1,(size,size))[m]
        usable=remaining & (density>.25)
        if usable.any():
            sums=cv2.boxFilter(values,-1,(size,size))[m]
            background[usable]=sums[usable]/density[usable,None]
            support[usable]=density[usable]
            remaining[usable]=False
        if not remaining.any():break
    obs=y[m].astype('float32')
    background[remaining]=obs[remaining]
    bright=(obs-background).mean(1)>=0
    colors=np.empty_like(background)
    for selector,percentile,end in [(bright,95,255),(~bright,5,0)]:
        if selector.any():
            tail=np.percentile(obs[selector],percentile,axis=0)
            colors[selector]=.5*tail+.5*end
    vector=colors-background
    # Ridge term discourages ill-conditioned opacity estimates in flat near-endpoint regions.
    opacity=(np.sum((obs-background)*vector,axis=1)/(np.sum(vector**2,axis=1)+144)).clip(0,.90)
    return obs,colors,opacity[:,None],support[:,None],background

def process(y,m,base):
    out=base.copy(); direct=y.copy();control=base.copy()
    if not m.any():return out,direct,control,np.empty(0)
    obs,c,a,s,bg=estimate(y,m)
    trans=1-a
    decontaminated=(obs-a*c)/trans
    # Regularized least-squares around the frozen SDXL repair. Confidence also
    # declines if the background estimate has little unmasked support.
    weight=s*trans**2/(trans**2+.35)
    out[m]=u8(base[m]+weight*(decontaminated-base[m]))
    direct[m]=u8(decontaminated)
    control[m]=u8(base[m]+weight*(obs-base[m]))
    return out,direct,control,a.ravel()

def cases(group):
    if group=='original':
        for r in read('D:/PhotoRevivalData/datasets/all_textures1024_20261112/validation.json'):
            d=BASE/'all_materials_cfg1_20261112'/('material_'+r['id'])
            yield dict(r,mask=r['full_coverage_condition'],visible=r['full_coverage_condition'],base=d/'new.png',record=d/'new.json',color=r['degradation']['color_rgb'])
    elif group=='expanded':
        path=BASE/'thin_expansion_20261116/v2'
        for r in read(path/'cases.json'):
            d=path/'new'/r['id']
            yield dict(r,mask=d/'fusion_mask.png',base=d/'fusion.png',record=d/'fusion.json')
    elif group=='stress':
        for r in read(OUT/'stress.json'): yield dict(r,visible=r['mask'])
    else:
        path=BASE/'annotated_real_repairs_20261118'
        for c in read(path/'protocol.json')['cases']:
            d=path/'outputs'/c['id']
            for arm in ('new_auto','red_only'):
                yield dict(id=c['id']+'_'+arm,input=d/'original.png',mask=d/(arm+'_mask.png'),base=d/(arm+'.png'),source=c['id'],tone='real',record=d/(arm+'.json'))

def mse(err,mask):
    return float(err[mask].mean(dtype=np.float64)) if mask.any() else None

def score(images,r,m,estimated):
    target=im(r['target'])
    a=im(r['alpha'],'L').astype('float32')/255
    visible=im(r['visible'],'L')>0
    y=images['input']
    color=np.asarray(r['color'],dtype='float32')
    assert np.max(np.abs(np.rint((1-a[...,None])*target+a[...,None]*color)-y))<=1
    oracle=y.copy()
    trans=1-a[m,None]
    oracle[m]=u8(np.where(trans>.001,(y[m]-a[m,None]*color)/np.maximum(trans,.001),images['base'][m]))
    grad=lambda rgb: cv2.Sobel(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.CV_32F,1,0,ksize=1)
    def gradients(rgb):
        return np.stack((grad(rgb),grad(np.ascontiguousarray(rgb.transpose(1,0,2))).T),axis=2)
    gt=gradients(target)
    textured=np.linalg.norm(gt,axis=2)>=24
    bands={'visible':visible,'selected_visible':m&visible,'low_alpha':visible&(a<=.33),'mid_alpha':visible&(a>.33)&(a<=.66),'high_alpha':visible&(a>.66),'texture':visible&textured,'smooth':visible&~textured}
    normal=(im(r['trusted_reference'],'L')>0)&(a==0) if 'trusted_reference' in r else a==0
    out={}
    for arm,pixels in dict(images,oracle=oracle).items():
        err=((pixels.astype('float32')-target)**2).mean(2)
        out[arm]={k:mse(err,b) for k,b in bands.items()}
        out[arm]['edge_mae']=mse(np.abs(gradients(pixels)-gt).mean(2),bands['texture'])
        out[arm]['normal_mae']=mse(np.abs(pixels.astype('int16')-target).mean(2),normal)
    return out

def board(images,m,dest):
    h,w=m.shape;k=min(224,h,w)
    density=cv2.boxFilter(m.astype('float32'),-1,(k,k))
    yy,xx=np.unravel_index(np.argmax(density),density.shape)
    x=np.clip(xx-k//2,0,w-k);y=np.clip(yy-k//2,0,h-k)
    canvas=Image.new('RGB',(k*len(images),k+22),'white');draw=ImageDraw.Draw(canvas)
    for j,(label,img) in enumerate(images.items()):
        canvas.paste(Image.fromarray(img[y:y+k,x:x+k]),(j*k,0));draw.text((j*k+3,k+3),label,fill='black')
    canvas.save(dest,quality=95)

def main(group):
    cv2.setNumThreads(2)
    folder=OUT/group;folder.mkdir(parents=True,exist_ok=True)
    stats=[]
    for r in cases(group):
        y=im(r['input']);m=im(r['mask'],'L')>0;base=im(r['base'])
        assert np.array_equal(y[~m],base[~m])
        if 'record' in r:
            meta=read(r['record'])
            assert sha(r['base'])==meta['output_sha256'] and sha(r['mask'])==meta['mask_sha256']
            if group!='real':assert sha(r['input'])==meta['input_sha256']
        else:assert sha(r['base'])==r['output_sha256']
        corrected,direct,control,estimated=process(y,m,base)
        assert np.array_equal(corrected[~m],y[~m]) and np.array_equal(direct[~m],y[~m])
        imgs=dict(input=y,base=base,inverse=direct,corrected=corrected,blend=control)
        row=dict(id=r['id'],source=r['source'],tone=r['tone'],selected=int(m.sum()),base=str(r['base']),base_sha256=sha(r['base']))
        # Per-pixel replacements are sufficient to reproduce all three full outputs.
        np.savez_compressed(folder/(r['id']+'.npz'),index=np.flatnonzero(m).astype('int32'),corrected=corrected[m],inverse=direct[m],blend=control[m])
        if group!='real':row['metrics']=score(imgs,r,m,estimated)
        if group!='real':imgs['target']=im(r['target'])
        del imgs['blend']
        board(imgs,m,folder/(r['id']+'.jpg'))
        if group=='real' or group=='stress': Image.fromarray(corrected).save(folder/(r['id']+'_corrected.png'))
        stats.append(row)
    write(OUT/(group+'_metrics.json'),stats)
    print(group,len(stats),flush=True)
if __name__=='__main__':
    for group in sys.argv[1:]:main(group)
