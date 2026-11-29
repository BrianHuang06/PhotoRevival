"""Controlled SDXL condition intervention. Same input, mask, generator state and writeback."""
from contour_pair_trial_20261118 import OUT, bridge, visual
from observation_trial_20261118 import BASE, cases, read, write, im, sha
from pathlib import Path
import sys
sys.path[:0]=[str(BASE.parents[1]),str(BASE.parents[1]/'src')]
from scripts.evaluation.repair_eomt_full_cfg1_20261115 import infer,load
import numpy as np
import torch
from PIL import Image

class Conditioned:
    def __init__(self,pipe,arm):
        self.pipe=pipe
        self.arm=arm
        self.vae=pipe.vae
        self.image_processor=pipe.image_processor
    def __call__(self,**kwargs):
        size={'height':kwargs['height'],'width':kwargs['width']}
        inp=self.image_processor.preprocess(kwargs['image'],**size).float()
        mask=self.pipe.mask_processor.preprocess(kwargs['mask_image'],**size)
        condition=inp*(mask<.5)
        work=np.array(kwargs['image']);m=np.array(kwargs['mask_image'])>0
        if self.arm!='zero':
            hints,flat,_,_=bridge(work,m,np.full_like(work,128))
            # Neutral 128 is a zero hint. Profile amplitude already includes confidence taper.
            h=hints if self.arm=='guided' else flat
            condition+=torch.from_numpy((h.astype('float32')-128)/127.5).permute(2,0,1)[None]
        return self.pipe(**kwargs,masked_image_latents=condition)

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipe,emb=load(read(BASE/'all_textures1024_20261112/evaluation_protocol.json'),'new1024')
    observed=[];handle=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    folder=OUT/'diffusion';folder.mkdir(exist_ok=True);rows=[]
    configs=list(cases('stress'))+[r for r in cases('real') if r['id'] in ('D071_red_only','D021_red_only')]
    for idx,c in enumerate(configs):
        m=im(c['mask'],'L')>0
        base=im(c['base']);target=im(c['target']) if 'target' in c else None
        r=dict(id=c['id'],base_sha256=sha(c['base']),arms={})
        for arm in (['zero','flat','guided'] if idx==0 else ['flat','guided']):
            dest=folder/(c['id']+'_'+arm+'.png')
            result,meta=infer(Conditioned(pipe,arm),emb,c,m,observed)
            if arm=='zero':assert np.array_equal(base,result)
            Image.fromarray(result).save(dest)
            r['arms'][arm]=dict(steps=meta['actual_steps'],sha256=sha(dest))
            if target is not None:r['arms'][arm]['mse']=float(((result[m].astype(float)-target[m])**2).mean())
        if target is not None:r['baseline_mse']=float(((base[m].astype(float)-target[m])**2).mean())
        rows.append(r);write(folder/'results.json',rows)
        print('diffusion',c['id'],flush=True)
    handle.remove()
if __name__=='__main__':main()
