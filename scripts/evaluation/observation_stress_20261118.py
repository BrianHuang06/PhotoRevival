"""New repair-only diagnostic using three real annotation shapes as overlay templates."""
from pathlib import Path
import sys, json, hashlib
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.evaluation.repair_eomt_full_cfg1_20261115 import load, infer
import torch
import numpy as np
from PIL import Image
import cv2

BASE = ROOT/'artifacts/evaluations'
OUT = BASE/'observation_constraint_20261118'
def read(p): return json.loads(p.read_text(encoding='utf8'))
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    expanded = read(BASE/'thin_expansion_20261116/v2/cases.json')
    refs = sorted([r for r in expanded if r['tone']=='identity'],key=lambda r:r['id'])
    protocol = read(BASE/'all_textures1024_20261112/evaluation_protocol.json')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pipe, emb = load(protocol,'new1024')
    observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    results=[]
    for i,donor in enumerate(('R07','R12','R14')):
        ref=refs[8*i]
        target=np.array(Image.open(ref['target']).convert('RGB'))
        template=BASE/'annotated_real_repairs_20261118/outputs'/donor/'red_only_mask.png'
        shape=np.array(Image.open(template).convert('L').resize((768,768),Image.Resampling.BILINEAR))/255
        layer=np.zeros((1024,1024))
        layer[128:896,128:896]=.65*shape+.18*cv2.GaussianBlur(shape,(0,0),1.4)
        alpha=np.rint(255*layer).astype('uint8')
        for tone,color in [('light',[(199,195,187),(215,206,201),(203,215,220)][i]),('dark',[(58,51,50),(61,57,67),(76,70,59)][i])]:
            cid=donor+'_'+tone
            d=OUT/'stress'/cid
            d.mkdir(parents=True,exist_ok=True)
            a=alpha[...,None]/255
            y=np.rint((1-a)*target+a*np.array(color)).astype('uint8')
            visible=np.abs(y.astype('int16')-target).max(2)>=24
            assert visible.any()
            for key,val in [('input',y),('alpha',alpha),('mask',visible.astype('uint8')*255)]:
                Image.fromarray(val).save(d/(key+'.png'))
            r=dict(id=cid,input=str(d/'input.png'),target=ref['target'],alpha=str(d/'alpha.png'),mask=str(d/'mask.png'),color=color,tone=tone,source=ref['source'],donor=donor,template_sha256=digest(template),base=str(d/'base.png'))
            output,meta=infer(pipe,emb,r,visible,observed)
            Image.fromarray(output).save(r['base'])
            results.append(dict(r,**meta,output_sha256=digest(r['base'])))
            print(cid,flush=True)
    hook.remove()
    (OUT/'stress.json').write_text(json.dumps(results,indent=2),encoding='utf8')
if __name__=='__main__':main()
